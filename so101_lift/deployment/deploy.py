#!/usr/bin/env python3
"""Run a trained SO101Lift policy on the real arm -- CLEAN, no scripted phases.

The policy performs the ENTIRE pick-and-lift itself: reach -> grasp -> lift. This
file adds no task behaviour -- no grasp latch, no scripted lift, no wrist-squaring,
no closed-loop cube tracking. It only: latches the cube once (ArUco, base frame),
runs a pre-flight annulus check, then each tick feeds the observation to the policy
and applies its joint-delta action through a MuJoCo self/table-collision safety
guard, with an optional per-step settle to make the real servos track the command.
Everything the model relies on is baked into TRAINING (runs/CB_pixlift_from_scratch):
base_riser, zero-load, max_delta 0.03, wider spawn, floor-clamp, deploy limits, and a
success-gated lift curriculum (grasp AND a sustained 8cm lift, learned end-to-end --
sim annulus profile 0.85). Residual: the grasp settles ~11-12deg off a cube face
(align_floor could not tighten it -- it starves the reach gradient before it squares
the wrist; a real fix is a reward change, not a knob). If that clips a corner on
hardware, deploy_hybrid.py still has --align-before-close (and the scripted lift).

Deliberately thin. Every piece of task logic lives somewhere both sim and hardware
use: so101_calib for ticks<->radians, aruco_pose for the cube estimate, lift_env for
the observation layout. If this file grows task logic, something has leaked across
the sim2real boundary and the two sides will drift.

    python -m so101_lift.deployment.deploy --ckpt runs/CB_pixlift_from_scratch/best_model.zip \
        --port /dev/ttyACM0 --camera 0 --home --live

PRE-FLIGHT, in order -- do not skip:
  1. python scripts/calibration/signcheck.py --port ...   must print ALL CHECKED JOINTS MATCH.
     DONE 2026-08-07 (arm_base -1, rest +1). Re-run after any re-horn or servo
     swap.
  2. scripts/hardware_setup/calibrate_camera.py must have been run; calibration.npz drives the geometry
  3. hand-eye extrinsics: --hand-eye maps the camera into the Fixed_Jaw frame.
     Without it the cube position is in camera coordinates and meaningless.
  4. First runs: --max-delta at or below the trained 0.03, and a hand on the power.

check_load_channel_parity() runs before anything moves; see LOAD_CHANNELS.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import cv2
import numpy as np

from so101_lift import aruco_pose as AP
from so101_lift import so101_calib as C
from so101_lift.training.policy import load_policy

from . import collision
from .camera import draw_banner, draw_cube_faces
from .collision import guarded_step
from .console import StopKey, setup_run_log
from .observation import build_obs, check_load_channel_parity
from .preflight import (
    add_connection_options,
    add_workspace_options,
    camera_calibration,
    deployment_limits,
    latch_cube,
)
from .servos import (
    build_bus,
    dump_present_vs_goal,
    ramp_to_home,
    read_rad,
    wait_settle,
    write_rad,
)


def main():
    p = argparse.ArgumentParser()
    add_connection_options(p)
    p.add_argument("--max-delta", type=float, default=0.03,
                   help="rad per step per joint (ALL joints incl. gripper). Default "
                        "0.03 = the consolidated policy's trained max_delta_rad; "
                        "lower for a cautious first run.")
    p.add_argument("--seconds", type=float, default=8.0,
                   help="episode length; MUST cover reach+grasp+lift (the policy "
                        "runs the whole task itself -- no scripted phases)")
    p.add_argument("--action-smooth", type=float, default=0.0, metavar="BETA",
                   help="first-order low-pass on the policy command to damp jitter: "
                        "a = BETA*a_prev + (1-BETA)*a. 0 = off (raw policy, clean "
                        "default); ~0.5 smooths noticeably with ~1-step lag. Deploy-"
                        "side stopgap for a policy trained without a smoothness "
                        "penalty; the real fix is a smoothness retrain.")
    p.add_argument("--hold-grasp", action="store_true",
                   help="maintained grasp: once the jaw closes on the cube "
                        "(grasp_frac < --hold-grasp-frac) keep the GRIPPER commanded "
                        "shut for the rest of the run so it can't drift open and drop "
                        "the cube mid-lift. The ARM stays policy-driven (this is NOT "
                        "the scripted lift) -- only the gripper channel is held. Needed "
                        "because load is zeroed so the real grip is marginal vs sim.")
    p.add_argument("--hold-grasp-frac", type=float, default=0.20, metavar="F",
                   help="grasp_frac (0 closed .. 1 open) below which --hold-grasp "
                        "latches the gripper shut (default 0.20 = jaw clamped).")
    p.add_argument("--settle-tol", type=float, default=0.0, metavar="RAD",
                   help="if >0, after each step wait until every ARM servo's present "
                        "is within RAD of its goal before the policy acts again. This "
                        "was the overshoot fix for the GRASP-ONLY policies (BH/BL/BQ), "
                        "which never trained under it. The consolidated pick-and-lift "
                        "(CB) trains at 20Hz continuous WITHOUT any settle, so it runs "
                        "OFF by default (0): forcing a settle makes it stop-start, "
                        "~9x too slow, and OOD vs the smooth sim rollout (152/160 "
                        "steps hit the timeout on the first hardware run and it "
                        "dropped the cube). Only set >0 for a grasp-only policy. The "
                        "GRIPPER is always excluded (it can't reach goal once closed).")
    p.add_argument("--settle-timeout", type=float, default=0.4, metavar="S",
                   help="max seconds to wait for a single settle before giving up")
    p.add_argument("--dry-run", action="store_true",
                   help="compute and print actions without writing to the servos")
    add_workspace_options(p)
    a = p.parse_args()

    log, logpath = setup_run_log(a)
    print(f"logging this run to {logpath}")

    check_load_channel_parity()

    model, obs_fn = load_policy(a.ckpt, a.vecnormalize, log)

    K, dist, T_cam_in_jaw = camera_calibration(a, log)
    limits = deployment_limits(log)
    detector = AP.make_detector(refine=True)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")

    bus = build_bus(a.port)
    q = read_rad(bus)
    print("present:", np.round(q, 3).tolist())

    latch = latch_cube(a, log, cap, q, detector, K, dist, T_cam_in_jaw)
    if latch is None:
        bus.disconnect()
        cap.release()
        cv2.destroyAllWindows()
        return
    cube, cube_yaw = latch

    # Emergency stop: SPACE (or q) halts motion immediately and freezes the arm
    # where it is. Works headless via the terminal (cbreak stdin) and, under
    # --live, via the video window too. Covers the home ramp as well. Ctrl-C
    # still aborts -- cbreak keeps signal characters enabled.
    with StopKey() as stopkey:
        if a.home:
            q = ramp_to_home(bus, q, limits, a.max_delta, a.control_hz, stopkey, log)
            if q is None:                       # space pressed during homing
                bus.disconnect(); cap.release(); cv2.destroyAllWindows()
                return

        target = q.copy()
        dt = 1.0 / a.control_hz
        steps = int(a.seconds * a.control_hz)
        q_prev = q.copy()
        print("running the LEARNED reach->grasp->lift -- press SPACE (or q) to STOP.")
        if a.no_collision_guard:
            print("WARNING: collision guard DISABLED (--no-collision-guard).")
            log.info("collision guard DISABLED")
        guard_hits, t = 0, -1
        act_prev = np.zeros(len(C.NAMES))          # EMA state for --action-smooth
        held = False                               # --hold-grasp latch (gripper only)
        for t in range(steps):
            t0 = time.time()
            q = read_rad(bus)
            # Finite-differenced, not a sensor: Present_Speed is a separate register
            # with its own unknown scaling, and the observation only carries 0.1*qd.
            qd = (q - q_prev) / dt
            q_prev = q.copy()
            frame = None
            if a.live:
                ok_f, frame = cap.read()
                if not ok_f:
                    frame = None
            # Load obs is fed as ZEROS (raw_load=None): the policy trained with
            # zero_load, so the OOD hardware Present_Load is never used. The cube is
            # the ONE-SHOT latch from the home view (base frame, FK-stable); there is
            # no closed-loop re-detection (tried on hardware: the wrist camera loses the
            # cube on descent, so re-detecting dragged the target further off).
            obs = build_obs(q, target, cube, cube_yaw, limits, raw_load=None, qd=qd)
            action, _ = model.predict(obs_fn(obs), deterministic=True)
            action = np.asarray(action, float).reshape(-1)
            # Optional command low-pass (EMA). The policy trained with no action-
            # smoothness penalty, so its deterministic commands dither (~0.28 |Δa|/
            # step in sim) and read as jitter that can knock the cube. This is a
            # standard first-order filter on the command, not a task override; 0 =
            # off (raw policy, the clean default). ~0.5 blends half the previous
            # command (smoother, adds ~1-step lag). The real fix is a smoothness
            # retrain (runs/CE_*); this is the deploy-side stopgap.
            if a.action_smooth > 0:
                action = a.action_smooth * act_prev + (1 - a.action_smooth) * action
            act_prev = action.copy()
            # Maintained grasp: once the jaw has closed on the cube (grasp_frac below
            # --hold-grasp-frac), keep the gripper commanded fully shut for the rest
            # of the run so it can't dither/drift open and drop the cube mid-lift
            # (the sim grasp is firm enough to tolerate the policy's gripper jitter;
            # the real grip is marginal -- load is zeroed -- so it slips). This is
            # grasp MAINTENANCE, not a scripted lift: the arm (joints 0..4) keeps
            # running the LEARNED lift; only the gripper channel is held. 0 = off.
            if a.hold_grasp and not held and float(obs[27]) < a.hold_grasp_frac:
                held = True
                log.info("GRASP HELD t=%d (grasp_frac=%.2f) -- gripper clamped shut",
                         t, float(obs[27]))
                print(f"\n*** GRASP HELD at t={t} -- keeping jaw shut through the "
                      f"lift (arm still policy-driven). ***")
            if held:
                action[5] = -1.0                       # drive gripper fully closed
            # ONE step scale for ALL joints incl. the gripper = the trained
            # max_delta_rad (0.03). The policy runs the entire reach->grasp->lift by
            # itself; nothing here latches the grip, squares the wrist, or scripts a
            # lift. The only intervention is the safety guard below.
            delta = np.clip(action, -1, 1) * a.max_delta
            if a.no_collision_guard:
                target = np.clip(target + delta, limits[:, 0], limits[:, 1])
                frac = 1.0
            else:
                target, frac = guarded_step(target, delta, limits)
                if frac < 1.0:
                    guard_hits += 1
                    kind, ga, gb, gdist = collision.last_collision or ("?", "?", "?", 0.0)
                    log.info("collision-guard t=%d: step scaled to %.2f "
                             "(%s: %s<->%s dist=%.4f)", t, frac, kind, ga, gb, gdist)
            if not a.dry_run:
                write_rad(bus, target, limits)
                if a.settle_tol > 0:
                    # Settle the ARM joints only; the gripper (5) is excluded --
                    # once it closes on the cube it can't reach goal, so gating on
                    # it would time out every close step (see wait_settle).
                    check = np.array([True]*5 + [False])
                    ok_s, _, waited = wait_settle(bus, target, limits,
                                                  a.settle_tol, a.settle_timeout,
                                                  check=check)
                    if not ok_s:
                        log.info("settle t=%d: TIMEOUT after %.3fs (tol=%.4f rad)",
                                 t, waited, a.settle_tol)
            else:
                print(f"{t:3d} action {np.round(action, 2).tolist()}")

            r4 = lambda v: [round(float(x), 4) for x in v]
            log.info("tick %s", json.dumps({
                "t": t,
                "q": r4(q), "qd": r4(qd),
                "action": [round(float(x), 3) for x in action], "target": r4(target),
                "ee": r4(obs[18:21]), "cube": r4(obs[21:24]), "cube_ee": r4(obs[24:27]),
                "grasp": round(float(obs[27]), 3), "wrote": not a.dry_run,
            }))

            stop = stopkey.pressed()            # terminal spacebar (headless-safe)
            if a.live and frame is not None:
                draw_cube_faces(frame, detector, K, dist, a.marker_size)
                draw_banner(frame, f"LIVE step {t}/{steps}  latched cube -- "
                        f"SPACE/q to STOP", (0, 200, 255))
                cv2.imshow("deploy: live (SPACE/q=stop)", frame)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 32):  # 32 = space
                    stop = True
            if stop:
                # Freeze: command the current measured pose so the arm stops
                # where it is instead of coasting on toward the last target.
                if not a.dry_run:
                    write_rad(bus, read_rad(bus), limits)
                print(f"\n*** STOP (space) at step {t}/{steps} -- arm holding at "
                      f"current position. ***")
                log.info("STOP (space) at t=%d/%d -- holding", t, steps)
                break
            time.sleep(max(0.0, dt - (time.time() - t0)))
        else:
            log.info("run complete: %d steps", steps)
        if not a.no_collision_guard:
            msg = f"collision guard trimmed {guard_hits}/{t + 1} steps"
            print(msg); log.info(msg)
        if not a.dry_run:
            dump_present_vs_goal(bus, log)

    log.info("deploy end")
    bus.disconnect()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
