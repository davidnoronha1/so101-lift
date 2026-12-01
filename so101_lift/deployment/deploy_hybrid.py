#!/usr/bin/env python3
"""Run a trained SO101Lift policy on the real arm.

Deliberately thin. Every piece of task logic lives somewhere both sim and
hardware use: so101_calib for ticks<->radians, aruco_pose for the cube estimate,
lift_env for the observation layout. If this file starts growing task logic,
something has leaked across the sim2real boundary and the two sides will drift.

    python -m so101_lift.deployment.deploy --ckpt runs/vision/best_model.zip --port /dev/ttyACM1 --camera 0

PRE-FLIGHT, in order -- do not skip:
  1. python scripts/calibration/signcheck.py --port ...   must print ALL CHECKED JOINTS MATCH.
     DONE 2026-08-07 (arm_base -1, rest +1). Re-run after any re-horn or servo
     swap.
  2. scripts/hardware_setup/calibrate_camera.py must have been run; calibration.npz drives the geometry
  3. hand-eye extrinsics: --hand-eye maps the camera into the Fixed_Jaw frame.
     Without it the cube position is in camera coordinates and meaningless.
     STILL TO DO -- this is the only remaining blocker.
  4. First runs: --max-delta well below the trained 0.08, and a hand on the power.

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
from .camera import draw_banner, detect_cube_base, draw_cube_faces
from .collision import guarded_step
from .console import StopKey, setup_run_log
from .observation import build_obs, check_load_channel_parity, load_gripper_map
from .preflight import (
    add_connection_options,
    add_workspace_options,
    camera_calibration,
    deployment_limits,
    latch_cube,
)
from .scripted import scripted_align, scripted_lift
from .servos import (
    build_bus,
    dump_present_vs_goal,
    ramp_to_home,
    read_load,
    read_rad,
    wait_settle,
    write_rad,
)


def main():
    p = argparse.ArgumentParser()
    add_connection_options(p)
    p.add_argument("--max-delta", type=float, default=0.08,
                   help="rad per step per joint; lower than training for first runs")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--grasp-latch", action="store_true",
                   help="once the arm is positioned on the cube and the policy first "
                        "commands a close, LATCH the gripper shut and freeze the arm, "
                        "ignoring the policy's post-grasp gripper thrashing (in sim a "
                        "grasp ends the episode, so the policy has no trained "
                        "post-grasp behaviour -- on hardware it grabs then re-opens).")
    p.add_argument("--latch-horiz", type=float, default=0.03, metavar="M",
                   help="grasp-latch trigger: max horizontal cube-ee distance (m)")
    p.add_argument("--latch-z", type=float, default=0.02, metavar="M",
                   help="grasp-latch trigger: max |cube-ee z| (m)")
    p.add_argument("--align-before-close", action="store_true",
                   help="at the grasp-latch trigger, rotate the wrist (joint 4) to "
                        "null the yaw error between the jaw closing axis and the "
                        "cube face BEFORE closing (scripted_align). Stopgap for "
                        "BQ's trained ~13deg yaw error at grasp (align_floor=0.5 "
                        "in training only ever gives partial credit for diagonal), "
                        "which reads on hardware as consistently clipping a corner "
                        "instead of a face. No effect without --grasp-latch.")
    p.add_argument("--lift-after-grasp", action="store_true",
                   help="hybrid pick-and-lift: after the grasp latches and holds "
                        "--lift-hold-steps, run the scripted vertical lift (raise "
                        "the arm to home while holding the grip) and finish. "
                        "Requires --grasp-latch.")
    p.add_argument("--lift-hold-steps", type=int, default=10, metavar="N",
                   help="steps to hold the latched grip before the scripted lift "
                        "(lets the jaws settle firmly on the cube first)")
    p.add_argument("--gripper-max-delta", type=float, default=0.08, metavar="RAD",
                   help="step scale for the GRIPPER joint (index 5) only; kept at "
                        "the trained 0.08 so the jaw closes decisively even when "
                        "--max-delta throttles the arm to a small value for settle.")
    p.add_argument("--settle-tol", type=float, default=0.0, metavar="RAD",
                   help="if >0, after each step wait until every servo's present "
                        "is within RAD of its goal before the policy acts again "
                        "(kills the lag/momentum lateral overshoot; pair with a "
                        "small --max-delta e.g. 0.03). 0 = off (20Hz open loop).")
    p.add_argument("--settle-timeout", type=float, default=0.4, metavar="S",
                   help="max seconds to wait for a single settle before giving up")
    p.add_argument("--dry-run", action="store_true",
                   help="compute and print actions without writing to the servos")
    # Load obs is ZEROED BY DEFAULT. The hardware servo Present_Load saturates/
    # sign-flips vs the sim actuator force the policy trained on (shoulder +0.67 sim
    # vs -1.0 hw) -- an OOD input that stalled the reach ~4cm short of the cube
    # (deploy-20260826-155740). BH does not depend on load (sim zeroing 0.35->0.50),
    # and zeroing it FIXED the hardware grasp (2026-08-26, confirmed). --use-load
    # opts back into the raw hardware channels for diagnostics only.
    p.add_argument("--use-load", action="store_true",
                   help="feed the raw hardware Present_Load on obs[12:18] instead of "
                        "zero. OFF by default: hardware load is OOD vs sim and stalls "
                        "the reach; zeroing it fixed the grasp. Diagnostics only.")
    p.add_argument("--zero-load", action="store_true",
                   help="deprecated no-op: load is zeroed by default now (see "
                        "--use-load). Kept so older commands still run.")
    p.add_argument("--closed-loop", action="store_true",
                   help="re-detect the cube from the wrist camera EVERY step and "
                        "EMA-update its x,y (keeping the latched z and yaw), instead "
                        "of one latch from the far home view. Corrects the ~1.5cm "
                        "lateral hand-eye/latch bias as the camera closes in "
                        "(deploy-20260826 max-delta-0.08 runs). Holds the last "
                        "estimate when no marker is seen; rejects >5cm outlier jumps.")
    p.add_argument("--closed-loop-alpha", type=float, default=0.25, metavar="A",
                   help="EMA weight for the closed-loop cube x,y update (default "
                        "0.25). Lower = smoother/slower to trust new detections.")
    p.add_argument("--action-smooth", type=float, default=0.0, metavar="BETA",
                   help="EMA smoothing on the policy action to damp the jerky "
                        "approach that knocks the cube (BH trained with no action "
                        "smoothness penalty). 0 = raw policy (default); ~0.5 blends "
                        "half the previous action; higher = smoother but laggier.")
    p.add_argument("--shim-m", type=float, default=0.0, metavar="M",
                   help="height (m) the physical cube is shimmed ABOVE the table "
                        "(a platform under the cube to cancel the base riser so the "
                        "strong flush-trained BH policy grasps at its own height). "
                        "Adds to the snapped cube z. Use ~0.015 with BH to fully "
                        "cancel BASE_RISER_M; 0 (default) for a cube directly on the "
                        "table (use a riser-trained policy then).")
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

    latch = latch_cube(a, log, cap, q, detector, K, dist, T_cam_in_jaw, a.shim_m)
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
        if load_gripper_map() is None:
            print("no load_characterisation.json deploy_map -- sending zero load. "
                  "Run measure_load.py --phase gripper to enable the grasp channel.")
        print("running -- press SPACE (or q) to STOP immediately.")
        if a.no_collision_guard:
            print("WARNING: collision guard DISABLED (--no-collision-guard).")
            log.info("collision guard DISABLED")
        guard_hits, cl_hits, t = 0, 0, -1
        act_prev = np.zeros(len(C.NAMES))   # EMA state for --action-smooth
        latched, latch_target, latch_t = False, None, -1   # --grasp-latch state
        for t in range(steps):
            t0 = time.time()
            q = read_rad(bus)
            # Finite-differenced, not a sensor: Present_Speed is a separate register
            # with its own unknown scaling, and the observation only carries 0.1*qd.
            qd = (q - q_prev) / dt
            q_prev = q.copy()
            # One camera read per tick, shared by closed-loop tracking and --live.
            frame = None
            if a.closed_loop or a.live:
                ok_f, frame = cap.read()
                if not ok_f:
                    frame = None
            # Closed-loop: re-detect the cube and EMA-nudge its x,y toward the fresh
            # base-frame estimate (z and yaw stay latched). Corrects the ~1.5cm
            # lateral latch bias as the camera closes in; holds last on a miss and
            # rejects >5cm outlier jumps so a spurious detection cannot yank the arm.
            if a.closed_loop and frame is not None:
                est = detect_cube_base(frame, q, T_cam_in_jaw, K, dist,
                                       detector, a.marker_size)
                if est is not None:
                    nx, ny = float(est.position[0]), float(est.position[1])
                    jump = float(np.hypot(nx - cube[0], ny - cube[1]))
                    if jump < 0.05:
                        al = a.closed_loop_alpha
                        cube[0] = (1 - al) * cube[0] + al * nx
                        cube[1] = (1 - al) * cube[1] + al * ny
                        cl_hits += 1
                    else:
                        log.info("closed-loop t=%d: rejected %.1fcm jump", t, jump * 100)
            obs = build_obs(q, target, cube, cube_yaw, limits,
                            raw_load=(read_load(bus) if a.use_load else None), qd=qd)
            action, _ = model.predict(obs_fn(obs), deterministic=True)
            action = np.asarray(action, float).reshape(-1)
            # Low-pass the action to smooth the jerky approach that knocks the cube.
            # BH trained with action_delta_penalty=0, so its per-step commands can
            # jump; at a larger --max-delta that shows as visible jerk. EMA toward
            # the new action; 0 = off (raw policy), higher = smoother/laggier.
            if a.action_smooth > 0:
                action = a.action_smooth * act_prev + (1 - a.action_smooth) * action
            act_prev = action.copy()
            # Grasp latch: once positioned on the cube and the policy first commands
            # a close (act[5]<0), freeze the arm and drive the gripper shut, ignoring
            # the policy from then on -- it has no trained post-grasp behaviour and
            # otherwise flip-flops the jaw open/closed and drops the cube.
            if a.grasp_latch and not latched:
                horiz = float(np.hypot(obs[24], obs[25])); dz = abs(float(obs[26]))
                if horiz < a.latch_horiz and dz < a.latch_z and action[5] < 0:
                    latched = True; latch_t = t
                    if a.align_before_close and not a.dry_run:
                        q = scripted_align(bus, q, cube_yaw, limits, a.max_delta,
                                           a.control_hz, stopkey, log)
                        target = q.copy()
                    latch_target = target.copy()
                    latch_target[5] = limits[5, 0]     # drive gripper fully closed
                    log.info("GRASP LATCH t=%d horiz=%.3f dz=%.3f -- arm held, "
                             "gripper closing", t, horiz, dz)
                    print(f"\n*** GRASP LATCH at t={t} (horiz={horiz*1000:.0f}mm "
                          f"dz={dz*1000:.0f}mm) -- holding grip. ***")
            if latched:
                target = latch_target.copy()
                frac = 1.0
            else:
                # Per-joint step scale: arm joints use --max-delta (small, for the
                # precise settle-tracked approach), but the GRIPPER (index 5) uses its
                # own --gripper-max-delta so it closes DECISIVELY. Throttling the jaw to
                # the arm's 0.03 made it inch shut and nudge the cube off-centre.
                mdvec = np.full(len(action), a.max_delta)
                mdvec[5] = a.gripper_max_delta
                delta = np.clip(action, -1, 1) * mdvec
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
                    # Settle on the ARM joints only; the gripper (5) is excluded --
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
                "load": [round(float(x), 3) for x in obs[12:18]],
                "ee": r4(obs[18:21]), "cube": r4(obs[21:24]), "cube_ee": r4(obs[24:27]),
                "grasp": round(float(obs[27]), 3), "wrote": not a.dry_run,
            }))

            # Hybrid lift: once the grip has been latched and held to confirm it,
            # hand off to the scripted vertical lift and finish.
            if (a.lift_after_grasp and latched and not a.dry_run
                    and t - latch_t >= a.lift_hold_steps):
                q = scripted_lift(bus, read_rad(bus), latch_target, limits,
                                  a.max_delta, a.control_hz, stopkey, log)
                break

            stop = stopkey.pressed()            # terminal spacebar (headless-safe)
            if a.live and frame is not None:
                # Reuse the tick's frame (already grabbed above).
                draw_cube_faces(frame, detector, K, dist, a.marker_size)
                tag = "closed-loop cube" if a.closed_loop else "latched cube"
                draw_banner(frame, f"LIVE step {t}/{steps}  {tag} -- "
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
        if a.closed_loop:
            msg = f"closed-loop cube updates {cl_hits}/{t + 1} steps"
            print(msg); log.info(msg)
        if not a.dry_run:
            dump_present_vs_goal(bus, log)

    log.info("deploy end")
    bus.disconnect()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
