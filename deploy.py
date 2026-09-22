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

    python deploy.py --ckpt runs/CB_pixlift_from_scratch/best_model.zip \
        --port /dev/ttyACM0 --camera 0 --home --live

PRE-FLIGHT, in order -- do not skip:
  1. python calibration/signcheck.py --port ...   must print ALL CHECKED JOINTS MATCH.
     DONE 2026-08-07 (arm_base -1, rest +1). Re-run after any re-horn or servo
     swap -- do NOT use verify_on_hardware.py, its `measured_sign` came from a
     human reading a prose description and it was wrong on three of six.
  2. hardware_setup/calibrate_camera.py must have been run; calibration.npz drives the geometry
  3. hand-eye extrinsics: --hand-eye maps the camera into the Fixed_Jaw frame.
     Without it the cube position is in camera coordinates and meaningless.
  4. First runs: --max-delta at or below the trained 0.03, and a hand on the power.

check_load_channel_parity() runs before anything moves; see LOAD_CHANNELS.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import select
import sys
import termios
import time
import tty

import cv2
import numpy as np

import aruco_pose as AP
import so101_calib as C

try:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
except ImportError as e:  # pragma: no cover - hardware-only path
    sys.exit(f"Could not import lerobot motor classes: {e}")


class StopKey:
    """Non-blocking SPACE/q watch on the controlling terminal, for an e-stop.

    Puts the tty in cbreak mode so a single keypress is readable without Enter,
    and polls with a zero timeout so the 20 Hz control loop never blocks on it.
    `pressed()` returns True once SPACE or q has been hit. A no-op (always False)
    when stdin is not a tty -- piped, nohup, or launched by a harness -- so the
    --live window's own key handling stays the stop path there. Ctrl-C still
    aborts: cbreak leaves signal characters enabled.
    """

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self._old = None

    def __enter__(self):
        if self.fd is not None:
            self._old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def pressed(self) -> bool:
        if self.fd is None:
            return False
        hit = False
        while select.select([self.fd], [], [], 0)[0]:
            if os.read(self.fd, 1) in (b" ", b"q"):
                hit = True
        return hit

    def __exit__(self, *exc):
        if self.fd is not None and self._old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._old)


def setup_run_log(args):
    """Open deploy-<TIMESTAMP>.log and record the run's config.

    Returns (logger, path). Per-tick records are JSON after a `tick ` prefix so
    the file greps cleanly (`grep '^.* tick ' | sed 's/.*tick //' | jq`), while
    setup/latch/home/stop events are plain text on their own lines.
    """
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = f"deploy-{ts}.log"
    log = logging.getLogger("deploy")
    log.handlers.clear()               # fresh handler per run (own file)
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s",
                                      datefmt="%H:%M:%S"))
    log.addHandler(fh)
    log.info("deploy start %s", ts)
    log.info("args %s", json.dumps({k: (v if isinstance(v, (int, float, bool, type(None)))
                                        else str(v)) for k, v in vars(args).items()}))
    return log, path


def build_bus(port):
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    return bus


def read_rad(bus) -> np.ndarray:
    """Present position -> MJCF radians. RANGE_0_100 is bypassed on purpose:
    normalized units mean different physical angles per joint and change
    silently if a calibration file appears."""
    raw = bus.sync_read("Present_Position", normalize=False)
    return C.ticks_to_rad(np.array([raw[n] for n in C.NAMES], float))


def read_load(bus) -> np.ndarray:
    """Present_Load -> signed [-1, 1]. Same decode as measure_load.decode_load:
    10 bits of magnitude with 0x400 as the direction sign, which some lerobot
    versions pre-decode."""
    raw = bus.sync_read("Present_Load", normalize=False)
    out = []
    for n in C.NAMES:
        v = int(round(raw[n]))
        if abs(v) > 1023:
            out.append((-1.0 if (v & 0x400) else 1.0) * (v & 0x3FF) / 1023.0)
        else:
            out.append(v / 1023.0)
    return np.array(out, float)


def write_rad(bus, q: np.ndarray, limits: np.ndarray):
    q = np.clip(q, limits[:, 0], limits[:, 1])
    ticks = C.rad_to_ticks(q)
    bus.sync_write("Goal_Position",
                   {n: int(round(t)) for n, t in zip(C.NAMES, ticks)},
                   normalize=False)


def wait_settle(bus, goal: np.ndarray, limits: np.ndarray, tol_rad: float,
                timeout_s: float, check=None, poll_hz: float = 100.0):
    """Block until the CHECKED servos' Present_Position are within tol_rad of
    `goal`, or timeout_s elapses. Returns (settled: bool, present, waited_s).

    `check` is a boolean mask over joints (default: all). The GRIPPER is excluded
    by the caller: once its jaws close on the cube the cube physically blocks the
    servo, so it can NEVER reach goal -- gating on it made every close step wait
    the full timeout (the "gripper closes really slowly" + the slow jaw nudging
    the cube off-centre). The arm joints (positioning) are what must settle.

    Why: deploy's `target` is an OPEN-LOOP integrator that marches at
    max_delta/tick whether or not the real servo -- which lags ~2-3 control steps
    (measured 100-150ms), MORE than the 1-2 steps the policy trained against --
    has caught up. So the policy reacts to a q that lags more on hardware than in
    sim, over-drives the base swing, and bakes a systematic +x lateral overshoot
    into the committed target early in the descent (CC8: BH and BK4 both land
    ~2.3-2.9cm past the cube, same side, every run). Waiting for present~=goal
    each step forces the arm to actually TRACK the commanded trajectory
    step-for-step, removing the lag/momentum that causes the overshoot."""
    goal = np.clip(goal, limits[:, 0], limits[:, 1])
    if check is None:
        check = np.ones(len(goal), bool)
    period = 1.0 / poll_hz
    t0 = time.time()
    present = read_rad(bus)
    while time.time() - t0 < timeout_s:
        present = read_rad(bus)
        if float(np.max(np.abs((present - goal)[check]))) <= tol_rad:
            return True, present, time.time() - t0
        time.sleep(period)
    return False, present, time.time() - t0


def dump_present_vs_goal(bus, log=None):
    """Steady-state servo tracking readout: Present vs Goal for every joint, in
    ticks and physical degrees (sign-correct via ticks_to_rad). Run at a freeze/
    stall to split the two remaining hypotheses for the deploy miss (CC6 sec 6.5,
    sec 8): a servo that has NOT reached its commanded angle (d_deg != 0 -> a
    controls/tracking problem: P-gain, backlash) vs a servo that HAS (d_deg ~= 0
    while the gripper is still off -> FK/geometry -> signcheck.py). Reads only."""
    pres = bus.sync_read("Present_Position", normalize=False)
    goal = bus.sync_read("Goal_Position", normalize=False)
    p = np.array([pres[n] for n in C.NAMES], float)
    g = np.array([goal[n] for n in C.NAMES], float)
    d_deg = np.degrees(C.ticks_to_rad(p) - C.ticks_to_rad(g))
    print("\n-- present vs goal (servo steady-state tracking) --")
    print(f"{'joint':<12}{'id':>4}{'present':>9}{'goal':>9}{'d_ticks':>9}{'d_deg':>8}")
    for i, n in enumerate(C.NAMES):
        print(f"{n:<12}{C.MOTOR_IDS[i]:>4}{p[i]:>9.0f}{g[i]:>9.0f}"
              f"{p[i] - g[i]:>9.0f}{d_deg[i]:>+8.2f}")
    if log is not None:
        log.info("present_vs_goal present=%s goal=%s d_deg=%s",
                 p.tolist(), g.tolist(), [round(float(x), 2) for x in d_deg])


def draw_cube_faces(frame, detector, K, dist, marker_size):
    """Outline + id + axes for each detected cube face (ids 0..5); return count.

    Display only -- uses the SAME marker_size solvePnP gets so the drawn axes
    match what the policy is fed. Never affects the latched estimate."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return 0
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    s = marker_size
    obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0],
                    [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
    n = 0
    for c, i in zip(corners, ids.flatten()):
        if not 0 <= int(i) <= 5:
            continue
        n += 1
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            cv2.drawFrameAxes(frame, K, dist, rvec, tvec, s * 0.6, 2)
    return n


def _banner(frame, text, colour=(0, 220, 0)):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (30, 30, 30), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)


def ramp_to_home(bus, q, limits, max_delta, control_hz, stopkey=None, log=None):
    """Slowly drive the arm to the sim home pose, then return the reached q.

    S1 starts EVERY episode from this pose (lift_env.py:407); starting the
    policy from any other pose is an out-of-distribution state and it misbehaves
    (the "went right and down" failure). The cube is latched BEFORE this in the
    base frame, so moving the arm here does not invalidate it. Writes servos even
    under --dry-run, because a valid policy run requires physically being here.

    The COMMANDED target is advanced toward home, NOT the measured position.
    Feetech torque ~= kp*(goal - present); if the goal only ever sits max_delta
    ahead of the *measured* q, a joint lagging under gravity (e.g. the shoulder
    lifting the whole arm from a drooped start) keeps a tiny error and tiny
    torque, so it stalls partway. Marching the goal itself to home lets the error
    -- and thus torque -- grow when a joint falls behind, then holding home lets
    the servo close the gap under full authority.
    """
    from lift_env import TaskConfig
    # MUST match lift_env.py:407 self._home. Base comes from TaskConfig so the
    # two cannot silently drift; the rest are the fixed home joint angles.
    home = np.array([TaskConfig().home_base_rot, -1.57, 1.57, 1.57, -1.57, 1.4])
    home = np.clip(home, limits[:, 0], limits[:, 1])
    dt = 1.0 / control_hz
    print(f"homing to {np.round(home, 3).tolist()} -- KEEP A HAND ON POWER "
          f"(big sweep from {np.round(q, 2).tolist()})")
    target = q.copy()
    # Phase 1: march the commanded target to home at <= max_delta/tick (bounded
    # speed for safety), independent of how far the arm actually lags behind.
    for _ in range(int(30 * control_hz)):           # hard cap ~30s
        t0 = time.time()
        target = np.clip(target + np.clip(home - target, -max_delta, max_delta),
                         limits[:, 0], limits[:, 1])
        write_rad(bus, target, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)   # freeze where it is now
            print("\n*** STOP (space) during homing -- arm holding. ***")
            if log is not None:
                log.info("STOP (space) during homing -- holding")
            return None
        time.sleep(max(0.0, dt - (time.time() - t0)))
        if np.max(np.abs(home - target)) <= 1e-3:
            break
    # Phase 2: hold home so lagging joints finish under full position error.
    for _ in range(int(2.0 * control_hz)):
        t0 = time.time()
        write_rad(bus, home, limits)
        if stopkey is not None and stopkey.pressed():
            write_rad(bus, read_rad(bus), limits)   # freeze where it is now
            print("\n*** STOP (space) during homing -- arm holding. ***")
            if log is not None:
                log.info("STOP (space) during homing -- holding")
            return None
        time.sleep(max(0.0, dt - (time.time() - t0)))
    q = read_rad(bus)
    resid = home - q
    print(f"at home: {np.round(q, 3).tolist()}  residual(deg) "
          f"{np.round(np.degrees(resid), 1).tolist()}")
    if log is not None:
        log.info("home reached q=%s resid_deg=%s", np.round(q, 3).tolist(),
                 np.round(np.degrees(resid), 1).tolist())
    if np.max(np.abs(resid)) > 0.12:               # ~7 deg
        stuck = [C.NAMES[i] for i in np.where(np.abs(resid) > 0.12)[0]]
        print(f"  WARNING: {stuck} did not reach home (>7 deg off). Likely a "
              "gravity/torque stall -- the servo cannot hold this pose against "
              "load. The policy will start OFF-home; do NOT trust the run. Try a "
              "start pose that needs less lift, or check servo torque limits.")
    return q


def load_policy(ckpt, vecnormalize, log):
    """Return (model, obs_fn). SAC loads directly. PPO trains under VecNormalize,
    so its policy expects NORMALIZED observations -- feeding raw obs is not an
    error, it silently scales the input wrong and the arm behaves like a
    different, broken policy. Mirror diag_lift.load_any: load the saved obs_rms
    and return a normalizer. SAC gets the identity."""
    import pickle
    from stable_baselines3 import PPO, SAC

    try:
        model = SAC.load(ckpt, device="cpu")
        log.info("policy: SAC (raw obs)")
        return model, (lambda o: o)
    except Exception:
        model = PPO.load(ckpt, device="cpu")

    if vecnormalize == "none":
        log.warning("policy: PPO with --vecnormalize none -- obs NOT normalized; "
                    "this is almost certainly wrong unless the policy trained "
                    "without VecNormalize")
        return model, (lambda o: o)
    if vecnormalize == "auto":
        # Prefer the stats PAIRED with best_model. The plain vecnormalize.pkl is
        # end-of-run; for a run that peaked early and decayed, deploying best_model
        # with those stats mis-scales the obs and the policy underperforms. The
        # training callback now writes best_vecnormalize.pkl alongside best_model.
        d = os.path.dirname(ckpt)
        paired = os.path.join(d, "best_vecnormalize.pkl")
        stats = (paired if os.path.basename(ckpt).startswith("best_model")
                 and os.path.exists(paired) else os.path.join(d, "vecnormalize.pkl"))
    else:
        stats = vecnormalize
    if not os.path.exists(stats):
        sys.exit(f"PPO checkpoint needs VecNormalize stats but {stats} is missing. "
                 "Pass --vecnormalize <path>, or --vecnormalize none to run "
                 "un-normalized (usually wrong).")
    with open(stats, "rb") as f:
        vn = pickle.load(f)
    eps, clip = vn.epsilon, vn.clip_obs
    mean, var = vn.obs_rms.mean, vn.obs_rms.var
    log.info("policy: PPO, obs normalized from %s", stats)
    return model, (lambda o: np.clip((o - mean) / np.sqrt(var + eps),
                                     -clip, clip).astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vecnormalize", default="auto",
                   help="PPO obs-normalization stats: 'auto' finds "
                        "vecnormalize.pkl next to --ckpt, 'none' skips it, or a "
                        "path. Ignored for SAC. A PPO policy fed RAW obs produces "
                        "silent garbage, so this must match training.")
    p.add_argument("--port", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="hardware_setup/calibration.npz")
    p.add_argument("--hand-eye", default="calibration/hand_eye.npy",
                   help="4x4 camera pose in the Fixed_Jaw frame")
    p.add_argument("--control-hz", type=float, default=20.0,
                   help="MUST match TaskConfig.control_hz the policy trained at")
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
    p.add_argument("--marker-size", type=float, default=0.020, metavar="M",
                   help="physical black-square edge in metres (default 0.020 for "
                        "the real printed cube). aruco_pose's module default is "
                        "the 23.84mm SIM mesh; using it on real frames inflates "
                        "every cube distance ~19%%, so this MUST be the calipered "
                        "size of the marker on the physical cube.")
    p.add_argument("--live", action="store_true",
                   help="also stream the wrist camera in a window during the run "
                        "(the policy still uses the ONCE-latched cube; this is a "
                        "view of live detections, adds one cap.read per tick). "
                        "Without it, a single latch-confirm window is shown.")
    p.add_argument("--no-show", action="store_true",
                   help="no windows at all (headless / SSH): skip the latch-confirm "
                        "gate and run fully as before.")
    p.add_argument("--no-collision-guard", action="store_true",
                   help="disable the per-tick MuJoCo self/table collision guard "
                        "(would_collide). ON by default -- it is what stops the "
                        "gripper->upper-arm self-jam from deploy-20260821; only "
                        "disable it for debugging with a hand on the power.")
    p.add_argument("--home", action="store_true",
                   help="after latching the cube, ramp the arm to the sim home "
                        "pose (lift_env.py:407) BEFORE running the policy, so S1 "
                        "starts where it was trained. Latch from your camera-"
                        "aiming pose (FK keeps the cube correct), then this moves "
                        "to home. WRITES servos on the ramp even under --dry-run "
                        "(a valid run requires being at home); --dry-run still "
                        "suppresses the POLICY writes.")
    p.add_argument("--allow-ood-cube", action="store_true",
                   help="skip the pre-flight that aborts when the latched cube "
                        "falls outside the trained spawn annulus. The policy is "
                        "out-of-distribution there and will overshoot/jam (every "
                        "failed deploy so far had the cube too close/far); only "
                        "set this if you know the annulus is wrong, not the cube.")
    p.add_argument("--spawn-radius", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="override the pre-flight annulus radius "
                        "range (m) to MATCH the deployed policy's training. Default "
                        "reads TaskConfig.spawn_radius (0.195-0.255); pass 0.18 0.27 "
                        "for a policy trained with --spawn-radius 0.18 0.27 (e.g. BQ).")
    a = p.parse_args()

    log, logpath = setup_run_log(a)
    print(f"logging this run to {logpath}")

    check_load_channel_parity()

    model, obs_fn = load_policy(a.ckpt, a.vecnormalize, log)

    calib = np.load(a.calib)
    K, dist = calib["mtx"], calib["dist"]
    if a.hand_eye.lower() == "none":
        # Ship with NO hand-eye correction: use this when check_localization
        # shows the identity column already lands the cube (a bad/degenerate
        # hand_eye.npy is worse than none -- it adds error rather than removing).
        T_cam_in_jaw = np.eye(4)
        print("hand-eye: IDENTITY (no correction)")
    else:
        try:
            T_cam_in_jaw = np.load(a.hand_eye)
        except FileNotFoundError:
            sys.exit(f"missing {a.hand_eye}: run hand-eye calibration first, or "
                     "pass --hand-eye none to ship without a correction (the "
                     "wrist camera is eye-in-hand, so its base-frame pose is "
                     "FK-dependent and cannot be assumed)")

    he_r = np.degrees(np.arccos(np.clip((np.trace(T_cam_in_jaw[:3, :3]) - 1) / 2, -1, 1)))
    log.info("calib cx=%.1f cy=%.1f | marker_size_mm=%.1f | hand_eye trans_mm=%s rot_deg=%.1f",
             K[0, 2], K[1, 2], a.marker_size * 1000,
             np.round(T_cam_in_jaw[:3, 3] * 1000, 1).tolist(), he_r)

    # Conservative deploy caps, NOT the full mechanical range -- keeps the arm
    # out of the table-fold jam (so101_calib._DEPLOY_CAP; deploy-20260821 log).
    limits = C.deploy_joint_limits()
    log.info("deploy_joint_limits(deg) %s",
             json.dumps([[round(float(np.degrees(lo)), 1), round(float(np.degrees(hi)), 1)]
                         for lo, hi in limits]))
    print("deploy joint limits (deg):")
    for n, (lo, hi) in zip(C.NAMES, limits):
        print(f"  {n:14} [{np.degrees(lo):+7.1f}, {np.degrees(hi):+7.1f}]")
    detector = AP.make_detector(refine=True)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")

    bus = build_bus(a.port)
    q = read_rad(bus)
    print("present:", np.round(q, 3).tolist())

    # Latch the cube once, before moving -- matches lift_env's obs_source="aruco".
    ok, frame = cap.read()
    if not ok:
        sys.exit("could not read a frame")
    T_cam_in_base = fk_camera_pose(q, T_cam_in_jaw)
    est = AP.estimate_cube_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                K, dist, T_cam_in_base, detector=detector,
                                marker_size=a.marker_size)
    if est is None:
        sys.exit("no ArUco detection; reposition the cube into the wrist camera's view")
    cube, cube_yaw = est.position, est.yaw
    # Snap cube z to the KNOWN on-table height, cube_half (0.0151 m) -- what the
    # policy trained on (sim privileged AND sim aruco both read 0.0151). Hardware
    # aruco z is unreliable: it read -9.4..+1.3 mm across deploys (153428: z=-0.0094,
    # impossible for a cube on the table). Trust localization for x,y only.
    # NOTE: this 0.0151 is in the POLICY's frame (flush table at z=0), which
    # build_obs reconciles with the real 15mm-raised base by shifting ee up by
    # BASE_RISER_M -- so keep the cube at its trained height here rather than
    # lowering it (cube_z is a training-constant and must not go OOD).
    from lift_env import TaskConfig as _TC
    # Real on-table cube centre: cube_half above the table, which sits BASE_RISER_M
    # below the base origin (the arm is on a ~15mm plate; see BASE_RISER_M). BI was
    # trained with exactly this geometry (table lowered, cube spawn at
    # cube_half - base_riser_m), so feeding the true low height keeps the policy
    # in-distribution and it descends onto the real cube. (Pre-BI runs snapped to a
    # flush-table 0.0151 and the gripper hovered ~15mm high.)
    z_table = _TC().cube_half + 1e-4 - BASE_RISER_M
    z_raw = float(cube[2])
    cube = np.array([float(cube[0]), float(cube[1]), z_table])
    log.info("cube z snapped %.4f -> %.4f (on-table known height)", z_raw, z_table)
    print(f"cube z snapped {z_raw:+.4f} -> {z_table:+.4f} (known on-table height)")
    print(f"cube latched at {np.round(cube, 4).tolist()} "
          f"yaw {np.degrees(cube_yaw):.1f} deg from {est.n_markers} face(s)")
    log.info("latch cube=%s yaw_deg=%.1f n_markers=%d ids=%s spread_mm=%.1f cam=%s",
             np.round(cube, 4).tolist(), np.degrees(cube_yaw), est.n_markers,
             list(est.ids), est.spread * 1000,
             np.round(T_cam_in_base[:3, 3], 4).tolist())

    # Pre-flight: is the latched cube inside the annulus the policy trained on?
    # The policy only ever saw cubes in TaskConfig.spawn_radius/spawn_angle; a cube
    # outside it is out-of-distribution and the arm overshoots then jams into the
    # collision guard (deploy-20260824-142512: cube at 13.7cm/-98.5deg vs trained
    # 19.5-25.5cm/-90+-7.5deg -> 147/160 steps trimmed, no grasp). Confirmed in
    # sim: BE grasps 0.33 in-annulus, 0.00 at 13.5cm. Catch it BEFORE the arm moves.
    from lift_env import TaskConfig
    _tc = TaskConfig()
    r = float(np.hypot(cube[0], cube[1]))
    ang = float(np.arctan2(cube[1], cube[0]))
    r_lo, r_hi = tuple(a.spawn_radius) if a.spawn_radius is not None else _tc.spawn_radius
    a_lo, a_hi = _tc.spawn_angle
    r_ok = r_lo <= r <= r_hi
    a_ok = a_lo <= ang <= a_hi
    if not (r_ok and a_ok):
        why = []
        if not r_ok:
            why.append(f"radius {r*100:.1f}cm outside {r_lo*100:.1f}-{r_hi*100:.1f}cm")
        if not a_ok:
            why.append(f"angle {np.degrees(ang):.1f} deg outside "
                       f"{np.degrees(a_lo):.1f}..{np.degrees(a_hi):.1f} deg")
        msg = ("CUBE OUT OF TRAINED ANNULUS -- " + "; ".join(why) +
               f". Place the cube ~{(r_lo+r_hi)*50:.0f}cm dead ahead "
               f"({np.degrees((a_lo+a_hi)/2):.0f} deg) and re-run. The policy is "
               "OOD here and WILL overshoot/jam.")
        log.warning("preflight annulus FAIL: r=%.4f ang_deg=%.1f -> %s", r,
                    np.degrees(ang), "; ".join(why))
        if not a.allow_ood_cube:
            print("\n*** " + msg + "\n*** (override with --allow-ood-cube if the "
                  "annulus is wrong, not the cube.) nothing moved.")
            bus.disconnect(); cap.release(); cv2.destroyAllWindows()
            return
        print("\n*** WARNING: " + msg + "\n*** --allow-ood-cube set; proceeding anyway.")

    show = not a.no_show
    if show:
        # Latch-confirm gate: show what the policy will chase BEFORE anything
        # moves; require a keypress so a bad detection can be aborted.
        view = frame.copy()
        draw_cube_faces(view, detector, K, dist, a.marker_size)
        _banner(view, f"LATCHED xyz [{cube[0]:+.3f} {cube[1]:+.3f} {cube[2]:+.3f}] "
                      f"yaw {np.degrees(cube_yaw):+.0f}  {est.n_markers} face(s)  "
                      f"-- ENTER/SPACE run, q abort")
        cv2.imshow("deploy: latch confirm (ENTER=run, q=abort)", view)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("q"), 27):
                print("aborted at latch confirm; nothing moved.")
                bus.disconnect(); cap.release(); cv2.destroyAllWindows()
                return
            if k in (13, 32):     # Enter / Space
                break
        cv2.destroyAllWindows()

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
            # no closed-loop re-detection (it lost the cube on descent and dragged the
            # target worse -- CC8).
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
                    kind, ga, gb, gdist = _LAST_COLLISION or ("?", "?", "?", 0.0)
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
                _banner(frame, f"LIVE step {t}/{steps}  latched cube -- "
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


def _fk_model():
    """Lazily load (and cache) the MJCF as the shared kinematic model for FK,
    collision-checking and jaw-alignment -- one model so hardware and sim can
    never disagree about link geometry."""
    import mujoco
    from lift_env import _SCENE
    global _FK
    try:
        m, d, qadr, cam = _FK
    except NameError:
        m = mujoco.MjModel.from_xml_path(_SCENE)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        _FK = (m, d, qadr, cam)
    return _FK


def fk_camera_pose(q: np.ndarray, T_cam_in_jaw: np.ndarray) -> np.ndarray:
    """Camera pose in the base frame, from joint angles + the hand-eye transform.

    Uses the MJCF as the kinematic model so sim and hardware cannot disagree
    about link geometry -- there is no second, hand-written FK to drift.
    """
    import mujoco
    m, d, qadr, cam = _fk_model()
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    # MUST go through mujoco_camera_to_cv: MuJoCo cameras look down -z with +y
    # up, OpenCV down +z with +y down, and estimate_cube_pose works in the
    # OpenCV convention. Handing it the raw cam_xmat flips two axes and puts the
    # cube behind the camera. hand_eye.py solves its correction in this same
    # OpenCV frame, so the two compose directly.
    T_nominal = AP.mujoco_camera_to_cv(d.cam_xpos[cam], d.cam_xmat[cam])
    # T_cam_in_jaw corrects the MJCF's nominal mount to the measured one.
    return T_nominal @ T_cam_in_jaw


_COL = None
# Set by would_collide on the contact that blocked: (kind, geomA, geomB, dist).
# kind is "self" (arm link vs link -- the OOD jam), "plunge" (link driven >FLOOR_PEN
# into the table) or "table". Surfaced in the guard-trim log so a hardware jam
# reveals WHICH geoms trip and by how much, distinguishing a real contact from a
# sim/real-kinematics false positive. See deploy-20260824 jam analysis.
_LAST_COLLISION = None


def would_collide(q, margin: float = 0.003, include_table: bool = True,
                  floor_pen: float | None = None) -> bool:
    """True if joint pose `q` self-collides (arm link vs arm link) or, when
    include_table, drives a link into the table.

    Uses the MJCF's own collision geoms via mj_forward, so it catches the exact
    failure deploy-20260821 hit: the gripper (Moving_Jaw) folding into the
    Upper_Arm -- a COUPLED pose no per-joint limit can express. The base resting
    on the table and the cube on the table are ignored. ~0.01 ms/call, so it is
    free to run every control tick.

    include_table=False is the LIVE-GUARD predicate (see guarded_step): the
    grasp policy was trained to reach a cube sitting ON the table, so its
    Fixed_Jaw legitimately grazes the table on nearly every step -- keeping the
    table branch trims 95% of commanded steps and the arm never reaches the
    cube (verified in sim; matches the hardware 153/160 trim). The real OOD
    hazard is the SELF-collision jam, which include_table=False still catches.
    This mirrors lift_env._in_collision(include_table=False) so sim and hardware
    agree on what a jam is. See [[cc5-collision-penalty-table-trap]].
    include_table=True (default) is kept for check_deploy_limits.py diagnostics.
    """
    import mujoco
    from lift_env import _SCENE
    global _COL
    if _COL is None:
        m = mujoco.MjModel.from_xml_path(_SCENE)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        gbody = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                             m.geom_bodyid[g]) or "").lower()
        gname = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        floor = {g for g in range(m.ngeom) if "table" in gname(g)}
        # Lower the table plane by the base riser so the guard evaluates plunge
        # against the REAL table (~15mm below the base origin), not the flush z=0
        # the scene models. With this the jaw may descend to the real cube; before
        # it, the guard froze the descent ~15mm high (deploy-20260825). See
        # BASE_RISER_M / build_obs.
        for g in floor:
            m.geom_pos[g, 2] -= BASE_RISER_M
        # CRITICAL: the table is a plane welded to the world body, so MuJoCo bakes
        # its collision position (geom_xpos) at COMPILE time -- mj_forward never
        # recomputes it from the geom_pos edit above. Without mj_setConst the guard
        # table stayed at flush z=0, NOT the real -BASE_RISER_M, so the plunge check
        # ran against the wrong plane (same latent bug as lift_env base_riser). See
        # lift_env base_riser + mj_setConst.
        mujoco.mj_setConst(m, d)
        cube = {g for g in range(m.ngeom) if "cube" in gbody(g)}
        base = {g for g in range(m.ngeom) if gbody(g) in ("base", "rotation_pitch", "world")}
        # Collision geoms in the MJCF are unnamed; label by BODY (Upper_Arm,
        # Moving_Jaw, ...) which is what identifies the jam.
        glabel = lambda g: gbody(g) or gname(g) or f"geom{g}"
        _COL = (m, d, qadr, floor, cube, base, glabel)
    m, d, qadr, floor, cube, base, gname = _COL
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    global _LAST_COLLISION
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= margin:
            continue
        g1, g2 = c.geom1, c.geom2
        if g1 in cube or g2 in cube:
            continue
        if g1 in floor or g2 in floor:
            other = g2 if g1 in floor else g1
            if other in base:            # base legitimately rests on the table
                continue
            if include_table:
                _LAST_COLLISION = ("table", gname(g1), gname(g2), float(c.dist))
                return True              # diagnostics: any table contact
            # Live guard: a graze is how the gripper grasps a cube ON the table,
            # so allow contact; block only a PLUNGE -- a commanded pose driving a
            # link more than `floor_pen` into the table (c.dist < -floor_pen).
            # This stops the deploy-20260821-171713 dive (bad z-estimate -> gripper
            # 2cm below the surface -> servo torque overload) without re-trimming
            # every legitimate grasp.
            if floor_pen is not None and c.dist < -floor_pen:
                _LAST_COLLISION = ("plunge", gname(g1), gname(g2), float(c.dist))
                return True
            continue
        if m.geom_bodyid[g1] != m.geom_bodyid[g2]:
            _LAST_COLLISION = ("self", gname(g1), gname(g2), float(c.dist))
            return True                  # arm self-collision
    return False


# How deep (metres) a commanded pose may drive a link into the table before the
# live guard trims it. Grazing (~0) is how the gripper grasps a cube ON the
# table and is allowed; beyond this is a plunge (bad z-estimate) that stalls the
# servos, so it is blocked. See would_collide / guarded_step.
#
# Raised 0.006 -> 0.010 on 2026-08-24. deploy-20260824-151438 jammed 149/160: the
# fixed_jaw legitimately reaches 6.2-7.7mm below the table surface to grasp a cube
# sitting ON the table (the guard excludes the cube from its FK, so it cannot see
# the cube that physically stops the jaw), just over the old 6mm cutoff -- so every
# grasp descent was frozen (plunge: world<->fixed_jaw dist=-0.0077). The real
# arm_wrist -6.2deg home residual tips it further over. 10mm clears the grasp with
# margin while still blocking a real dive: the deploy-20260821-171713 bad-z plunge
# was ~20mm. NOTE: this is looser than lift_env.TaskConfig.floor_pen_m (0.006) the
# policy trained under -- safe (a more permissive guard never blocks what training
# allowed); bump floor_pen_m to match only on the next retrain.
#
# Briefly raised to 0.014 (deploy-20260824-185507) -- REVERTED. The plunge just grew
# to fill it (flat 15.9mm), proving the jaw is driven CONTINUOUSLY downward, not
# stopping at a grasp depth: the gripper descends ~2.4cm BESIDE the cube (lateral
# mis-alignment), never contacts it, so nothing arrests the descent and it drives
# into the table. Here the guard freezing is PROTECTING the arm; raising the line
# just lets it plunge deeper. The real fix is the alignment (localization/kinematics
# audit), not a looser guard.
# Measured base-plate height: the real arm base sits ~15mm above the table, while
# scene_lift.xml models it flush at z=0 ("Table top is the z=0 plane, coincident
# with the arm base mounting face"). fk_audit.py confirmed it: forward reach matches
# the model within +-1cm across a 0.20-0.30m sweep, but the grasp point reads a
# consistent ~15mm too HIGH -- a pure vertical translation, i.e. the table is 15mm
# BELOW the base origin, not a joint or link error. This one number caused the whole
# deploy-20260825 failure: the cube-z snap placed the cube 15mm high, the policy
# hovered above it, and the guard froze the descent on a phantom plunge. build_obs
# shifts the policy's ee up by this; would_collide lowers the guard table by this.
BASE_RISER_M = 0.015

# Now that the 15mm riser is modeled geometrically (guard table lowered, policy ee
# raised), FLOOR_PEN returns toward the value the policy trained under
# (TaskConfig.floor_pen_m = 0.006). The earlier 0.006->0.010 bump (and the reverted
# 0.014) were ad-hoc compensation for this un-modeled riser; with the table at its
# true height a small graze margin is all that is needed. 0.008 keeps ~2mm of slack
# for hardware FK noise / the wrist home residual over the bare training value.
FLOOR_PEN = 0.008


def guarded_step(target, delta, limits):
    """Advance `target` by `delta` (already clipped to +-max_delta), but never
    INTO a self-collision or a table PLUNGE: if the full step would, back it off
    to the last clear fraction. Returns (new_target, blocked_fraction); a
    blocked_fraction < 1.0 means the guard trimmed the motion (0.0 = fully held).

    The guard allows the gripper to graze the table (that is how it grasps a cube
    sitting ON the table -- guarding all table contact trims ~95% of steps and the
    arm never grasps) but blocks two hazards: the gripper->Upper_Arm SELF-jam
    (deploy-20260821) and a table PLUNGE deeper than FLOOR_PEN (a bad cube
    z-estimate driving the gripper through the surface into a servo overload,
    deploy-20260821-171713). See would_collide.
    """
    guard = lambda q: would_collide(q, include_table=False, floor_pen=FLOOR_PEN)
    cand = np.clip(target + delta, limits[:, 0], limits[:, 1])
    if not guard(cand):
        return cand, 1.0
    # Back off the ARM joints (0..4) only; the GRIPPER joint (5) always advances
    # in full -- jaw closure cannot drive a link into the table, and freezing it
    # whenever the arm is held at the surface is what stops the grasp.
    arm = delta.copy()
    for f in (0.66, 0.33):
        arm[:5] = delta[:5] * f
        trial = np.clip(target + arm, limits[:, 0], limits[:, 1])
        if not guard(trial):
            return trial, f
    arm[:5] = 0.0
    return np.clip(target + arm, limits[:, 0], limits[:, 1]), 0.0


_LOAD_MAP = None


def load_gripper_map(path="load_characterisation.json"):
    """Endpoints from measure_load.py phase 1, or None if it was never run."""
    global _LOAD_MAP
    if _LOAD_MAP is None:
        try:
            with open(path) as f:
                _LOAD_MAP = json.load(f)["gripper"].get("deploy_map", False)
        except (FileNotFoundError, KeyError):
            _LOAD_MAP = False
    return _LOAD_MAP or None


# Which load channels the hardware can actually supply, per hwcheck_full.py:
# arm_shoulder, arm_bicep, arm_wrist, arm_gripper. MUST equal
# lift_env.TaskConfig.load_channels -- checked at startup by
# check_load_channel_parity(), because the failure is silent: the policy would
# be trained on a signal that reads a constant zero here, which is the exact
# ablation that took grasping from 9/60 to 0/60.
LOAD_CHANNELS = (0, 1, 1, 0, 1, 1)


def check_load_channel_parity():
    """Abort if deploy and lift_env disagree about which load channels are live."""
    from lift_env import TaskConfig
    sim = tuple(int(round(v)) for v in TaskConfig().load_channels)
    if sim != tuple(int(v) for v in LOAD_CHANNELS):
        sys.exit(
            "load-channel mismatch -- refusing to deploy.\n"
            f"  lift_env.TaskConfig.load_channels = {sim}\n"
            f"  deploy.LOAD_CHANNELS              = {tuple(LOAD_CHANNELS)}\n"
            "The policy was trained with the sim mask. Any channel live in sim "
            "but off here is fed a constant 0 on hardware; any channel off in "
            "sim but on here feeds the policy an input it never saw. Make them "
            "equal before running.")


def map_gripper_load(raw_gripper_load, mp) -> float:
    """Present_Load -> the sim's actuator_force/forcerange convention.

    These two are NOT the same quantity and the mismatch is large enough to
    invert the signal. Measured:

      sim   closed on air -0.007  ->  holding the cube -1.000
      hw    closed on air +0.047  ->  holding the cube +0.141

    The sim gripper drives far past its 3.5 N.m forcerange, so its load channel
    saturates and is effectively a BINARY grasp flag (sd 0.0000 across every
    grasping sample). The real servo reaches only 11-14% of full scale and does
    not even carry a sign here. Feeding the raw register would put every hardware
    state near 0.0, which the policy reads as "not grasping" always -- the same
    input as the ablation that took grasping from 9/60 to 0/60.

    The map ramps to saturation at a KNEE rather than fitting the span, because
    the span is not repeatable: over two runs air came back at 0.0469 to the
    count, but cube at 0.1408 then 0.1564, purely from cube seating. Contact is
    reliable; its magnitude is not. The knee is the air->cube midpoint.
    """
    knee = mp.get("knee", mp["air"] + 0.5 * (mp["cube"] - mp["air"]))
    rise = knee - mp["air"]
    t = np.clip((raw_gripper_load - mp["air"]) / rise, 0.0, 1.0) if rise else 0.0
    return float(mp["sim_air"] + t * (mp["sim_cube"] - mp["sim_air"]))


# Present_Load -> the sim's actuator_force/forcerange, for the ARM joints.
#
# Calibrated from hwcheck_full.json: for every joint, regress |Present_Load|
# against the sim's own normalised force at the SAME position error,
# clip(kp*err/forcerange, 0, 1). The gains came out
#
#   base 0.268   shoulder 0.372   bicep 0.342   elbow 0.296   wrist 0.316
#   gripper 0.360
#
# clustered in 0.27-0.37 across six joints with different kp, gear ratios and
# loads. That tight a cluster is one physical constant, not six coincidences,
# so a single scalar is used rather than six weakly-determined per-joint fits
# (only shoulder r2=0.995, gripper 0.798 and bicep 0.639 were well determined;
# fitting the noisy ones individually would bake their noise into deploy).
#
# WHY THE TWO SIDES ARE COMPARABLE AT ALL: the sim channel is
# actuator_force/forcerange, and for a position actuator that force IS
# kp*err - kv*qd clipped to forcerange. Present_Load is PWM duty as a fraction
# of maximum. Both are "fraction of maximum effort", which is why one gain
# relates them. They are NOT both torque -- neither side is.
LOAD_TO_SIM_GAIN = 0.35
# Reading with the joint unloaded, subtracted before scaling. Averaged over the
# per-joint intercepts (-0.052..+0.020); it is the register's rest offset.
LOAD_ZERO_OFFSET = 0.043


def map_arm_load(raw_load: np.ndarray, channels) -> np.ndarray:
    """Map the enabled ARM channels onto the sim's convention.

    Sign is preserved: lerobot decodes Present_Load's sign bit before we see
    it, and the sim's force is signed by the direction of the position error,
    so the two agree in sign as well as scale. An earlier hardware script threw
    away every negative reading by range-checking (0, 2047) and lost one whole
    direction of the signal -- do not reintroduce that.
    """
    out = np.zeros(6)
    if raw_load is None:
        return out
    for j, on in enumerate(channels):
        if not on or j == 5 or not np.isfinite(raw_load[j]):
            continue                      # gripper keeps its own knee map
        mag = max(abs(float(raw_load[j])) - LOAD_ZERO_OFFSET, 0.0)
        out[j] = np.sign(raw_load[j]) * np.clip(mag / LOAD_TO_SIM_GAIN, 0.0, 1.0)
    return out


def build_obs(q, target, cube, cube_yaw, limits, raw_load=None, qd=None) -> np.ndarray:
    """Assemble lift_env's 30-dim observation from hardware readings.

    Layout must match lift_env._obs exactly:
      q(6) 0.1*qd(6) load(6) ee(3) cube(3) cube-ee(3) grasp_frac sin/cos(yaw)
    """
    import mujoco
    from lift_env import _SCENE
    global _OBS
    try:
        m, d, qadr, fixed, moving = _OBS
    except NameError:
        m = mujoco.MjModel.from_xml_path(_SCENE)
        d = mujoco.MjData(m)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in C.MJCF]
        qadr = np.array([m.jnt_qposadr[j] for j in jid])
        g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        fixed, moving = g("fixed_jaw_pad_3"), g("moving_jaw_pad_3")
        _OBS = (m, d, qadr, fixed, moving)
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    # NOTE: an earlier deploy-side ee shift of +BASE_RISER_M here (to force the
    # policy 15mm lower onto the real cube) was REVERTED -- it destabilised the
    # z-sensitive policy and worsened lateral alignment (deploy-20260825-125916:
    # x -1.7mm->+20mm, y +23mm->+36mm). The 15mm base riser is instead corrected at
    # the SOURCE by retraining with the table plane lowered (TaskConfig.base_riser_m),
    # so the policy is in-distribution for this rig and no obs hack is needed.
    ee = 0.5 * (d.geom_xpos[fixed] + d.geom_xpos[moving])
    lo, hi = limits[5]
    grasp_frac = float((q[5] - lo) / (hi - lo))
    # FOUR channels survive transfer, not one. measure_load.py phase 2 concluded
    # "gripper only" by regressing against STATIC holds, where a geared servo
    # parked on target draws ~6 mA regardless of load -- so it was measuring the
    # gearbox, not the sensor. hwcheck_full.py re-measured while MOVING and found
    # gravity-loaded joints drawing 15-54x more current climbing than descending:
    # arm_shoulder, arm_bicep, arm_wrist and arm_gripper all carry real signal.
    # arm_elbow (r2=0.475) is a judgement call and is currently left out.
    load = map_arm_load(raw_load, LOAD_CHANNELS)
    mp = load_gripper_map()
    if mp is not None and raw_load is not None:
        load[5] = map_gripper_load(raw_load[5], mp)

    return np.concatenate([q, qd * 0.1, load, ee, cube, cube - ee,
                           [grasp_frac, np.sin(cube_yaw), np.cos(cube_yaw)]]
                          ).astype(np.float32)


if __name__ == "__main__":
    main()
