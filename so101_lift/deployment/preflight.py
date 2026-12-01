"""Shared camera calibration, cube latch and workspace checks."""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from so101_lift import aruco_pose as AP
from so101_lift import so101_calib as C
from so101_lift.sim.config import TaskConfig

from .camera import draw_banner, draw_cube_faces, fk_camera_pose
from .collision import BASE_RISER_M


def add_connection_options(p):
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vecnormalize", default="auto",
                   help="PPO obs-normalization stats: 'auto' finds "
                        "vecnormalize.pkl next to --ckpt, 'none' skips it, or a "
                        "path. Ignored for SAC. A PPO policy fed RAW obs produces "
                        "silent garbage, so this must match training.")
    p.add_argument("--port", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="calibration/calibration.npz")
    p.add_argument("--hand-eye", default="calibration/hand_eye.npy",
                   help="4x4 camera pose in the Fixed_Jaw frame")
    p.add_argument("--control-hz", type=float, default=20.0,
                   help="MUST match TaskConfig.control_hz the policy trained at")


def add_workspace_options(p):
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


def camera_calibration(a, log):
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
    return K, dist, T_cam_in_jaw


def deployment_limits(log):
    limits = C.deploy_joint_limits()
    log.info("deploy_joint_limits(deg) %s",
             json.dumps([[round(float(np.degrees(lo)), 1), round(float(np.degrees(hi)), 1)]
                         for lo, hi in limits]))
    print("deploy joint limits (deg):")
    for n, (lo, hi) in zip(C.NAMES, limits):
        print(f"  {n:14} [{np.degrees(lo):+7.1f}, {np.degrees(hi):+7.1f}]")
    return limits


def latch_cube(a, log, cap, q, detector, K, dist, T_cam_in_jaw, shim_m=0.0):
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
    # The real table sits below the base. Hybrid runs may raise the cube on a shim.
    task = TaskConfig()
    z_table = task.cube_half + 1e-4 - BASE_RISER_M + shim_m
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
    r = float(np.hypot(cube[0], cube[1]))
    ang = float(np.arctan2(cube[1], cube[0]))
    r_lo, r_hi = tuple(a.spawn_radius) if a.spawn_radius is not None else task.spawn_radius
    a_lo, a_hi = task.spawn_angle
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
            return
        print("\n*** WARNING: " + msg + "\n*** --allow-ood-cube set; proceeding anyway.")

    show = not a.no_show
    if show:
        # Latch-confirm gate: show what the policy will chase BEFORE anything
        # moves; require a keypress so a bad detection can be aborted.
        view = frame.copy()
        draw_cube_faces(view, detector, K, dist, a.marker_size)
        draw_banner(view, f"LATCHED xyz [{cube[0]:+.3f} {cube[1]:+.3f} {cube[2]:+.3f}] "
                      f"yaw {np.degrees(cube_yaw):+.0f}  {est.n_markers} face(s)  "
                      f"-- ENTER/SPACE run, q abort")
        cv2.imshow("deploy: latch confirm (ENTER=run, q=abort)", view)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("q"), 27):
                print("aborted at latch confirm; nothing moved.")
                return
            if k in (13, 32):     # Enter / Space
                break
        cv2.destroyAllWindows()
    return cube, cube_yaw
