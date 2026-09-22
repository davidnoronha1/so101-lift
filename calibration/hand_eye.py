#!/usr/bin/env python3
"""Eye-in-hand camera calibration against a fixed ArUco stand.

Produces `hand_eye.npy`, which deploy.py needs before it will run at all. The
wrist camera moves with the arm, so its base-frame pose is FK-dependent and
cannot be assumed from the MJCF -- the mount has real mm-level and degree-level
error, and an ArUco cube pose is only as good as the frame it is expressed in.

WHAT IS SOLVED, EXACTLY
    hand_eye.npy is a CORRECTION to the MJCF's nominal wrist camera, in the
    OpenCV convention:

        T_cam_in_base = mujoco_camera_to_cv(cam_xpos, cam_xmat) @ hand_eye

    which is what deploy.fk_camera_pose composes. The identity matrix means "the
    MJCF mount is exactly right", so the deviation from identity IS the mount
    error and is directly readable -- a translation of 40mm or a rotation of 15
    degrees means something is wrong, not that the calibration is precise.

    cv2.calibrateHandEye solves AX = XB and does NOT need the stand's position.
    Put it anywhere the arm can see it and leave it there for the whole run.

WHY TWO MARKERS
    ids 6 and 7 are solved INDEPENDENTLY and compared. Two rigidly-mounted
    markers must yield the same camera correction; if they disagree by more than
    a few mm the calibration is not trustworthy, and no residual computed from a
    single marker would have told you that. This is the check worth having.

THE THING THAT ACTUALLY BREAKS THIS
    calibrateHandEye is degenerate under pure translation. The poses must rotate
    the camera about several non-parallel axes, which is why the pose list below
    deliberately spends most of its budget on wrist roll, wrist pitch and base
    yaw rather than on moving the arm around. Poses that only translate add
    nothing and are excluded on purpose.

    python hand_eye.py --port /dev/ttyACM0 --camera 0
    python hand_eye.py --port /dev/ttyACM0 --dry-run    # preview poses in sim

SAFETY: the arm moves through large poses. Keep the workspace clear. The stand
must be clear of the arm's swept volume -- it only needs to be SEEN, not reached.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aruco_pose as AP
import so101_calib as C

MARKER_IDS = (8, 9)
MARKER_M = 0.080          # black square edge, NOT including the white quiet zone
SETTLE_S = 1.6
FRAMES_PER_POSE = 40      # burst per pose; flicker-tolerant, median-filtered
MIN_HITS = 12             # a marker must solve in >= this many frames to be used
MIN_POSES = 8             # below this the AX=XB system is too weak to trust


# --------------------------------------------------------------------- poses
STAND_TARGET = np.array([0.0, -0.55, 0.16])   # where the markers should sit


def _aim(q: np.ndarray, target: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """Point the camera's optical axis at `target` using base yaw and elbow.

    Every pose must keep the stand in frame or it contributes nothing, and the
    wrist camera's reliable detection cone is only ~15 degrees wide -- narrow
    enough that hand-picked joint offsets miss constantly. Re-aiming per pose is
    what makes the sweep usable at all: a first version that just perturbed
    joints around a nominal put the stand in frame for 9 of 21 poses.

    Base yaw and elbow are used for aiming BECAUSE they are the two that barely
    affect the camera's rotation about its own optical axis, so re-aiming does
    not undo the rotation diversity the sweep is built to create.
    """
    q = q.copy()
    for span, steps in ((0.6, 13), (0.15, 13), (0.04, 9)):
        for idx in (0, 3):
            best, best_err = q[idx], np.inf
            for v in np.linspace(q[idx] - span, q[idx] + span, steps):
                trial = q.copy()
                trial[idx] = np.clip(v, lim[idx, 0], lim[idx, 1])
                T = fk_nominal_cam(trial)
                d = target - T[:3, 3]
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                err = 1.0 - float(T[:3, 2] @ (d / n))   # 0 when dead centre
                if err < best_err:
                    best, best_err = trial[idx], err
            q[idx] = best
    return q


def pose_list(target: np.ndarray = STAND_TARGET) -> list[np.ndarray]:
    """Joint poses (radians, MJCF convention) that all look at the stand.

    Budget is spent on ROTATION DIVERSITY, not workspace coverage:
    calibrateHandEye is singular under pure translation, so the poses must rotate
    the camera about several non-parallel axes. Two sources here --

      * wrist roll, which rotates about the optical axis directly; and
      * moving the camera to different viewpoints while still aiming at one
        fixed point, which tilts the axis differently at each viewpoint.

    Together those span all three axes (verified: singular values 3.3/2.2/2.0,
    full rank). Each viewpoint is re-aimed by `_aim` so the stand stays in frame.
    """
    lim = C.safe_joint_limits()
    poses = []
    # Viewpoints: (shoulder, bicep, wrist_pitch) -- these move the camera in
    # space. Base yaw and elbow are then solved per viewpoint to re-aim.
    viewpoints = [(-1.57, 1.48, 0.0), (-1.35, 1.30, 0.0), (-1.75, 1.62, 0.0),
                  (-1.57, 1.30, 0.0), (-1.57, 1.66, 0.0), (-1.45, 1.55, -0.25),
                  (-1.70, 1.40, 0.25)]
    rolls = (0.0, -0.9, 0.9, -0.45, 0.45)
    # Aim points deliberately OFFSET from the stand centre. Aiming dead centre
    # every time leaves the optical axis spread at only ~19 deg and the rotation
    # axes conditioned 6:1 -- technically rank 3, but nearly degenerate, which is
    # the failure mode calibrateHandEye is notorious for. Offsetting the aim tilts
    # the axis without moving the marker out of frame (the stand sits ~25cm away,
    # so 7cm of offset is ~16 deg of extra tilt).
    aims = [np.array([0., 0., 0.]), np.array([0.07, 0., 0.]),
            np.array([-0.07, 0., 0.]), np.array([0., 0.05, 0.05]),
            np.array([0., -0.05, -0.05])]
    for vi, (sh, bi, wp) in enumerate(viewpoints):
        for ri, roll in enumerate(rolls if vi < 3 else rolls[:3]):
            q = np.array([0.0, sh, bi, wp, roll, 1.0])
            aim = target + aims[(vi + ri) % len(aims)]
            poses.append(np.clip(_aim(q, aim, lim), lim[:, 0], lim[:, 1]))
    return poses


def pose_list_around(q0: np.ndarray, lim: np.ndarray) -> list[np.ndarray]:
    """Sweep built AROUND a pose q0 where the markers are already visible.

    For a narrow-FOV / badly-aimed camera the blind sweep at STAND_TARGET misses,
    because it aims the NOMINAL camera and the real one points elsewhere. Instead:
    the user parks the arm (via marker_view) so the stand is centred NOW, and this
    rotates mostly in WRIST ROLL (joint 4) -- which spins about the optical axis,
    so the marker stays centred across the whole range -- plus SMALL offsets on
    base/shoulder/bicep/wrist-pitch to get the non-parallel rotation axes that
    make translation observable. Small so the marker does not leave the frame.
    """
    rolls = q0[4] + np.linspace(-1.1, 1.1, 9)  # optical-axis spin; keeps it centred
    # (base, shoulder, bicep, wrist-pitch) nudges -- a few degrees, stay in frame.
    offsets = [(0, 0, 0, 0),
               (0.09, 0, 0, 0), (-0.09, 0, 0, 0),
               (0, 0.07, 0, 0), (0, -0.07, 0, 0),
               (0, 0, 0, 0.10), (0, 0, 0, -0.10)]
    poses = []
    for k, (db, dsh, dbi, dwp) in enumerate(offsets):
        # full roll range on the centred offset; a subset on the tilted ones so
        # the marker does not exit frame at a tilt AND a large roll together.
        rr = rolls if k == 0 else rolls[1:-1:2]
        for roll in rr:
            q = q0.copy()
            q[0] += db; q[1] += dsh; q[2] += dbi; q[3] += dwp; q[4] = roll
            poses.append(np.clip(q, lim[:, 0], lim[:, 1]))
    return poses


# ------------------------------------------------------------------- helpers
def fk_nominal_cam(q: np.ndarray):
    """MJCF nominal wrist-camera pose in the base frame, OpenCV convention."""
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
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    return AP.mujoco_camera_to_cv(d.cam_xpos[cam], d.cam_xmat[cam])


def detect_marker(gray, K, dist, detector, size=MARKER_M):
    """{id: T_target_in_cam} for the calibration markers present in the frame."""
    corners, ids, _ = detector.detectMarkers(gray)
    out = {}
    if ids is None:
        return out
    obj = np.array([[-size / 2, size / 2, 0], [size / 2, size / 2, 0],
                    [size / 2, -size / 2, 0], [-size / 2, -size / 2, 0]],
                   np.float32)
    for c, i in zip(corners, ids.flatten()):
        if int(i) not in MARKER_IDS:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2), K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rvec)[0]
        T[:3, 3] = tvec.flatten()
        out[int(i)] = T
    return out


_GREEN, _GREY, _RED = (0, 220, 0), (140, 140, 140), (0, 0, 235)


def collect_pose(cap, detector, K, dist, size, n_frames, show, label):
    """Sample many frames at one pose and return {id: [T_target_in_cam, ...]}.

    Flicker is single-frame dropout: a marker present to the eye vanishes for a
    frame or two. Sampling a burst and keeping only the frames where each marker
    actually solved -- then median-filtering with a min-hits gate at the call
    site -- outvotes those dropouts instead of being derailed by them. With
    `show`, draws the live detections so you can watch the hit counts climb.
    """
    obj = np.array([[-size / 2, size / 2, 0], [size / 2, size / 2, 0],
                    [size / 2, -size / 2, 0], [-size / 2, -size / 2, 0]], np.float32)
    hits = {i: [] for i in MARKER_IDS}
    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                i = int(i)
                pts = c.reshape(4, 2)
                cal = i in MARKER_IDS
                if show:
                    cv2.polylines(frame, [pts.astype(int)], True,
                                  _GREEN if cal else _GREY, 2)
                if not cal:
                    continue
                okp, rvec, tvec = cv2.solvePnP(obj, pts, K, dist,
                                               flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not okp:
                    continue
                T = np.eye(4)
                T[:3, :3] = cv2.Rodrigues(rvec)[0]
                T[:3, 3] = tvec.flatten()
                hits[i].append(T)
                if show:
                    cv2.drawFrameAxes(frame, K, dist, rvec, tvec, size * 0.5, 2)
        if show:
            counts = "  ".join(f"id{i}:{len(hits[i])}" for i in MARKER_IDS)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
            cv2.putText(frame, f"{label}   {counts}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, _GREEN, 2)
            cv2.imshow("hand_eye (calibrating)", frame)
            cv2.waitKey(1)
        time.sleep(0.02)
    return hits


def split(Ts):
    return ([T[:3, :3] for T in Ts], [T[:3, 3] for T in Ts])


def rot_angle(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# --------------------------------------------------------------------- solve
def solve(cam_in_base, target_in_cam, label):
    """calibrateHandEye for one marker. Returns the 4x4 correction, or None."""
    if len(cam_in_base) < MIN_POSES:
        print(f"  {label}: only {len(cam_in_base)} poses -- need {MIN_POSES}, skipping")
        return None
    # AX = XB with A = nominal-camera motion, B = target-in-camera motion. Since
    # A is the NOMINAL camera frame (not the gripper body), X comes out as the
    # nominal->true camera correction, which is what deploy.py composes.
    R_a, t_a = split(cam_in_base)
    R_b, t_b = split(target_in_cam)
    R_x, t_x = cv2.calibrateHandEye(R_a, t_a, R_b, t_b,
                                    method=cv2.CALIB_HAND_EYE_PARK)
    X = np.eye(4)
    X[:3, :3] = R_x
    X[:3, 3] = t_x.flatten()

    # Residual: with a correct X, target-in-base must be the SAME for every pose,
    # because the stand did not move. Its spread is the honest error metric.
    pts = [(cam_in_base[k] @ X @ target_in_cam[k])[:3, 3]
           for k in range(len(cam_in_base))]
    pts = np.array(pts)
    spread = float(np.linalg.norm(pts.std(axis=0)))
    print(f"  {label}: {len(cam_in_base)} poses   "
          f"translation {np.round(X[:3, 3] * 1000, 1)} mm   "
          f"rotation {rot_angle(X[:3, :3]):.1f} deg from nominal")
    print(f"      stand position scatter across poses: {spread*1000:.1f} mm "
          f"({'good' if spread < 0.008 else 'HIGH -- see notes below'})")
    return X, spread


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="hardware_setup/calibration.npz")
    p.add_argument("--out", default="calibration/hand_eye.npy")
    p.add_argument("--marker-size", type=float, default=MARKER_M,
                   help="black square edge in metres, NOT the white border")
    p.add_argument("--frames-per-pose", type=int, default=FRAMES_PER_POSE,
                   help="frames sampled per pose; raise if markers flicker")
    p.add_argument("--min-hits", type=int, default=MIN_HITS,
                   help="a marker must solve in >= this many frames to be kept")
    p.add_argument("--no-show", action="store_true",
                   help="do not open the live detection window (headless / SSH)")
    p.add_argument("--around-current", action="store_true",
                   help="anchor the sweep at the arm's CURRENT pose (park it with "
                        "marker_view so both markers are centred first) and rotate "
                        "mostly in wrist roll. Use when the blind sweep can't keep "
                        "a narrow-FOV / mis-aimed camera on the stand.")
    p.add_argument("--dry-run", action="store_true",
                   help="preview the poses in sim, no hardware")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()

    size = a.marker_size
    poses = pose_list()

    if a.dry_run:
        import itertools
        Ts = [fk_nominal_cam(q) for q in poses]
        print(f"{len(poses)} poses (MJCF radians), nominal camera position in base:")
        for k, q in enumerate(poses):
            print(f"  {k:2d}  q={np.round(q, 2)}  cam xyz={np.round(Ts[k][:3, 3], 3)}")

        # The two properties that decide whether this run can work at all.
        try:
            K = np.load(a.calib)["mtx"]
        except FileNotFoundError:
            return
        n = 0
        for T in Ts:
            p = np.linalg.inv(T) @ np.append(STAND_TARGET, 1.0)
            if p[2] <= 0.05:
                continue
            u, v = (K @ p[:3] / p[2])[:2]
            n += 50 < u < 590 and 50 < v < 430
        axes = []
        for i, j in itertools.combinations(range(len(Ts)), 2):
            R = Ts[i][:3, :3].T @ Ts[j][:3, :3]
            if np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) > 0.1:
                w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
                axes.append(w / np.linalg.norm(w))
        s = np.linalg.svd(np.array(axes), compute_uv=False)
        print(f"\n  stand at {STAND_TARGET} visible in {n}/{len(Ts)} poses")
        print(f"  rotation-axis conditioning {np.round(s / s[0], 3)}  "
              f"(all three well above 0 = non-degenerate; this is the property"
              f"\n     calibrateHandEye silently fails on)")
        return

    calib = np.load(a.calib)
    K, dist = calib["mtx"], calib["dist"]
    detector = AP.make_detector()

    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100)
              for n, i in zip(C.NAMES, C.MOTOR_IDS)}
    bus = FeetechMotorsBus(port=a.port, motors=motors)
    bus.connect()

    lim = C.safe_joint_limits()
    if a.around_current:
        raw = bus.sync_read("Present_Position", normalize=False)
        q0 = C.ticks_to_rad(np.array([raw[n] for n in C.NAMES], float))
        poses = pose_list_around(q0, lim)
        print(f"[around-current] anchored at current pose "
              f"{np.round(q0, 2).tolist()}; {len(poses)} roll-centric poses.")

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")

    print(f"\nMarker black-square edge assumed {size*1000:.0f} mm "
          f"(--marker-size to change).")
    print(f"Place the stand with markers {MARKER_IDS[0]} and {MARKER_IDS[1]} in front")
    print("of the arm, roughly 25-40 cm away, facing it. It must stay COMPLETELY")
    print("STILL for the whole run -- if it shifts, the calibration is void.")
    print("It only needs to be SEEN, so keep it outside the arm's swept volume.")
    if not a.yes:
        input("Workspace clear? Press Enter...")

    lim = C.safe_joint_limits()
    obs = {i: {"cam": [], "tgt": []} for i in MARKER_IDS}
    seen = 0
    for k, q in enumerate(poses):
        bus.sync_write("Goal_Position",
                       {n: int(round(t)) for n, t in
                        zip(C.NAMES, C.rad_to_ticks(np.clip(q, lim[:, 0], lim[:, 1])))},
                       normalize=False)
        time.sleep(SETTLE_S)

        # Use the pose the arm ACTUALLY reached, not the commanded one -- droop
        # and stiction mean they differ, and FK on the commanded pose would bake
        # that error straight into the extrinsics.
        raw = bus.sync_read("Present_Position", normalize=False)
        q_real = C.ticks_to_rad(np.array([raw[n] for n in C.NAMES], float))
        T_cam = fk_nominal_cam(q_real)

        # Burst-sample this pose; flicker is outvoted by requiring --min-hits
        # solved frames per marker before it counts.
        hits = collect_pose(cap, detector, K, dist, size, a.frames_per_pose,
                            not a.no_show, f"pose {k}/{len(poses)-1}")
        got = []
        for i, Ts in hits.items():
            if len(Ts) < a.min_hits:   # too few solid detections -- reject
                continue
            T = np.median(np.stack(Ts), axis=0)
            obs[i]["cam"].append(T_cam)
            obs[i]["tgt"].append(T)
            got.append(i)
        seen += bool(got)
        counts = " ".join(f"id{i}={len(hits[i])}" for i in MARKER_IDS)
        print(f"  pose {k:2d}/{len(poses)-1}: kept {sorted(got) or 'NONE'}  "
              f"(hits {counts}, need {a.min_hits})")

    bus.disconnect()
    cap.release()
    if not a.no_show:
        cv2.destroyAllWindows()

    print(f"\n{seen}/{len(poses)} poses saw at least one marker.")
    results = {}
    for i in MARKER_IDS:
        r = solve(obs[i]["cam"], obs[i]["tgt"], f"id{i}")
        if r:
            results[i] = r

    if not results:
        sys.exit("\nNo marker got enough poses. Move the stand so it stays in view\n"
                 "across more of the sweep, or re-run -- the wrist camera's\n"
                 "reliable detection cone is narrow (~15 deg), which is the usual\n"
                 "cause. A larger standoff keeps more poses in frame.")

    # The cross-check that a single-marker residual cannot give you.
    if len(results) == 2:
        Xa, Xb = results[MARKER_IDS[0]][0], results[MARKER_IDS[1]][0]
        dt = np.linalg.norm(Xa[:3, 3] - Xb[:3, 3]) * 1000
        dr = rot_angle(Xa[:3, :3].T @ Xb[:3, :3])
        print(f"\n  id{MARKER_IDS[0]} vs id{MARKER_IDS[1]}: {dt:.1f} mm, {dr:.1f} deg apart")
        if dt > 10 or dr > 3:
            print("  DISAGREEMENT. Two rigid markers must give the same camera")
            print("  correction. Suspect, in order: a wrong --marker-size (measure")
            print("  the BLACK square, not the white border); the stand moving")
            print("  mid-run; or too few rotation axes. Do not deploy on this.")
        else:
            print("  Consistent -- two independent targets agree.")

    best = min(results.values(), key=lambda r: r[1])[0]
    np.save(a.out, best)
    print(f"\nwrote {a.out}")
    print(f"  translation from MJCF nominal: {np.round(best[:3, 3]*1000, 1)} mm")
    print(f"  rotation from MJCF nominal:    {rot_angle(best[:3, :3]):.1f} deg")
    if np.linalg.norm(best[:3, 3]) > 0.05 or rot_angle(best[:3, :3]) > 20:
        print("  WARNING: that is a large correction for a mount error. More likely")
        print("  a frame convention problem than a real 5cm offset. Check the sim")
        print("  cross-validation in eval_policy before trusting it on hardware.")


if __name__ == "__main__":
    main()
