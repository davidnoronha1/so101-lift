"""Wrist camera geometry and display overlays."""
from __future__ import annotations

from functools import cache

import cv2
import numpy as np

from so101_lift import aruco_pose as AP
from so101_lift import so101_calib as C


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
    obj = AP.marker_object_points(s)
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


def draw_banner(frame, text, colour=(0, 220, 0)):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (30, 30, 30), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)


@cache
def wrist_kinematics():
    """Cache the MuJoCo model and joint addresses for wrist pose queries."""
    import mujoco

    from so101_lift.sim.model import SCENE_PATH

    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    joints = [model.joint(name).qposadr[0] for name in C.MJCF]
    camera = model.camera("wrist").id
    return model, mujoco.MjData(model), np.array(joints), camera


def fk_camera_pose(q: np.ndarray, T_cam_in_jaw: np.ndarray) -> np.ndarray:
    """Camera pose in the base frame, from joint angles + the hand-eye transform.

    Uses the MJCF as the kinematic model so sim and hardware cannot disagree
    about link geometry -- there is no second, hand-written FK to drift.
    """
    return fk_nominal_cam(q) @ T_cam_in_jaw


def fk_nominal_cam(q):
    """Nominal wrist-camera pose in base coordinates, using OpenCV axes."""
    import mujoco
    m, d, qadr, cam = wrist_kinematics()
    d.qpos[qadr] = q
    mujoco.mj_forward(m, d)
    # MUST go through mujoco_camera_to_cv: MuJoCo cameras look down -z with +y
    # up, OpenCV down +z with +y down, and estimate_cube_pose works in the
    # OpenCV convention. Handing it the raw cam_xmat flips two axes and puts the
    # cube behind the camera. hand_eye.py solves its correction in this same
    # OpenCV frame, so the two compose directly.
    return AP.mujoco_camera_to_cv(d.cam_xpos[cam], d.cam_xmat[cam])



def detect_cube_base(frame, q, T_cam_in_jaw, K, dist, detector, marker_size):
    """Re-estimate the cube pose in the BASE frame from a live wrist-camera frame
    at the CURRENT joint angles. Returns the aruco estimate (est.position is base
    frame, est.yaw, est.n_markers, ...) or None if no marker is detected.

    Same pipeline as the one-shot latch (fk_camera_pose -> estimate_cube_pose),
    factored out so the closed-loop control step can call it every tick. The
    eye-in-hand camera moves with the arm, so T_cam_in_base MUST be recomputed
    from the current q each call -- a stale one would place the cube wrong.
    """
    T_cam_in_base = fk_camera_pose(q, T_cam_in_jaw)
    return AP.estimate_cube_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                 K, dist, T_cam_in_base, detector=detector,
                                 marker_size=marker_size)
