"""Cube pose from ArUco markers. The sim2real seam.

This module imports neither mujoco nor any hardware SDK. `lift_env.py` feeds it
frames rendered from the wrist camera; `deploy.py` feeds it frames from the real
wrist camera. Identical code on both sides is the entire transfer strategy -- if
the policy can tell which one it is in, something has leaked.

Geometry, all measured against the MJCF rather than assumed:

  * The cube carries six markers, DICT_4X4_50 ids 0..5, one per face, centred
    15.1 mm from the cube centre (`cube_marker*` in scene_lift.xml).
  * The textured quad is 29.8 mm, but `detectMarkers` returns the corners of the
    BLACK marker, which is 80% of the quad -- the PNGs carry a 20% white quiet
    zone (the black square spans 256 of 320 px). Passing the quad size to
    solvePnP instead scales every depth estimate by 1.25.
  * `_FACE_ROT` was derived numerically, not by hand: 150 random cube poses were
    rendered against a camera with an exact known pose, and each face's
    marker->cube rotation recovered by comparing solvePnP output to MuJoCo
    ground truth. All six converged to exact integer matrices. Deriving these
    analytically means reasoning about the MJCF texcoord winding (which is
    mirrored, see scene_lift.xml) and OpenCV's corner ordering at the same time,
    which is a good way to ship a sign error that only shows up on hardware.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ARUCO_DICT = cv2.aruco.DICT_4X4_50

CUBE_HALF = 0.015
MARKER_CENTRE_OFFSET = 0.0151      # cube_marker* pos in scene_lift.xml
QUAD_SIZE = 0.0298                 # marker_quad mesh extent
BLACK_FRACTION = 256.0 / 320.0     # black marker / quad, measured from the PNGs
MARKER_SIZE = QUAD_SIZE * BLACK_FRACTION   # 23.84 mm -- what solvePnP must be given

# Marker centre in the cube frame, per id.
_FACE_OFFSET = {
    0: np.array([+MARKER_CENTRE_OFFSET, 0.0, 0.0]),
    1: np.array([-MARKER_CENTRE_OFFSET, 0.0, 0.0]),
    2: np.array([0.0, +MARKER_CENTRE_OFFSET, 0.0]),
    3: np.array([0.0, -MARKER_CENTRE_OFFSET, 0.0]),
    4: np.array([0.0, 0.0, +MARKER_CENTRE_OFFSET]),
    5: np.array([0.0, 0.0, -MARKER_CENTRE_OFFSET]),
}

# R_cube_from_marker: maps a point in the OpenCV marker frame to the cube frame.
_FACE_ROT = {
    0: np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], float),
    1: np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]], float),
    2: np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float),
    3: np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float),
    4: np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], float),
    5: np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], float),
}

def marker_object_points(size: float) -> np.ndarray:
    """Return the four square corners in OpenCV's IPPE order."""
    half = size / 2
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], np.float32)


_OBJ_POINTS = marker_object_points(MARKER_SIZE)


@dataclass
class CubePose:
    position: np.ndarray      # cube centre in the frame T_cam_in_base maps into
    yaw: float                # rotation about that frame's Z axis, radians
    rotation: np.ndarray      # 3x3, cube frame in that same frame
    n_markers: int            # how many faces contributed
    ids: tuple[int, ...]
    spread: float             # max pairwise distance between per-face estimates


def make_detector(refine: bool = True) -> cv2.aruco.ArucoDetector:
    """Detector with subpixel corner refinement.

    Refinement is on by default: without it the corner estimate sits on the
    rendered/imaged pixel grid and the depth from solvePnP carries a visible
    bias, which turns directly into a cube position error along the view ray.
    """
    params = cv2.aruco.DetectorParameters()
    if refine:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)


def _reprojection_error(corners, rvec, tvec, K, dist, obj_points=_OBJ_POINTS) -> float:
    proj, _ = cv2.projectPoints(obj_points, rvec, tvec, K, dist)
    return float(np.linalg.norm(proj.reshape(-1, 2) - corners.reshape(-1, 2), axis=1).mean())


def estimate_cube_pose(
    gray: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_cam_in_base: np.ndarray,
    *,
    detector: cv2.aruco.ArucoDetector | None = None,
    max_reproj_px: float = 3.0,
    min_marker_px: float = 12.0,
    marker_size: float | None = None,
) -> CubePose | None:
    """Estimate the cube's pose from one greyscale frame.

    Parameters
    ----------
    gray : (H, W) uint8
        Greyscale image.
    K, dist : camera intrinsics
        As produced by `cv2.calibrateCamera`. NOTE: `camera/calibration.npz` is
        currently unusable for this (cy=108 on a 480-tall image, 2.99 px
        reprojection error) and must be redone before any hardware use.
    T_cam_in_base : (4, 4)
        Camera pose in the target frame, OpenCV camera convention (x right,
        y down, z forward). For the eye-in-hand wrist camera this is
        FK-dependent and must be recomputed every frame.
    max_reproj_px : float
        Per-marker reprojection error above which a detection is discarded.
    min_marker_px : float
        Minimum mean side length in pixels. Small markers still "detect" but
        their pose is dominated by corner quantisation.
    marker_size : float or None
        Physical edge of the BLACK square in metres, the length solvePnP scales
        distance by. Defaults to the module `MARKER_SIZE` (23.84 mm), which is
        the SIM mesh value -- correct for rendered frames. On real hardware the
        printed marker differs (e.g. 20 mm), and passing the wrong size biases
        every cube distance by exactly the ratio, so deploy/localization scripts
        MUST pass the calipered real size here.

    Returns
    -------
    CubePose or None if nothing usable was seen.
    """
    det = detector if detector is not None else make_detector()
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    obj_points = _OBJ_POINTS if marker_size is None else marker_object_points(marker_size)

    K = np.asarray(K, float)
    dist = np.asarray(dist, float).reshape(-1)

    centres, rots, weights, used = [], [], [], []
    for c, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        if marker_id not in _FACE_ROT:
            continue
        pts = c[0].astype(np.float32)
        side = float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).mean())
        if side < min_marker_px:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj_points, pts, K, dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        if _reprojection_error(pts, rvec, tvec, K, dist, obj_points) > max_reproj_px:
            continue

        R_cam_marker, _ = cv2.Rodrigues(rvec)
        R_cm = _FACE_ROT[marker_id]
        # Cube origin expressed in the marker frame, then pushed into the camera.
        origin_in_marker = -R_cm.T @ _FACE_OFFSET[marker_id]
        centres.append(R_cam_marker @ origin_in_marker + tvec.reshape(3))
        rots.append(R_cam_marker @ R_cm.T)
        # Larger markers carry more angular information; weight by image area.
        weights.append(side * side)
        used.append(marker_id)

    if not centres:
        return None

    centres = np.asarray(centres)
    weights = np.asarray(weights, float)
    weights /= weights.sum()
    pos_cam = (centres * weights[:, None]).sum(axis=0)

    # Average rotations by SVD-projecting the weighted mean back onto SO(3).
    R_mean = sum(w * R for w, R in zip(weights, rots))
    U, _, Vt = np.linalg.svd(R_mean)
    R_cam_cube = U @ Vt
    if np.linalg.det(R_cam_cube) < 0:
        U[:, -1] *= -1
        R_cam_cube = U @ Vt

    T = np.asarray(T_cam_in_base, float)
    pos = T[:3, :3] @ pos_cam + T[:3, 3]
    R_base_cube = T[:3, :3] @ R_cam_cube

    # The cube is a cube: yaw is only defined modulo 90 degrees. Wrap into
    # [-pi/4, pi/4) so a policy sees a continuous signal instead of a jump every
    # time a different face happens to win the vote.
    yaw = float(np.arctan2(R_base_cube[1, 0], R_base_cube[0, 0]))
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4

    spread = 0.0
    if len(centres) > 1:
        diffs = centres[:, None, :] - centres[None, :, :]
        spread = float(np.linalg.norm(diffs, axis=-1).max())

    return CubePose(position=pos, yaw=yaw, rotation=R_base_cube,
                    n_markers=len(centres), ids=tuple(used), spread=spread)


def mujoco_camera_to_cv(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """T_cam_in_base for a MuJoCo camera.

    MuJoCo cameras look down -z with +y up; OpenCV looks down +z with +y down.
    """
    R_mj = np.asarray(cam_xmat, float).reshape(3, 3)
    R = R_mj @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(cam_xpos, float)
    return T


def intrinsics_from_fovy(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole K for a MuJoCo camera's vertical field of view."""
    f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])
