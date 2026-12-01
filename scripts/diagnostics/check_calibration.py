#!/usr/bin/env python3
"""Camera-frame check for calibration_2.npz: where does the cube land relative
to the camera itself, with no FK / hand-eye in the loop at all?

check_localization.py answers "is the cube right in the BASE frame" (FK +
hand-eye + intrinsics all composed). This script isolates just the intrinsics
+ ArUco geometry: it reports the cube's X Y Z (metres, camera frame: x right,
y down, z forward -- OpenCV convention) and Roll Pitch Yaw (degrees, the cube
frame's orientation in the camera frame) directly from solvePnP, with
T_cam_in_base fixed at IDENTITY. If this looks wrong, the bug is in
calibration_2.npz or aruco_pose's marker geometry -- not in FK or hand_eye.py,
which this script never touches.

Reuses aruco_pose.estimate_cube_pose, the SAME cube-face averaging deploy.py
and check_localization.py use, so this is checking the same code path, not a
parallel one that could quietly drift.

    python scripts/diagnostics/check_calibration.py --camera 0
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from so101_lift import aruco_pose as AP


def rpy_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Tait-Bryan roll/pitch/yaw (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)), degrees.

    Matches the OpenCV camera convention (x right, y down, z forward) that
    aruco_pose.estimate_cube_pose returns rotations in.
    """
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return tuple(np.degrees([roll, pitch, yaw]).tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="../camera/calibration_2.npz")
    p.add_argument("--no-show", action="store_true",
                   help="console only, no imshow window (headless / SSH)")
    a = p.parse_args()

    calib = np.load(a.calib)
    K, dist = calib["mtx"], calib["dist"]
    identity = np.eye(4)
    detector = AP.make_detector(refine=True)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")

    print(f"calib: {a.calib}")
    print("Place the cube in view. Reading every ~0.3s; Ctrl-C to stop.\n")

    # Same per-face square used by check_localization.py, for drawing axes.
    face_obj = np.array([[-AP.MARKER_SIZE / 2, AP.MARKER_SIZE / 2, 0],
                         [AP.MARKER_SIZE / 2, AP.MARKER_SIZE / 2, 0],
                         [AP.MARKER_SIZE / 2, -AP.MARKER_SIZE / 2, 0],
                         [-AP.MARKER_SIZE / 2, -AP.MARKER_SIZE / 2, 0]], np.float32)

    def draw_faces(frame, gray):
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return 0
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        n = 0
        for c, i in zip(corners, ids.flatten()):
            if not 0 <= int(i) <= 5:          # cube faces are ids 0..5
                continue
            n += 1
            ok, rvec, tvec = cv2.solvePnP(face_obj, c.reshape(4, 2), K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, AP.MARKER_SIZE * 0.6, 2)
        return n

    show = not a.no_show
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("frame read failed"); time.sleep(0.3); continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            est = AP.estimate_cube_pose(gray, K, dist, identity, detector=detector)
            nfaces = draw_faces(frame, gray) if show else (
                est.n_markers if est else 0)

            if est is None:
                print("no ArUco detection -- reposition the cube", flush=True)
                if show:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (30, 30, 30), -1)
                    cv2.putText(frame, "NO CUBE DETECTED", (10, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 235), 2)
                    cv2.imshow("cube in camera frame (q=quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    time.sleep(0.5)
                continue

            xyz_mm = est.position * 1000
            roll, pitch, yaw = rpy_deg(est.rotation)
            line = (f"XYZ [{xyz_mm[0]:+7.1f} {xyz_mm[1]:+7.1f} {xyz_mm[2]:+7.1f}] mm  "
                    f"RPY [{roll:+6.1f} {pitch:+6.1f} {yaw:+6.1f}] deg  "
                    f"({nfaces} faces, {est.n_markers} used, spread {est.spread*1000:.1f}mm)")
            print(line, flush=True)

            if show:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 52), (30, 30, 30), -1)
                cv2.putText(frame, f"XYZ mm {np.round(xyz_mm, 1).tolist()}",
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)
                cv2.putText(frame, f"RPY deg [{roll:+.1f} {pitch:+.1f} {yaw:+.1f}]"
                            f"  faces {nfaces}", (10, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.imshow("cube in camera frame (q=quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
