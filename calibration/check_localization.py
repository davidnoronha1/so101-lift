#!/usr/bin/env python3
"""Ground-truth check for hand_eye.npy: does the detected cube land where it is?

The hand-eye WARNING (a 50mm correction) is only a problem if it makes the cube
localization WRONG. This is the definitive test the sim cross-validation cannot
give you: put the physical cube at a spot you can measure, and compare the
reported base-frame position to a tape measure. It also prints the position with
IDENTITY hand-eye (no correction) side by side, so you can see exactly how much
the 50mm moves the cube -- if identity is already correct, the correction is
wrong; if the correction lands it and identity is 5cm off, the correction is real.

Reuses deploy.fk_camera_pose + aruco_pose.estimate_cube_pose, so it is the SAME
math deploy.py runs. Reads the arm pose but NEVER writes to the servos.

    python check_localization.py --port /dev/ttyACM0 --camera 0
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
from deploy import build_bus, read_rad, fk_camera_pose


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="hardware_setup/calibration.npz")
    p.add_argument("--hand-eye", default="calibration/hand_eye.npy")
    p.add_argument("--marker-size", type=float, default=None, metavar="M",
                   help="physical black-square edge in metres (e.g. 0.020). The "
                        "module default (23.84mm) is the SIM mesh size; the real "
                        "printed marker differs and MUST be passed here or every "
                        "cube distance is biased by the size ratio.")
    p.add_argument("--truth", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="measured cube position in the base frame (m); prints error")
    p.add_argument("--table-z", type=float, default=0.0,
                   help="table surface height in the base frame (m). scene_lift.xml "
                        "assumes the arm base mounting face sits flush on the table "
                        "(z=0); if this rig's base is on a riser/stand, the table is "
                        "actually BELOW the base frame origin by the riser height -- "
                        "measure that offset once and pass it here (negative) so the "
                        "on-screen 'expected Z' is right for this rig instead of "
                        "assuming flush mounting.")
    p.add_argument("--no-show", action="store_true",
                   help="console only, no imshow window (headless / SSH)")
    a = p.parse_args()

    calib = np.load(a.calib)
    K, dist = calib["mtx"], calib["dist"]
    try:
        hand_eye = np.load(a.hand_eye)
    except FileNotFoundError:
        sys.exit(f"missing {a.hand_eye}")
    identity = np.eye(4)
    detector = AP.make_detector(refine=True)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")
    bus = build_bus(a.port)

    print("Place the cube in the wrist camera's view and hold the arm still.")
    print("Reading every ~0.7s; Ctrl-C to stop.")
    if a.truth:
        print(f"ground truth: {np.round(a.truth, 4).tolist()} m\n")

    def locate(frame_gray, q, correction):
        T = fk_camera_pose(q, correction)
        est = AP.estimate_cube_pose(frame_gray, K, dist, T, detector=detector,
                                    marker_size=a.marker_size)
        return est, T

    # A single cube-face square, for drawing per-face axes (same size solvePnP
    # gets inside estimate_cube_pose: the BLACK square, 0.8 of the printed quad).
    face_obj = np.array([[-AP.MARKER_SIZE / 2, AP.MARKER_SIZE / 2, 0],
                         [AP.MARKER_SIZE / 2, AP.MARKER_SIZE / 2, 0],
                         [AP.MARKER_SIZE / 2, -AP.MARKER_SIZE / 2, 0],
                         [-AP.MARKER_SIZE / 2, -AP.MARKER_SIZE / 2, 0]], np.float32)

    def draw_faces(frame, gray):
        """Outline + id + axes for each detected cube face; return the count."""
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
            q = read_rad(bus)
            ok, frame = cap.read()
            if not ok:
                print("frame read failed"); time.sleep(0.3); continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            est_he, T_he = locate(gray, q, hand_eye)
            est_id, T_id = locate(gray, q, identity)
            nfaces = draw_faces(frame, gray) if show else (
                est_he.n_markers if est_he else 0)

            if est_he is None:
                print("no ArUco detection -- reposition the cube", flush=True)
                if show:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (30, 30, 30), -1)
                    cv2.putText(frame, "NO CUBE DETECTED", (10, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 235), 2)
                    cv2.imshow("cube localization (q=quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    time.sleep(0.5)
                continue

            he = np.round(est_he.position, 4).tolist()
            idp = np.round(est_id.position, 4).tolist() if est_id else None
            # Diagnostic for "Z looks like camera-object distance, not table
            # height": if cam_dist ~= Z on every pose while the cube sits still,
            # the rotation in T_cam_in_base isn't correcting for viewing
            # direction (bad hand_eye.npy or bad FK joint angles), not a bug in
            # the position math itself, which already composes R @ pos_cam + t.
            cam_pos_he = T_he[:3, 3]
            cam_dist_he = float(np.linalg.norm(est_he.position - cam_pos_he))
            line = (f"hand_eye {he}  yaw {np.degrees(est_he.yaw):+5.1f}  "
                    f"({nfaces} faces)  cam@{np.round(cam_pos_he, 3).tolist()} "
                    f"cam_dist {cam_dist_he*1000:5.0f}mm   |  identity {idp}")
            e_he = e_id = None
            if a.truth:
                e_he = np.linalg.norm(est_he.position - np.array(a.truth)) * 1000
                e_id = (np.linalg.norm(est_id.position - np.array(a.truth)) * 1000
                        if est_id else float('nan'))
                line += f"   |  err: hand_eye {e_he:5.1f}mm  identity {e_id:5.1f}mm"
            print(line, flush=True)

            if show:
                z_he = est_he.position[2] * 1000
                expected_z = (a.table_z + AP.CUBE_HALF) * 1000
                banner = (f"faces {nfaces}   hand_eye xyz "
                          f"[{he[0]:+.3f} {he[1]:+.3f} {he[2]:+.3f}]  "
                          f"Z {z_he:+.0f}mm (expect ~{expected_z:+.0f} "
                          f"for --table-z {a.table_z*1000:+.0f}mm)")
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 52), (30, 30, 30), -1)
                cv2.putText(frame, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 220, 0), 1)
                sub = (f"identity {idp}" if not a.truth else
                       f"err hand_eye {e_he:.0f}mm  vs  identity {e_id:.0f}mm")
                cv2.putText(frame, sub, (10, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (200, 200, 200), 1)
                cv2.imshow("cube localization (q=quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.7)
    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
