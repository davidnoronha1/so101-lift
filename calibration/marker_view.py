#!/usr/bin/env python3
"""Live marker-visibility check for hand-eye calibration.

Opens the wrist camera and overlays what `hand_eye.py` will actually see: the
detector, the calibration, the marker ids (6, 7) and the black-square edge are
all imported from hand_eye so this cannot drift from the real run. Point the arm
at the stand in its resting/default pose and confirm BOTH markers are detected
before you start the sweep -- most failed calibrations are just a stand that sat
outside the camera's narrow (~15 deg) cone.

    python marker_view.py --camera 0                 # live window, q to quit
    python marker_view.py --camera 0 --frames 60     # headless, prints a summary
                                                      # (use over SSH / no display)

On-screen per marker: id, centre distance (m), and reprojection error (px). Green
box = one of the calibration markers (6/7); grey = some other id in view.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aruco_pose as AP
from hand_eye import MARKER_IDS, MARKER_M   # same ids + size as the real run

GREEN = (0, 220, 0)
GREY = (140, 140, 140)
RED = (0, 0, 235)


def marker_object_points(size: float) -> np.ndarray:
    """Same corner order hand_eye.detect_marker uses for solvePnP."""
    return np.array([[-size / 2, size / 2, 0], [size / 2, size / 2, 0],
                     [size / 2, -size / 2, 0], [-size / 2, -size / 2, 0]],
                    np.float32)


def _edge_px(pts):
    """Mean of the four detected side lengths, in pixels."""
    return float(np.mean([np.linalg.norm(pts[(k + 1) % 4] - pts[k]) for k in range(4)]))


def annotate(frame, corners, ids, K, dist, size, at_distance=None):
    """Draw every detected marker; return {id: (distance_m, reproj_px)} for 6/7.

    If `at_distance` (metres) is given, also prints the IMPLIED physical
    black-square edge = edge_px * at_distance / fx. Hold the marker flat at a
    tape-measured distance and this reads the size the DETECTOR actually sees --
    if that is ~70mm while your caliper says 80mm, the gap (or a wrong fx) is
    exactly the scale error feeding hand_eye's 50mm Z."""
    seen = {}
    if ids is None:
        return seen
    obj = marker_object_points(size)
    fx = float(K[0, 0]) if K is not None else None
    for c, i in zip(corners, ids.flatten()):
        i = int(i)
        pts = c.reshape(4, 2)
        is_cal = i in MARKER_IDS
        colour = GREEN if is_cal else GREY
        cv2.polylines(frame, [pts.astype(int)], True, colour, 2)
        cx, cy = pts.mean(0).astype(int)
        edge = _edge_px(pts)
        label = f"id{i}  {edge:.0f}px"
        if is_cal and K is not None:
            ok, rvec, tvec = cv2.solvePnP(obj, pts, K, dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
                reproj = float(np.linalg.norm(proj.reshape(4, 2) - pts, axis=1).mean())
                dist_m = float(np.linalg.norm(tvec))
                seen[i] = (dist_m, reproj)
                label = f"id{i}  {dist_m:.2f}m  {edge:.0f}px  {reproj:.1f}px"
                if at_distance:
                    implied_mm = edge * at_distance / fx * 1000
                    label += f"  impl {implied_mm:.1f}mm"
                cv2.drawFrameAxes(frame, K, dist, rvec, tvec, size * 0.5, 2)
        cv2.putText(frame, label, (cx - 40, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    return seen


def status_bar(frame, seen):
    """Big top banner: are BOTH calibration markers present?"""
    have = [i for i in MARKER_IDS if i in seen]
    ok = len(have) == len(MARKER_IDS)
    txt = (f"BOTH MARKERS OK  {MARKER_IDS}" if ok else
           f"MISSING: {[i for i in MARKER_IDS if i not in seen]}   have {have or 'NONE'}")
    colour = GREEN if ok else RED
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(frame, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--calib", default="hardware_setup/calibration.npz")
    p.add_argument("--marker-size", type=float, default=MARKER_M,
                   help="black square edge in metres (measure the black, not the border)")
    p.add_argument("--frames", type=int, default=0,
                   help="headless: process N frames, print a summary, no window")
    p.add_argument("--at-distance", type=float, default=None, metavar="M",
                   help="tape-measured marker distance (m); prints the IMPLIED "
                        "black-square size so you can compare it to your caliper")
    a = p.parse_args()

    try:
        calib = np.load(a.calib)
        K, dist = calib["mtx"], calib["dist"]
    except FileNotFoundError:
        print(f"WARNING: {a.calib} not found -- detecting only, no distance/pose.")
        K = dist = None

    detector = AP.make_detector()   # identical to hand_eye's detector
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit(f"could not open camera {a.camera}")

    print(f"markers {MARKER_IDS}, size {a.marker_size*1000:.0f}mm. "
          + ("headless\n" if a.frames else "press q to quit\n"))

    headless = a.frames > 0
    n = both = 0
    per_marker_hits = {i: 0 for i in MARKER_IDS}
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("frame read failed"); break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            seen = annotate(frame, corners, ids, K, dist, a.marker_size, a.at_distance)
            all_ok = status_bar(frame, seen)
            n += 1
            both += int(all_ok)
            for i in seen:
                per_marker_hits[i] += 1

            if headless:
                s = "  ".join(f"id{i}:{seen[i][0]:.2f}m/{seen[i][1]:.1f}px"
                              for i in sorted(seen)) or "none"
                print(f"frame {n:3d}: {'BOTH' if all_ok else 'miss'}  {s}")
                if n >= a.frames:
                    break
            else:
                cv2.imshow("marker view (q=quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if n:
        print(f"\nsummary over {n} frames:")
        for i in MARKER_IDS:
            print(f"  id{i} seen in {per_marker_hits[i]}/{n} frames "
                  f"({per_marker_hits[i]/n:.0%})")
        print(f"  BOTH markers in {both}/{n} frames ({both/n:.0%})")
        if both / n < 0.9:
            print("  -> stand is marginal. Move it into the camera's centre / a bit "
                  "farther back so it stays in the narrow cone during the sweep.")


if __name__ == "__main__":
    main()
