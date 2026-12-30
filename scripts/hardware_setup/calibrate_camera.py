#!/usr/bin/env python3
"""Camera calibration using a 7x9 checkerboard (21.04mm squares).

Everything written to disk goes into timestamped paths so runs never
overwrite each other: raw live frames land in captured_frames_<ts>/,
annotated detections are saved by default to calib_detected_<ts>/ and the
final .npz defaults to calibration_<ts>.npz. In live mode 'q' quits the
capture loop and calibrates immediately.

Usage:
    python scripts/hardware_setup/calibrate_camera.py --images /path/to/images
    python scripts/hardware_setup/calibrate_camera.py --camera 0 --frames 15
    python scripts/hardware_setup/calibrate_camera.py --camera 0 --out my.npz          # explicit output name
    python scripts/hardware_setup/calibrate_camera.py --images captured_frames_20260820_143025  # re-calibrate later
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np

PATTERN_SIZE = (7, 9)         # interior corners: 7 x 9
CHECKER_DIM = (8, 10)         # squares per column x per row = (7+1, 9+1)
SQUARE_MM = 21.04             # side length of each square in mm

# Diagonal FOV from the camera spec sheet, degrees. Printed alongside the
# calibrated FOV as a sanity check -- if they disagree by more than a few
# degrees the calibration is wrong regardless of what the reprojection error
# says, because focal length and principal point trade off against each other.
SPEC_DFOV_DEG = 55.0


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def fov_degrees(mtx, width, height):
    """(horizontal, vertical, diagonal) field of view in degrees."""
    fx, fy = mtx[0, 0], mtx[1, 1]
    return (2 * np.degrees(np.arctan(width / 2 / fx)),
            2 * np.degrees(np.arctan(height / 2 / fy)),
            2 * np.degrees(np.arctan(np.hypot(width, height) / 2 / ((fx + fy) / 2))))


def per_image_errors(objpoints, imgpoints, mtx, dist, rvecs, tvecs):
    """Mean reprojection error per image, in pixels."""
    errs = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        errs.append(float(np.linalg.norm(
            proj.reshape(-1, 2) - imgpoints[i].reshape(-1, 2), axis=1).mean()))
    return np.array(errs)


def calibrate_with_rejection(objpoints, imgpoints, size, flags,
                             reject_sigma=1.5, min_frames=25, rounds=1, verbose=True):
    """Calibrate, dropping frames whose reprojection error is an outlier.

    Overall RMS is dominated by a handful of bad frames -- motion blur, a grazing
    board angle, a partially occluded corner. Those do not average out; they bias
    the fit. One rejection round on the 141-frame set took RMS 2.267 -> 1.608 px
    and pulled cy from 236.7 to 242.0 (true centre 240).

    `rounds` defaults to 1 on purpose. Iterating to convergence looks far better
    and is worse: RMS keeps falling all the way to 0.49 px at 45 frames, but the
    intrinsics drift monotonically while it happens -- fx creeps 811.6 -> 842.2
    (+3.8%), the diagonal FOV walks steadily further from the spec sheet
    (-2.5 -> -4.3 deg), and cy wanders 236 -> 251 -> 234 -> 258. That is the
    fit chasing a shrinking subset, not converging on the lens. RMS is a lying
    metric here; the spec-sheet FOV is the only external check available, so
    trust that over the residual.

    Set reject_sigma=0 to disable and fit on everything.
    """
    idx = list(range(len(objpoints)))
    result = None
    done = 0
    while True:
        rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            [objpoints[i] for i in idx], [imgpoints[i] for i in idx],
            size, None, None, flags=flags)
        errs = per_image_errors([objpoints[i] for i in idx],
                                [imgpoints[i] for i in idx],
                                mtx, dist, rvecs, tvecs)
        result = (rms, mtx, dist, rvecs, tvecs, list(idx), errs)
        if verbose:
            print(f"  [fit] {len(idx):4d} frames  RMS {rms:6.3f} px  "
                  f"mean/img {errs.mean():5.3f}  worst {errs.max():5.3f}")
        if reject_sigma <= 0 or done >= rounds:
            break
        thr = errs.mean() + reject_sigma * errs.std()
        keep = [i for i, e in zip(idx, errs) if e <= thr]
        if len(keep) == len(idx) or len(keep) < min_frames:
            break
        idx = keep
        done += 1
    return result


def detect_chessboard(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, None)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return ret, corners


def capture_from_camera(device, objp, min_frames, frame_dir="captured_frames"):
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera device {device}.")

    if frame_dir:
        os.makedirs(frame_dir, exist_ok=True)
    objpoints, imgpoints, detected = [], [], []
    last_capture = 0.0
    capture_interval = 1.0
    print(f"Live calibration from camera {device}.")
    print(f"Auto-capturing detected frames -> saving raw frames to {frame_dir}/") if frame_dir else \
        print("Auto-capturing detected frames (not saving to disk).")
    print("Controls: 's' save annotated frame, 'q' quit & calibrate")
    while True:
        ret, img = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        ok, corners = detect_chessboard(img)
        disp = img.copy()
        status = "no 7x9 grid"
        color = (0, 0, 255)
        now = time.monotonic()
        if ok:
            cv2.drawChessboardCorners(disp, PATTERN_SIZE, corners, True)
            status = f"grid found ({len(objpoints)}/{min_frames} captured)"
            color = (0, 255, 0)
            if now - last_capture >= capture_interval:
                objpoints.append(objp)
                imgpoints.append(corners)
                detected.append(("camera frame", img, corners))
                last_capture = now
                if frame_dir:
                    frame_path = os.path.join(frame_dir, f"frame_{len(objpoints):04d}.png")
                    cv2.imwrite(frame_path, img)
                    print(f"[ok]   captured frame {len(objpoints)} -> {frame_path}")
                else:
                    print(f"[ok]   captured frame {len(objpoints)}")
                if len(objpoints) >= min_frames:
                    print(f"Reached {min_frames} frames. Press 'q' to calibrate.")
        cv2.putText(disp, f"Captured: {len(objpoints)}/{min_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imshow("live calibration", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s") and ok:
            save_dir = frame_dir or "."
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"manual_{stamp()}.png")
            cv2.imwrite(path, disp)
            print(f"Saved annotated frame to {path}")

    cap.release()
    cv2.destroyAllWindows()
    return objpoints, imgpoints, detected


def main():
    parser = argparse.ArgumentParser(description="Calibrate camera with a 7x9 checkerboard.")
    parser.add_argument("--images", help="Directory containing checkerboard images (jpg/png/bmp).")
    parser.add_argument("--camera", type=int, default=-1, metavar="ID",
                        help="Capture live feed from camera device ID (default uses --images mode).")
    parser.add_argument("--frames", type=int, default=15,
                        help="Minimum frames to capture in live mode before allowing calibration.")
    parser.add_argument("--no-save-frames", action="store_true",
                        help="Do not save raw captured frames in live mode.")
    parser.add_argument("--out", default=None,
                        help="Output path for calibration data (.npz). Defaults to a "
                             "timestamped calibration_<ts>.npz so runs never overwrite.")
    parser.add_argument("--no-save-detected", action="store_true",
                        help="Do not save annotated detection images (saved by default to "
                             "./calib_detected_<ts>/).")
    parser.add_argument("--display", action="store_true", help="Show each annotated detection in a window.")
    parser.add_argument("--free-k3", action="store_true",
                        help="Let k3 float. Default fixes it at 0: on this lens the "
                             "full model fits no better (RMS 2.267 either way) but "
                             "produces a non-monotonic radial curve from k2/k3 "
                             "fighting each other, which is unphysical.")
    parser.add_argument("--zero-tangent", action="store_true",
                        help="Force p1=p2=0 (no sensor/lens misalignment).")
    parser.add_argument("--reject-sigma", type=float, default=1.5,
                        help="Drop frames with reprojection error above "
                             "mean + sigma*std, then refit, until stable. 0 disables.")
    parser.add_argument("--min-frames", type=int, default=25,
                        help="Never reject below this many frames.")
    parser.add_argument("--reject-rounds", type=int, default=1,
                        help="Rejection rounds. Default 1. More rounds keep lowering "
                             "RMS but drift the intrinsics -- see "
                             "calibrate_with_rejection's docstring before raising this.")
    args = parser.parse_args()

    objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_MM

    objpoints, imgpoints = [], []
    detected, failed = [], []
    ts = stamp()
    total = 0

    if args.images:
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(args.images, e)))
        files = sorted(files)
        if not files:
            raise SystemExit(f"No images found in {args.images}")
        total = len(files)

        for f in files:
            img = cv2.imread(f)
            if img is None:
                print(f"[skip] cannot read {f}")
                failed.append(f)
                continue
            ret, corners = detect_chessboard(img)
            if ret:
                objpoints.append(objp)
                imgpoints.append(corners)
                detected.append((f, img, corners))
                print(f"[ok]   {os.path.basename(f)}")
                if args.display:
                    disp = img.copy()
                    cv2.drawChessboardCorners(disp, PATTERN_SIZE, corners, True)
                    cv2.imshow("calibration", disp)
                    cv2.waitKey(500)
            else:
                failed.append(f)
                print(f"[fail] {os.path.basename(f)}")
    else:
        device = args.camera if args.camera >= 0 else 0
        frame_dir = None if args.no_save_frames else f"captured_frames_{ts}"
        objpoints, imgpoints, detected = capture_from_camera(
            device, objp, args.frames, frame_dir=frame_dir,
        )
        total = len(objpoints)
        if frame_dir:
            print(f"\nCaptured {len(objpoints)} frame(s) to {frame_dir}/.")
            print(f"Re-calibrate later with: python scripts/hardware_setup/calibrate_camera.py --images {frame_dir}")

    if args.out is None:
        args.out = f"calibration_{ts}.npz"

    if args.display:
        cv2.destroyAllWindows()

    if len(objpoints) < 3:
        raise SystemExit(f"Need at least 3 valid images, got {len(objpoints)}.")

    h, w = detected[0][1].shape[:2]

    flags = 0
    if not args.free_k3:
        flags |= cv2.CALIB_FIX_K3
    if args.zero_tangent:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST

    print()
    ret, mtx, dist, rvecs, tvecs, kept, errs = calibrate_with_rejection(
        objpoints, imgpoints, (w, h), flags,
        reject_sigma=args.reject_sigma, min_frames=args.min_frames,
        rounds=args.reject_rounds)

    mean_err = ret
    np.savez(args.out, mtx=mtx, dist=dist, rvecs=np.array(rvecs), tvecs=np.array(tvecs),
             image_size=(w, h), squares_mm=SQUARE_MM, checker_dim=CHECKER_DIM,
             pattern_size=PATTERN_SIZE, reprojection_error=mean_err,
             frames_used=len(kept), frames_detected=len(objpoints))

    fh, fv, fd = fov_degrees(mtx, w, h)
    k = dist.ravel()
    r = np.linspace(0, np.hypot(w, h) / 2 / mtx[0, 0], 40)
    scale = 1 + k[0] * r**2 + k[1] * r**4 + (k[4] if len(k) > 4 else 0) * r**6
    monotonic = bool(np.all(np.diff(scale) <= 1e-12) or np.all(np.diff(scale) >= -1e-12))

    print("\n================ Calibration Result ================")
    print(f"Images used     : {len(kept)} / {len(objpoints)} detected"
          f" / {total} total")
    print(f"Image size      : {w} x {h}")
    print(f"Camera matrix   :\n{mtx}")
    print(f"Distortion      : {k}")
    print(f"Reprojection err: {mean_err:.4f} px RMS   (mean/img {errs.mean():.4f},"
          f" worst {errs.max():.4f})")
    print(f"FOV             : {fh:.1f} h  x  {fv:.1f} v  ({fd:.1f} diagonal)")
    print(f"  spec sheet dFoV {SPEC_DFOV_DEG:.1f} -> delta {fd - SPEC_DFOV_DEG:+.1f} deg"
          f"   {'OK' if abs(fd - SPEC_DFOV_DEG) < 5 else 'CHECK THIS'}")
    print(f"  principal point offset from centre: "
          f"{mtx[0,2] - w/2:+.1f}, {mtx[1,2] - h/2:+.1f} px")
    print(f"Radial curve    : {'monotonic' if monotonic else 'NON-MONOTONIC (overfit)'}")
    print(f"Saved to        : {args.out}")
    print("=====================================================")
    if abs(fd - SPEC_DFOV_DEG) >= 5:
        print("\nWARNING: calibrated FOV disagrees with the spec sheet by >5 deg."
              "\nThat is a real problem; a low RMS does not redeem it. Recapture with"
              "\nthe board filling the frame corners, not just the centre.")
    elif mean_err > 2.0:
        print("\nNOTE: RMS above 2 px, usually a few blurred or grazing-angle frames."
              "\nPrefer recapturing over raising --reject-rounds: extra rounds lower"
              "\nRMS while drifting the intrinsics away from the spec-sheet FOV.")

    if failed:
        print(f"\nWARNING: {len(failed)} image(s) had no detectable 7x9 corner grid:")
        for f in failed:
            print(f"  - {f}")

    if not args.no_save_detected:
        outdir = f"calib_detected_{ts}"
        os.makedirs(outdir, exist_ok=True)
        for i, (f, img, corners) in enumerate(detected):
            cv2.drawChessboardCorners(img, PATTERN_SIZE, corners, True)
            name = f"frame_{i:04d}.png" if not args.images else os.path.basename(f)
            cv2.imwrite(os.path.join(outdir, name), img)
        print(f"Annotated images saved to {outdir}/")
    else:
        print("Annotated images not saved (--no-save-detected).")


if __name__ == "__main__":
    main()
