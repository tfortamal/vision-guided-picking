"""Calibrate the webcam's lens distortion with the printed checkerboard.

    python calibrate_camera.py --camera 0 --square 18

Hold the checkerboard (on stiff card) in front of the camera at different
positions, distances and angles, covering the corners of the image. Press
SPACE to capture a view when the corners are found (green), at least 15
views; press C to calibrate and save config/camera_calibration.npz; Q quits.
The RMS error is printed: below about 0.5 px is good for a webcam.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from shelfsort.capture import open_camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--cols", type=int, default=9, help="inner corners across")
    ap.add_argument("--rows", type=int, default=6, help="inner corners down")
    ap.add_argument("--square", type=float, default=18.0, help="measured square size in mm")
    ap.add_argument("--out", default="config/camera_calibration.npz")
    a = ap.parse_args()

    pattern = (a.cols, a.rows)
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : a.cols, 0 : a.rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts = [], []
    cap = open_camera(a.camera)
    size = None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        view = frame.copy()
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            cv2.drawChessboardCorners(view, pattern, corners, found)
        cv2.putText(view, f"views: {len(obj_pts)}  SPACE capture  C calibrate  Q quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("calibrate_camera", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" ") and found:
            obj_pts.append(objp.copy())
            img_pts.append(corners)
        elif k == ord("c") and len(obj_pts) >= 10:
            rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
            Path(a.out).parent.mkdir(exist_ok=True)
            np.savez(a.out, K=K, dist=dist, rms=rms, size=np.array(size))
            print(f"saved {a.out}: RMS reprojection error {rms:.3f} px from {len(obj_pts)} views")
            print("K =\n", K, "\ndist =", dist.ravel())
            break
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
