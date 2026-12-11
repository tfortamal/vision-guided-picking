"""Camera-to-shelf calibration from ArUco markers.

The shelf face is a plane, so image -> shelf is a homography. Each detected
marker gives 4 corner correspondences (image px <-> shelf mm); with all 4
markers that is 16 points, solved by least squares. The reprojection error
is reported in pixels and in millimetres on the shelf.

Lens distortion is removed first when a camera calibration file exists
(calibrate_camera.py, checkerboard). A homography assumes a pinhole camera,
so an uncorrected wide-angle webcam bends the slot grid near the edges.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ShelfConfig
from .labels import aruco_dictionary
from .transforms import apply_homography


@dataclass
class ShelfPose:
    H_img_to_shelf: np.ndarray   # 3x3, image px -> shelf mm
    H_shelf_to_img: np.ndarray   # 3x3, shelf mm -> image px
    marker_ids: list[int]        # markers used
    reproj_px: float             # RMS reprojection error of marker corners, pixels
    reproj_mm: float             # same error measured on the shelf, mm
    image_corners: dict          # marker id -> 4x2 detected corners (px)


class CalibrationError(RuntimeError):
    pass


def make_detector(cfg: ShelfConfig) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dictionary(cfg.marker_dict), params)


def detect_markers(gray: np.ndarray, detector: cv2.aruco.ArucoDetector, cfg: ShelfConfig) -> dict[int, np.ndarray]:
    corners, ids, _ = detector.detectMarkers(gray)
    found: dict[int, np.ndarray] = {}
    if ids is None:
        return found
    for c, i in zip(corners, ids.ravel()):
        i = int(i)
        if i in cfg.marker_positions:
            found[i] = c.reshape(4, 2).astype(np.float64)
    return found


def estimate_pose(image: np.ndarray, cfg: ShelfConfig, detector=None, min_markers: int = 3) -> ShelfPose:
    """Find the shelf in the image. Needs at least `min_markers` of the 4 markers
    (3 still gives 12 well-spread points, so one marker may be blocked)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    detector = detector or make_detector(cfg)
    found = detect_markers(gray, detector, cfg)
    if len(found) < min_markers:
        raise CalibrationError(f"only {len(found)} shelf markers visible (need {min_markers})")
    img_pts = np.vstack([found[i] for i in sorted(found)])
    shelf_pts = np.vstack([cfg.marker_corners_mm(i) for i in sorted(found)])
    H_s2i, _ = cv2.findHomography(shelf_pts, img_pts, 0)
    if H_s2i is None:
        raise CalibrationError("homography failed")
    H_i2s = np.linalg.inv(H_s2i)
    proj = apply_homography(H_s2i, shelf_pts)
    reproj_px = float(np.sqrt(np.mean(np.sum((proj - img_pts) ** 2, axis=1))))
    back = apply_homography(H_i2s, img_pts)
    reproj_mm = float(np.sqrt(np.mean(np.sum((back - shelf_pts) ** 2, axis=1))))
    return ShelfPose(H_i2s, H_s2i, sorted(found), reproj_px, reproj_mm, found)


# ---- lens distortion ---------------------------------------------------------

def load_camera_calibration(path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    path = Path(path)
    if not path.exists():
        return None
    d = np.load(path)
    return d["K"], d["dist"]


class Undistorter:
    """Removes lens distortion with a precomputed map (fast per frame)."""

    def __init__(self, K: np.ndarray, dist: np.ndarray, size: tuple[int, int]):
        w, h = size
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
        self.map1, self.map2 = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)
