"""The three calibrations, done once at setup, in this order.

1. Camera calibration (intrinsics). A checkerboard is shown to the camera in
   many poses; OpenCV solves for focal length, optical centre and lens
   distortion. Output: K, dist, and the RMS reprojection error in pixels.

2. Conveyor calibration. A mark on the belt is touched with the robot's tool
   (TCP) upstream, the belt is run, and the same mark is touched again
   downstream. The two points give the belt direction in the robot frame; the
   distance divided by the encoder counts gives mm per count. This is how ABB
   (conveyor tracking), Fanuc (line tracking) and UR set up a conveyor.

3. Camera-to-robot calibration (extrinsics, eye-to-hand). A sheet with ArUco
   markers is laid on the belt under the camera, an image is taken and the
   encoder count is latched. The belt carries the sheet into the robot's
   reach, and the robot touches each marker centre. Each touched point is
   moved back by the belt travel (step 2), so it is known where every marker
   was when the image was taken. solvePnP then finds where the camera is in
   the robot frame. Same idea as the shelf's three-point work object.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera, undistort_normalised
from .scene import BOARD_INNER, board_object_points, render_checkerboard


# ---- 1. camera calibration ---------------------------------------------------

@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    rms_px: float
    views: int
    example: np.ndarray | None = None          # one view with corners drawn


def _random_board_pose(cam: Camera, rng) -> tuple[np.ndarray, np.ndarray]:
    w, h = cam.size
    cols, rows = BOARD_INNER
    from .scene import BOARD_SQUARE
    centre_b = np.array([(cols - 1) / 2 * BOARD_SQUARE, (rows - 1) / 2 * BOARD_SQUARE, 0])
    while True:
        ax, ay, az = np.radians(rng.uniform(-35, 35)), np.radians(rng.uniform(-35, 35)), np.radians(rng.uniform(-20, 20))
        R, _ = cv2.Rodrigues(np.array([ax, ay, az]))
        z = rng.uniform(0.45, 0.85)
        u, v = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.18 * h, 0.82 * h)
        c = np.array([(u - cam.K[0, 2]) / cam.K[0, 0] * z, (v - cam.K[1, 2]) / cam.K[1, 1] * z, z])
        t = c - R @ centre_b
        pts_c = (R @ board_object_points().T).T + t
        rvec = np.zeros(3)
        px, _ = cv2.projectPoints(pts_c, rvec, np.zeros(3), cam.K, cam.dist)
        px = px.reshape(-1, 2)
        if (px[:, 0].min() > 25 and px[:, 1].min() > 25 and px[:, 0].max() < w - 25 and px[:, 1].max() < h - 25):
            return R, t


def calibrate_intrinsics(true_cam: Camera, views: int, rng) -> Intrinsics:
    """Render `views` checkerboard images through the (unknown) true camera and
    calibrate from the images alone."""
    pattern = BOARD_INNER
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    obj_pts, img_pts, example = [], [], None
    while len(obj_pts) < views:
        R, t = _random_board_pose(true_cam, rng)
        img = render_checkerboard(true_cam, R, t, rng)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), crit)
        obj_pts.append(board_object_points())
        img_pts.append(corners)
        if example is None:
            example = img.copy()
            cv2.drawChessboardCorners(example, pattern, corners, True)
    # k3 fixed at 0: a standard lens is described well by k1, k2 (+ tangential), and a free k3
    # trades off against them and against the focal length
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, true_cam.size, None, None, flags=cv2.CALIB_FIX_K3)
    return Intrinsics(K, dist.ravel()[:5], float(rms), len(obj_pts), example)


# ---- 2. conveyor calibration -------------------------------------------------

@dataclass
class ConveyorCal:
    direction: np.ndarray    # unit vector of belt flow, robot frame
    mm_per_count: float
    z_belt: float            # belt surface height in the robot frame (m)


def calibrate_conveyor(p_up: np.ndarray, enc_up: int, p_down: np.ndarray, enc_down: int) -> ConveyorCal:
    """Two touches of the same belt mark, before and after running the belt."""
    d = np.asarray(p_down, float) - np.asarray(p_up, float)
    d[2] = 0.0                                  # the belt is level; height comes from the touches
    dist_m = np.linalg.norm(d)
    return ConveyorCal(d / dist_m, dist_m * 1000.0 / (enc_down - enc_up), float((p_up[2] + p_down[2]) / 2))


def belt_shift(conv: ConveyorCal, counts) -> np.ndarray:
    """Robot-frame displacement (m) for a number of encoder counts."""
    return conv.direction * (np.asarray(counts, float)[..., None] * conv.mm_per_count / 1000.0)


# ---- 3. camera-to-robot calibration ------------------------------------------

@dataclass
class Extrinsics:
    camera: Camera           # estimated camera (intrinsics from step 1, pose from here)
    rms_px: float            # reprojection error of the marker centres
    markers: int
    image_px: dict           # marker id -> detected centre (px), for drawing


def marker_centres_px(image: np.ndarray, K: np.ndarray, dist: np.ndarray) -> tuple[dict, dict]:
    """ArUco marker centres. The centre is the intersection of the diagonals,
    computed after removing lens distortion (exact under perspective).
    Returns (normalised coordinates, pixel coordinates) keyed by marker id."""
    from .scene import ARUCO_DICT
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
    params = det.getDetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det.setDetectorParameters(params)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    norm, pix = {}, {}
    if ids is None:
        return norm, pix
    for c, i in zip(corners, ids.ravel()):
        n = undistort_normalised(c.reshape(4, 2), K, dist)
        a1, a2, b1, b2 = n[0], n[2], n[1], n[3]
        A = np.column_stack([a2 - a1, b1 - b2])
        s = np.linalg.solve(A, b1 - a1)[0]
        centre_n = a1 + s * (a2 - a1)
        norm[int(i)] = centre_n
        pix[int(i)] = c.reshape(4, 2).mean(0)
    return norm, pix


def calibrate_camera_to_robot(image: np.ndarray, enc_image: int, touched: dict, enc_touch: int,
                              intr: Intrinsics, conv: ConveyorCal, size) -> Extrinsics:
    """touched: marker id -> robot-frame point the TCP touched (belt stopped, at enc_touch)."""
    norm, pix = marker_centres_px(image, intr.K, intr.dist)
    ids = sorted(set(norm) & set(touched))
    if len(ids) < 4:
        raise RuntimeError(f"only {len(ids)} calibration markers both seen and touched")
    shift = belt_shift(conv, enc_touch - enc_image)
    obj = np.array([touched[i] for i in ids], np.float64) - shift     # where the markers were at the image
    img_n = np.array([norm[i] for i in ids], np.float64)
    I3 = np.eye(3)
    ok, rvec, tvec = cv2.solvePnP(obj, img_n, I3, None, flags=cv2.SOLVEPNP_SQPNP)
    rvec, tvec = cv2.solvePnPRefineLM(obj, img_n, I3, None, rvec, tvec)
    cam = Camera.from_pnp(intr.K, intr.dist, size, rvec, tvec)
    # reprojection error, measured in undistorted pixels (K applied to normalised coordinates)
    det_px = img_n @ intr.K[:2, :2].T + intr.K[:2, 2]
    proj_px = cv2.projectPoints(obj, rvec, tvec, intr.K, None)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj_px - det_px) ** 2, axis=1))))
    return Extrinsics(cam, rms, len(ids), {i: pix[i] for i in ids})
