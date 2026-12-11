"""Pinhole camera with lens distortion, placed in the robot base frame.

Frames (metres):
  robot frame  : the robot base frame, z up. Everything the robot is told is in this frame.
  camera frame : OpenCV convention, x right, y down, z along the optical axis.

A camera is its intrinsics (K, dist: from camera calibration) plus its pose in
the robot frame (R_rc: the camera axes written in robot coordinates, C: the
optical centre). The pose is what camera-to-robot calibration finds.

Pixel -> robot: remove lens distortion, turn the pixel into a ray from the
optical centre, rotate the ray into the robot frame, and intersect it with the
plane the point lies on (the belt surface, or the top of a box of known height).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def look_at(C: np.ndarray, target: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Rotation camera -> robot for a camera at C looking at target, with the
    image x axis as close as possible to `right`."""
    z = np.asarray(target, float) - np.asarray(C, float)
    z /= np.linalg.norm(z)
    x = np.asarray(right, float) - z * np.dot(right, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def undistort_normalised(px: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Pixels -> normalised image coordinates (x/z, y/z) with lens distortion removed."""
    px = np.asarray(px, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(px, K, dist, criteria=_UNDISTORT_CRITERIA).reshape(-1, 2)


def pixels_to_plane(px, K, dist, R_rc, C, z_plane: float) -> np.ndarray:
    """Pixels -> 3D robot-frame points on the horizontal plane z = z_plane."""
    n = undistort_normalised(px, K, dist)
    rays = np.column_stack([n, np.ones(len(n))]) @ np.asarray(R_rc).T
    s = (z_plane - C[2]) / rays[:, 2]
    return np.asarray(C) + s[:, None] * rays


@dataclass
class Camera:
    K: np.ndarray                 # 3x3 intrinsic matrix (fx, fy, cx, cy)
    dist: np.ndarray              # k1, k2, p1, p2, k3
    size: tuple[int, int]         # (width, height) in pixels
    R_rc: np.ndarray              # 3x3 rotation, camera frame -> robot frame
    C: np.ndarray                 # optical centre in the robot frame (m)
    _distort_maps: tuple | None = field(default=None, repr=False)

    # robot -> camera, the form OpenCV's projectPoints / solvePnP use
    def rvec_tvec(self) -> tuple[np.ndarray, np.ndarray]:
        R_cr = self.R_rc.T
        rvec, _ = cv2.Rodrigues(R_cr)
        return rvec, -R_cr @ self.C

    @classmethod
    def from_pnp(cls, K, dist, size, rvec, tvec) -> "Camera":
        R_cr, _ = cv2.Rodrigues(rvec)
        R_rc = R_cr.T
        return cls(np.asarray(K, float), np.asarray(dist, float).ravel(), size, R_rc, -R_rc @ np.ravel(tvec))

    def project(self, P: np.ndarray, distort: bool = True, pad: int = 0) -> np.ndarray:
        """Robot-frame points (N x 3) -> pixels (N x 2). `pad` shifts the result for
        drawing on a padded canvas (synthetic images only)."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        rvec, tvec = self.rvec_tvec()
        d = self.dist if distort else np.zeros(5)
        px, _ = cv2.projectPoints(P, rvec, tvec, self.K, d)
        return px.reshape(-1, 2) + pad

    def pixels_to_plane(self, px, z_plane: float) -> np.ndarray:
        return pixels_to_plane(px, self.K, self.dist, self.R_rc, self.C, z_plane)

    def distort_image(self, ideal: np.ndarray, pad: int = 0) -> np.ndarray:
        """Apply this camera's lens distortion to an image rendered with an ideal
        pinhole (same K) on a canvas padded by `pad` px on every side, so the
        corners of a barrel-distorted image still have real pixels behind them.
        Used only to make synthetic images."""
        if self._distort_maps is None:
            w, h = self.size
            u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            n = undistort_normalised(np.column_stack([u.ravel(), v.ravel()]), self.K, self.dist)
            mx = (self.K[0, 0] * n[:, 0] + self.K[0, 2]).reshape(h, w).astype(np.float32)
            my = (self.K[1, 1] * n[:, 1] + self.K[1, 2]).reshape(h, w).astype(np.float32)
            self._distort_maps = (mx, my)
        mx, my = self._distort_maps
        return cv2.remap(ideal, mx + pad, my + pad, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
