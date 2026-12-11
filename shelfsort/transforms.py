"""Coordinate frames.

Three frames are used:
  image frame  : pixels
  shelf frame  : mm, origin at the top-left corner of ArUco marker 0,
                 x right, y down, z into the shelf
  robot frame  : metres, the robot base frame

image -> shelf comes from the ArUco calibration (calibrate.py).
shelf -> robot is a fixed rigid transform, taught once like an ABB work
object from three points (this module).
"""
from __future__ import annotations

import numpy as np


def frame_from_three_points(origin: np.ndarray, x_point: np.ndarray, y_point: np.ndarray) -> np.ndarray:
    """Build a 4x4 transform (shelf frame -> robot frame) from three taught points.

    The x axis points from origin to x_point. The y axis is the part of
    (y_point - origin) perpendicular to x (Gram-Schmidt), so small teaching
    errors do not break orthogonality. z = x cross y.
    Translation is in metres (robot units); rotation is unitless.
    """
    origin, x_point, y_point = (np.asarray(p, dtype=np.float64) for p in (origin, x_point, y_point))
    x = x_point - origin
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        raise ValueError("x_point coincides with origin")
    x /= nx
    y = y_point - origin
    y -= x * np.dot(x, y)
    ny = np.linalg.norm(y)
    if ny < 1e-9:
        raise ValueError("y_point is on the x axis; the three points are collinear")
    y /= ny
    z = np.cross(x, y)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, origin
    return T


def shelf_mm_to_robot(T_shelf_to_robot: np.ndarray, p_mm: np.ndarray) -> np.ndarray:
    """Map shelf-frame points in mm (N x 3, or N x 2 with z = 0) to robot metres."""
    p = np.atleast_2d(np.asarray(p_mm, dtype=np.float64))
    if p.shape[1] == 2:
        p = np.hstack([p, np.zeros((len(p), 1))])
    p_m = p / 1000.0
    out = (T_shelf_to_robot[:3, :3] @ p_m.T).T + T_shelf_to_robot[:3, 3]
    return out


def robot_to_shelf_mm(T_shelf_to_robot: np.ndarray, p_robot: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p_robot, dtype=np.float64))
    R, t = T_shelf_to_robot[:3, :3], T_shelf_to_robot[:3, 3]
    return ((R.T @ (p - t).T).T) * 1000.0


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to N x 2 points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:3]
