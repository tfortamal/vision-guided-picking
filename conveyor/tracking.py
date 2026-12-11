"""Runtime: detect, convert to robot coordinates, hand over, track.

When a box passes the camera, the camera is triggered and the conveyor
encoder count is latched at the moment of exposure (in a real cell the
trigger and the latch are the same hardware signal). The vision system then:

  1. finds the top face of the box in the image,
  2. converts its outline from pixels to robot-frame millimetres on the plane
     of the box top (belt height + box height),
  3. measures centre and angle there, and checks the size against the product,
  4. sends the robot: product, x, y, z, rz, and the latched encoder count.

The robot does not care how late the message arrives: it adds the belt travel
since the latched count, so the target moves with the belt:

  position now = position at the image + belt direction x (counts now - counts at image) x mm per count
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import ConveyorCal, belt_shift
from .camera import Camera
from .scene import SKUS

TOP_FACE_THRESHOLD = 145   # grey level separating the lit box tops from belt and box sides


@dataclass
class Detection:
    sku: str
    centre: np.ndarray      # robot frame (m), top-face centre
    rz_deg: float           # long-axis angle in the robot XY plane, 0..180
    size_mm: tuple          # measured length, width of the top face
    contour_px: np.ndarray
    centre_px: np.ndarray


def _long_axis_deg(rect_pts: np.ndarray) -> float:
    e1, e2 = rect_pts[1] - rect_pts[0], rect_pts[2] - rect_pts[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    return float(np.degrees(np.arctan2(e[1], e[0])) % 180.0)


def measure_on_plane(cam: Camera, contour_px: np.ndarray, z_plane: float):
    """Map a pixel outline to the robot plane z = z_plane; return centre, angle and size there."""
    P = cam.pixels_to_plane(contour_px, z_plane)
    xy_mm = (P[:, :2] * 1000.0).astype(np.float32)
    m = cv2.moments(xy_mm.reshape(-1, 1, 2))
    centre = np.array([m["m10"] / m["m00"] / 1000.0, m["m01"] / m["m00"] / 1000.0, z_plane])
    rect = cv2.minAreaRect(xy_mm)
    L, W = sorted(rect[1], reverse=True)
    return centre, _long_axis_deg(cv2.boxPoints(rect)), (L, W)


def detect_boxes(image: np.ndarray, cam: Camera, z_belt: float, use_height: bool = True) -> list[Detection]:
    """Find every box top fully inside the image. The product (and so its height)
    is chosen by which product's size the top face matches on that product's plane."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (gray > TOP_FACE_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = gray.shape
    out = []
    for c in contours:
        if cv2.contourArea(c) < 2000:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 2 or y <= 2 or x + bw >= w - 3 or y + bh >= h - 3:
            continue                                  # partly out of view: wait for the next image
        px = c.reshape(-1, 2).astype(np.float64)
        best = None
        for sku, (L, W, H) in SKUS.items():
            centre, rz, (mL, mW) = measure_on_plane(cam, px, z_belt + H)
            err = abs(mL - L * 1000) + abs(mW - W * 1000)
            if best is None or err < best[0]:
                best = (err, sku, centre, rz, (mL, mW))
        _, sku, centre, rz, size = best
        if not use_height:                            # the naive version: everything on the belt plane
            centre, rz, size = measure_on_plane(cam, px, z_belt)
        out.append(Detection(sku, centre, rz, size, px, cam.project(centre[None])[0]))
    return out


def handover_message(name: str, det: Detection, enc_latch: int) -> str:
    """What the vision PC sends to the robot controller (robot base frame, mm and degrees)."""
    x, y, z = det.centre * 1000.0
    return f"PICK,{name},{det.sku},{x:.1f},{y:.1f},{z:.1f},{det.rz_deg:.1f},{enc_latch}"


def track(centre_at_image: np.ndarray, enc_latch: int, enc_now: int, conv: ConveyorCal) -> np.ndarray:
    """Where the box is now, from where it was in the image and the belt travel since."""
    return centre_at_image + belt_shift(conv, enc_now - enc_latch)
