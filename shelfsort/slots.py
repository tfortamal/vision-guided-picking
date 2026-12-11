"""Slot map: where each slot is in the image, and a rectified crop of it.

Instead of cropping the tilted slot straight out of the camera image, the
whole shelf face is warped to a front-on view at a fixed scale (px per mm).
Every slot then has the same size and orientation, which makes the ID
reader and the empty/occupied check much more reliable.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import ShelfConfig
from .transforms import apply_homography

RECTIFIED_PX_PER_MM = 3.0


def rectify_shelf(image: np.ndarray, H_img_to_shelf: np.ndarray, cfg: ShelfConfig, px_per_mm: float = RECTIFIED_PX_PER_MM) -> np.ndarray:
    """Front-on view of the shelf face: pixel (u, v) = shelf (u, v) / px_per_mm mm."""
    S = np.diag([px_per_mm, px_per_mm, 1.0])
    size = (int(round(cfg.width_mm * px_per_mm)), int(round(cfg.height_mm * px_per_mm)))
    return cv2.warpPerspective(image, S @ H_img_to_shelf, size, flags=cv2.INTER_LINEAR)


def slot_crops(rectified: np.ndarray, cfg: ShelfConfig, px_per_mm: float = RECTIFIED_PX_PER_MM) -> dict[str, np.ndarray]:
    crops = {}
    for s in cfg.slots:
        x0, y0 = int(round(s.x * px_per_mm)), int(round(s.y * px_per_mm))
        x1, y1 = int(round((s.x + s.w) * px_per_mm)), int(round((s.y + s.h) * px_per_mm))
        crops[s.id] = rectified[y0:y1, x0:x1]
    return crops


def slot_polygons_in_image(H_shelf_to_img: np.ndarray, cfg: ShelfConfig) -> dict[str, np.ndarray]:
    """Each slot outline projected into the camera image (for drawing)."""
    return {s.id: apply_homography(H_shelf_to_img, s.corners()) for s in cfg.slots}


def face_reference(rectified: np.ndarray, cfg: ShelfConfig, px_per_mm: float = RECTIFIED_PX_PER_MM) -> float:
    """Median brightness of the bare shelf face (not slots, not markers)."""
    h, w = rectified.shape[:2]
    mask = np.full((h, w), 255, np.uint8)
    pad = 4
    for s in cfg.slots:
        x0, y0 = int((s.x - pad) * px_per_mm), int((s.y - pad) * px_per_mm)
        x1, y1 = int((s.x + s.w + pad) * px_per_mm), int((s.y + s.h + pad) * px_per_mm)
        mask[max(0, y0):y1, max(0, x0):x1] = 0
    m = cfg.marker_size_mm
    for x, y in cfg.marker_positions.values():
        x0, y0 = int((x - pad) * px_per_mm), int((y - pad) * px_per_mm)
        x1, y1 = int((x + m + pad) * px_per_mm), int((y + m + pad) * px_per_mm)
        mask[max(0, y0):y1, max(0, x0):x1] = 0
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY) if rectified.ndim == 3 else rectified
    vals = gray[mask > 0]
    return float(np.median(vals)) if vals.size else 0.0
