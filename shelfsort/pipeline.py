"""One frame in, slot readings out; plus drawing helpers for the live view."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibrate import CalibrationError, ShelfPose, estimate_pose, make_detector
from .config import ShelfConfig
from .id_reader import EMPTY, UNREADABLE, read_all
from .slots import face_reference, rectify_shelf, slot_crops, slot_polygons_in_image


@dataclass
class FrameResult:
    pose: ShelfPose | None
    readings: dict[str, str]
    rectified: np.ndarray | None
    error: str | None = None


class ShelfVision:
    def __init__(self, cfg: ShelfConfig, undistort=None, fixed_pose: ShelfPose | None = None):
        """fixed_pose: reuse a calibration instead of re-detecting markers every
        frame (the camera is fixed). Markers are still checked to catch drift."""
        self.cfg = cfg
        self.detector = make_detector(cfg)
        self.undistort = undistort
        self.fixed_pose = fixed_pose

    def process(self, image: np.ndarray) -> FrameResult:
        if self.undistort is not None:
            image = self.undistort(image)
        try:
            pose = estimate_pose(image, self.cfg, self.detector)
        except CalibrationError as e:
            if self.fixed_pose is None:
                return FrameResult(None, {}, None, str(e))
            pose = self.fixed_pose  # markers hidden this frame: keep the last calibration
        rect = rectify_shelf(image, pose.H_img_to_shelf, self.cfg)
        readings = read_all(slot_crops(rect, self.cfg), face_reference(rect, self.cfg))
        return FrameResult(pose, readings, rect)


def draw_overlay(image: np.ndarray, cfg: ShelfConfig, res: FrameResult, committed: dict | None = None) -> np.ndarray:
    out = image.copy()
    if res.pose is None:
        cv2.putText(out, f"SHELF NOT FOUND: {res.error}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        return out
    for mid, c in res.pose.image_corners.items():
        cv2.polylines(out, [c.astype(np.int32)], True, (255, 200, 0), 2)
    polys = slot_polygons_in_image(res.pose.H_shelf_to_img, cfg)
    show = committed if committed is not None else res.readings
    for s in cfg.slots:
        r = show.get(s.id, UNREADABLE)
        r = EMPTY if r is None else r
        if r == EMPTY:
            col, txt = (160, 160, 160), "empty"
        elif r == UNREADABLE:
            col, txt = (0, 165, 255), "?"
        elif r == s.target:
            col, txt = (0, 200, 0), r
        else:
            col, txt = (0, 0, 255), r
        p = polys[s.id].astype(np.int32)
        cv2.polylines(out, [p], True, col, 2, cv2.LINE_AA)
        org = tuple(p[0] + np.array([4, 18]))
        cv2.putText(out, s.id, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        org2 = tuple(p[3] + np.array([4, -6]))
        cv2.putText(out, txt, org2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, txt, org2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(
        out,
        f"calib err {res.pose.reproj_px:.2f}px / {res.pose.reproj_mm:.2f}mm  markers {res.pose.marker_ids}",
        (12, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return out
