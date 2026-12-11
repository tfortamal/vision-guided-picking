"""Camera capture with fixed exposure where the driver allows it.

Auto-exposure and auto-focus make the image change on their own, which
looks like a slot changing state. Fix them after the scene is set up.
On macOS the built-in webcam ignores most of these settings; that is noted
in the real-run guide.
"""
from __future__ import annotations

import cv2


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION) if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"camera {index} did not open. On macOS, allow camera access for your terminal "
            "in System Settings > Privacy & Security > Camera, then try again."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap
