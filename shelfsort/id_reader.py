"""Read the box ID in one slot crop.

Each slot gets one of three readings:
  "<box id>"  a code was decoded
  EMPTY       the slot looks empty (dark recess, little texture)
  UNREADABLE  something is there (a box, a hand) but no code could be read

Keeping EMPTY and UNREADABLE apart matters: an unreadable label must never
be treated as a free slot, or the robot would place a box on top of it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .labels import ean13_to_box

EMPTY = "EMPTY"
UNREADABLE = "UNREADABLE"

_qr = cv2.QRCodeDetector()
_bar = cv2.barcode.BarcodeDetector()
# WeChat's QR decoder (opencv-contrib) is far more tolerant of blur and low
# resolution than the default one: on harsh synthetic frames it read 79% of
# labels against 18% (see results/evaluation.md).
_wechat = cv2.wechat_qrcode_WeChatQRCode()


EMPTY_RATIO = 0.55  # empty slot median brightness < 55% of the bare shelf face


def looks_empty(crop: np.ndarray, face_ref: float | None = None, ratio: float = EMPTY_RATIO) -> bool:
    """Empty slot = a dark recess compared with the bare shelf face around it.

    A box front, a label or a hand in front of the slot are all about as
    bright as the face, so they count as occupied. Comparing against the
    face (measured in the same frame) makes the test independent of global
    lighting. A plain contrast test is not enough: an evenly lit hand has no
    contrast and was read as EMPTY in testing, which would have let the robot
    place a box on top of another one.
    """
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    med = float(np.median(g))
    if face_ref is None or face_ref <= 1:
        face_ref = 180.0
    return med < ratio * face_ref and float(np.percentile(g, 90)) < 0.8 * face_ref


def _decode_qr(gray: np.ndarray) -> str | None:
    try:
        res, _ = _wechat.detectAndDecode(gray)
        if res and res[0]:
            return res[0]
    except cv2.error:
        pass
    try:  # default decoder on a sharpened copy as a fallback
        sharp = cv2.addWeighted(gray, 2.0, cv2.GaussianBlur(gray, (0, 0), 2), -1.0, 0)
        txt, _, _ = _qr.detectAndDecode(sharp)
        return txt or None
    except cv2.error:  # OpenCV can assert on some corrupted codes
        return None


def _decode_bar(gray: np.ndarray) -> str | None:
    """EAN-13 at a few scales: OpenCV's barcode detector is sensitive to the
    bar width in pixels (it failed on clean codes at 3-4 px per bar)."""
    for f in (1.0, 0.5, 0.75, 1.5):
        g = gray if f == 1.0 else cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        try:
            ok, infos, _, _ = _bar.detectAndDecodeWithType(g)
        except cv2.error:
            continue
        for code in infos or ():
            box = ean13_to_box(code) if code else None
            if box:
                return box
    return None


def read_slot(crop: np.ndarray, face_ref: float | None = None) -> str:
    if looks_empty(crop, face_ref):
        return EMPTY
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    for g in (gray, cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)):
        t = _decode_qr(g)
        if t:
            return t.strip()
    t = _decode_bar(gray)
    if t:
        return t
    return UNREADABLE


def read_all(crops: dict[str, np.ndarray], face_ref: float | None = None) -> dict[str, str]:
    return {sid: read_slot(c, face_ref) for sid, c in crops.items()}
