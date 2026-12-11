"""Render box labels (QR or EAN-13) and ArUco markers as images.

Used both by the synthetic renderer and by make_printables.py, so the
printed labels are exactly what the pipeline was tested on.
"""
from __future__ import annotations

import cv2
import numpy as np
from barcode import EAN13


def qr_modules(text: str) -> np.ndarray:
    """QR code as a 0/255 module grid (1 px per module), quiet zone included."""
    enc = cv2.QRCodeEncoder.create()
    return enc.encode(text)


def box_to_ean13(box_id: str) -> str:
    """BOX-07 -> '200000000007' (+ check digit added by the encoder).

    OpenCV's built-in barcode reader supports the EAN/UPC family, not
    Code 128, so the 1D option encodes the box number as an EAN-13 in the
    '2' prefix range (reserved for in-store / internal use)."""
    n = int(box_id.split("-")[-1])
    return f"2000000000{n:02d}"


def ean13_to_box(code: str) -> str | None:
    if len(code) == 13 and code.isdigit() and code.startswith("2000000000"):
        return f"BOX-{int(code[10:12]):02d}"
    return None


def ean13_modules(box_id: str) -> np.ndarray:
    """EAN-13 as a 1-row 0/255 module strip with quiet zones (11 left, 7 right)."""
    bits = EAN13(box_to_ean13(box_id)).build()[0]
    row = np.array([0 if c == "1" else 255 for c in bits], dtype=np.uint8)
    return np.concatenate([np.full(11, 255, np.uint8), row, np.full(7, 255, np.uint8)])[None, :]


def render_code(text: str, size_px: int, kind: str = "qr") -> np.ndarray:
    """QR: size_px square. EAN-13: size_px wide, size_px/2 tall."""
    if kind == "qr":
        m = qr_modules(text)
        return cv2.resize(m, (size_px, size_px), interpolation=cv2.INTER_NEAREST)
    if kind == "ean13":
        m = ean13_modules(text)
        return cv2.resize(m, (size_px, max(8, size_px // 2)), interpolation=cv2.INTER_AREA)
    raise ValueError(kind)


def render_label(
    box_id: str,
    px_per_mm: float,
    label_w_mm: float = 80,
    label_h_mm: float = 80,
    code_mm: float = 50,
    kind: str = "qr",
    color: tuple[int, int, int] = (235, 235, 235),
) -> np.ndarray:
    """A BGR label: light card, the code centred near the top, the ID as text below."""
    w, h = int(round(label_w_mm * px_per_mm)), int(round(label_h_mm * px_per_mm))
    img = np.full((h, w, 3), color, np.uint8)
    code_px = int(round(code_mm * px_per_mm))
    code = render_code(box_id, code_px, kind)
    ch, cw = code.shape
    x0 = (w - cw) // 2
    y0 = max(1, int(round(4 * px_per_mm)))
    img[y0 : y0 + ch, x0 : x0 + cw] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
    # human-readable ID under the code
    scale = max(0.3, 0.09 * px_per_mm * label_w_mm / 80 * 3.0)
    thick = max(1, int(round(px_per_mm * 0.6)))
    (tw, th), _ = cv2.getTextSize(box_id, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    ty = min(h - 3, y0 + ch + th + int(3 * px_per_mm))
    cv2.putText(img, box_id, ((w - tw) // 2, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (90, 90, 90), max(1, int(px_per_mm * 0.4)))
    return img


def aruco_dictionary(name: str = "DICT_4X4_50"):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def render_marker(marker_id: int, size_px: int, dict_name: str = "DICT_4X4_50") -> np.ndarray:
    """ArUco marker, size_px is the black square edge (no white border)."""
    return cv2.aruco.generateImageMarker(aruco_dictionary(dict_name), marker_id, size_px)
