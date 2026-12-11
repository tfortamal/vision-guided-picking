"""Synthetic camera frames of the shelf, with ground truth.

Renders the shelf face in the shelf frame (mm), places labelled boxes in
slots, then projects it into a 1280x720 'wall camera' image through a random
but plausible perspective, with lighting changes, blur, noise, JPEG
compression and optional occlusion by a hand/arm.

This is how the whole pipeline is developed and tested before the real
mock-up exists. The real run replaces only this module with capture.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import ShelfConfig
from .labels import render_label, render_marker

CAM_W, CAM_H = 1280, 720

BOX_COLORS = [  # BGR cardboard-ish tints
    (70, 120, 170), (60, 105, 150), (80, 130, 175), (65, 115, 160),
    (75, 125, 165), (55, 100, 145), (85, 135, 180), (68, 110, 158),
]


@dataclass
class Frame:
    image: np.ndarray            # BGR camera image
    H_shelf_to_img: np.ndarray   # ground-truth homography, shelf mm -> image px
    occupancy: dict              # ground-truth slot -> box id or None
    occluded_slots: set          # slots whose label is covered by the hand


def render_shelf_face(
    cfg: ShelfConfig,
    occupancy: dict,
    px_per_mm: float = 3.0,
    kind: str = "qr",
    code_mm: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = rng or np.random.default_rng()
    s = px_per_mm
    W, H = int(round(cfg.width_mm * s)), int(round(cfg.height_mm * s))
    face = np.zeros((H, W, 3), np.uint8)
    face[:] = (175, 198, 215)  # light cardboard
    # mild texture
    tex = rng.normal(0, 4, (H // 8 + 1, W // 8 + 1)).astype(np.float32)
    tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_CUBIC)
    face = np.clip(face.astype(np.float32) + tex[..., None], 0, 255).astype(np.uint8)

    # ArUco markers
    m_px = int(round(cfg.marker_size_mm * s))
    for mid, (x, y) in cfg.marker_positions.items():
        mk = render_marker(mid, m_px, cfg.marker_dict)
        x0, y0 = int(round(x * s)), int(round(y * s))
        face[y0 : y0 + m_px, x0 : x0 + m_px] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)

    code_mm = code_mm if code_mm is not None else cfg.code_mm
    for i, slot in enumerate(cfg.slots):
        x0, y0 = int(round(slot.x * s)), int(round(slot.y * s))
        x1, y1 = int(round((slot.x + slot.w) * s)), int(round((slot.y + slot.h) * s))
        # dark slot interior with a vertical shading gradient
        grad = np.linspace(35, 70, y1 - y0, dtype=np.float32)[:, None, None]
        face[y0:y1, x0:x1] = np.clip(np.broadcast_to(grad, (y1 - y0, x1 - x0, 3)), 0, 255).astype(np.uint8)
        box = occupancy.get(slot.id)
        if box is None:
            continue
        # box front: sits on the slot floor, small random sideways offset
        bw, bh = slot.w - 10, slot.h - 6
        jx = float(rng.uniform(-3, 3))
        bx0 = int(round((slot.x + (slot.w - bw) / 2 + jx) * s))
        by0 = int(round((slot.y + slot.h - bh) * s))
        bx1, by1 = bx0 + int(round(bw * s)), by0 + int(round(bh * s))
        color = BOX_COLORS[sum(map(ord, box)) % len(BOX_COLORS)]
        face[by0:by1, bx0:bx1] = color
        lab = render_label(box, s, cfg.label_w_mm, cfg.label_h_mm, code_mm, kind)
        lh, lw = lab.shape[:2]
        lx0 = bx0 + ((bx1 - bx0) - lw) // 2
        ly0 = by0 + ((by1 - by0) - lh) // 2
        face[ly0 : ly0 + lh, lx0 : lx0 + lw] = lab
    return face


def random_camera_homography(cfg: ShelfConfig, rng: np.random.Generator, fill: float | None = None) -> np.ndarray:
    """Homography shelf mm -> camera px for a wall camera looking at the shelf
    slightly from above and to the side."""
    fill = fill if fill is not None else float(rng.uniform(0.72, 0.86))  # shelf height as fraction of image
    h_px = fill * CAM_H
    w_px = h_px * cfg.width_mm / cfg.height_mm
    cx = CAM_W / 2 + rng.uniform(-0.08, 0.08) * CAM_W
    cy = CAM_H / 2 + rng.uniform(-0.04, 0.04) * CAM_H
    # perspective: the top edge narrower than the bottom (camera above), plus a side skew
    top_shrink = rng.uniform(0.0, 0.12)
    side = rng.uniform(-0.08, 0.08)
    rot = np.deg2rad(rng.uniform(-4, 4))
    quad = np.array(
        [
            [-w_px / 2 * (1 - top_shrink), -h_px / 2],
            [w_px / 2 * (1 - top_shrink), -h_px / 2],
            [w_px / 2, h_px / 2],
            [-w_px / 2, h_px / 2],
        ]
    )
    quad[:, 1] += quad[:, 0] * side  # one side further away
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    quad = quad @ R.T + [cx, cy]
    src = np.array([[0, 0], [cfg.width_mm, 0], [cfg.width_mm, cfg.height_mm], [0, cfg.height_mm]], np.float64)
    return cv2.getPerspectiveTransform(src.astype(np.float32), quad.astype(np.float32)).astype(np.float64)


def _hand_polygon(rng: np.random.Generator, target_xy: np.ndarray) -> np.ndarray:
    """An arm coming in from the bottom or side edge, ending over target_xy."""
    edge = rng.choice(["bottom", "right", "left"])
    if edge == "bottom":
        base = np.array([target_xy[0] + rng.uniform(-150, 150), CAM_H + 40])
    elif edge == "right":
        base = np.array([CAM_W + 40, target_xy[1] + rng.uniform(-100, 100)])
    else:
        base = np.array([-40, target_xy[1] + rng.uniform(-100, 100)])
    d = target_xy - base
    d /= np.linalg.norm(d) + 1e-9
    n = np.array([-d[1], d[0]])
    wid = rng.uniform(55, 80)
    tip = target_xy + d * 30
    return np.array([base + n * wid, tip + n * wid * 0.8, tip + d * 25, tip - n * wid * 0.8, base - n * wid], np.int32)


def render_frame(
    cfg: ShelfConfig,
    occupancy: dict,
    rng: np.random.Generator | None = None,
    H: np.ndarray | None = None,
    kind: str = "qr",
    code_mm: float | None = None,
    occlude: bool = False,
    hard: bool = False,
) -> Frame:
    """One synthetic camera frame. `hard=True` widens the lighting/noise range."""
    rng = rng or np.random.default_rng()
    H = H if H is not None else random_camera_homography(cfg, rng)
    s = 3.0
    face = render_shelf_face(cfg, occupancy, s, kind, code_mm, rng)
    S_inv = np.diag([1 / s, 1 / s, 1.0])
    H_face = H @ S_inv

    # background wall
    bg = np.zeros((CAM_H, CAM_W, 3), np.float32)
    base = rng.uniform(110, 170)
    gx = np.linspace(-1, 1, CAM_W, dtype=np.float32)[None, :]
    bg[:] = (base + 20 * gx)[..., None]
    warped = cv2.warpPerspective(face, H_face, (CAM_W, CAM_H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(face.shape[:2], 255, np.uint8), H_face, (CAM_W, CAM_H)) > 127
    img = bg.copy()
    img[mask] = warped[mask]

    # lighting: global gain plus a soft spotlight / shadow gradient
    gain = rng.uniform(0.55, 1.35) if hard else rng.uniform(0.75, 1.2)
    yy, xx = np.mgrid[0:CAM_H, 0:CAM_W].astype(np.float32)
    lx, ly = rng.uniform(0, CAM_W), rng.uniform(0, CAM_H)
    spot = 1.0 + (0.35 if hard else 0.2) * np.exp(-(((xx - lx) ** 2 + (yy - ly) ** 2) / (2 * (0.4 * CAM_W) ** 2))) - 0.1
    img = img * gain * spot[..., None]

    occluded: set = set()
    if occlude:
        slot = cfg.slots[rng.integers(len(cfg.slots))]
        from .transforms import apply_homography

        c = apply_homography(H, np.array([slot.center]))[0]
        poly = _hand_polygon(rng, c)
        skin = np.array([rng.uniform(90, 140), rng.uniform(120, 170), rng.uniform(170, 220)], np.float32)
        hand = np.zeros((CAM_H, CAM_W), np.uint8)
        cv2.fillPoly(hand, [poly], 255)
        img[hand > 0] = skin * gain
        # record every slot whose label centre is covered
        for sl in cfg.slots:
            p = apply_homography(H, np.array([sl.center]))[0].astype(int)
            if 0 <= p[0] < CAM_W and 0 <= p[1] < CAM_H and hand[p[1], p[0]]:
                occluded.add(sl.id)

    img = np.clip(img, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0.0, 1.6 if hard else 1.0)
    if sigma > 0.2:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    noise = rng.normal(0, rng.uniform(1.5, 8 if hard else 5), img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    q = int(rng.uniform(55 if hard else 70, 95))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return Frame(img, H, dict(occupancy), occluded)


def random_occupancy(cfg: ShelfConfig, rng: np.random.Generator, n_boxes: int | None = None) -> dict:
    """Place the boxes in random slots (at least one slot stays empty)."""
    boxes = list(cfg.box_ids)
    n = n_boxes if n_boxes is not None else len(boxes)
    boxes = list(rng.permutation(boxes)[:n])
    slots = [s.id for s in cfg.slots]
    chosen = list(rng.permutation(slots)[: len(boxes)])
    occ = {s: None for s in slots}
    for s, b in zip(chosen, boxes):
        occ[s] = str(b)
    return occ
