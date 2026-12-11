"""The simulated cell: a belt, its motion and encoder, boxes, and synthetic images.

This module holds the GROUND TRUTH. The vision and calibration code never reads
it directly: they only get images, encoder counts and the points the robot
touched (with teaching error), the same as on a real cell.

Belt coordinates: s along the flow (m, pick line at s = 0, camera upstream at
negative s), lateral across the belt (m, positive to the left of the flow).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera

Z_UP = np.array([0.0, 0.0, 1.0])


# ---- belt geometry and motion -----------------------------------------------

@dataclass
class Belt:
    p0: np.ndarray          # belt centre line at s = 0, on the belt surface (robot frame, m)
    direction: np.ndarray   # unit flow direction (horizontal)
    width: float = 0.40

    @property
    def lateral_axis(self) -> np.ndarray:
        return np.cross(Z_UP, self.direction)

    def point(self, s, lateral=0.0, dz=0.0) -> np.ndarray:
        s, lateral, dz = np.broadcast_arrays(np.asarray(s, float), np.asarray(lateral, float), np.asarray(dz, float))
        return (self.p0 + self.direction * s[..., None] + self.lateral_axis * lateral[..., None]
                + Z_UP * dz[..., None])


class BeltMotion:
    """Belt travel over time: nominal speed with slow drift, plus full stops
    (for example a downstream jam). The encoder counts travel, not time."""

    def __init__(self, duration: float, mm_per_count: float, v_nominal: float = 0.30,
                 stops: tuple[tuple[float, float], ...] = (), dt: float = 1e-3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dt, self.v_nominal, self.mm_per_count = dt, v_nominal, mm_per_count
        t = np.arange(0.0, duration + dt, dt)
        ph = rng.uniform(0, 2 * np.pi, 2)
        v = v_nominal * (1 + 0.08 * np.sin(2 * np.pi * t / 7.0 + ph[0]) + 0.04 * np.sin(2 * np.pi * t / 2.3 + ph[1]))
        ramp = 0.25  # s to stop or restart
        for a, b in stops:
            f = np.clip(np.minimum((t - a) / ramp, (b - t) / ramp), 0, 1)  # 0 outside, 1 inside
            v = v * (1 - f)
        self.t, self.v = t, v
        self.travel = np.concatenate([[0.0], np.cumsum(v[:-1] * dt)])  # m

    def travel_at(self, t) -> np.ndarray:
        return np.interp(t, self.t, self.travel)

    def time_at_travel(self, s) -> np.ndarray:
        """First time the belt has travelled s metres."""
        i = np.searchsorted(self.travel, s)
        return self.t[np.clip(i, 0, len(self.t) - 1)]

    def encoder(self, t) -> np.ndarray:
        """Encoder count at time t (integer counts, true mm per count)."""
        return np.floor(self.travel_at(t) * 1000.0 / self.mm_per_count).astype(np.int64)


# ---- boxes --------------------------------------------------------------------

SKUS = {  # length (along its own x), width, height in metres; height is known per product
    "A": (0.20, 0.15, 0.10),
    "B": (0.25, 0.20, 0.15),
    "C": (0.15, 0.10, 0.06),
}


@dataclass
class Box:
    name: str
    sku: str
    s0: float        # belt coordinate of the centre at belt travel 0
    lateral: float
    yaw: float       # rad, relative to the flow direction

    @property
    def size(self):
        return SKUS[self.sku]

    @staticmethod
    def max_lateral(sku: str, yaw: float, belt_width: float, clearance: float = 0.02) -> float:
        """Largest |lateral| that keeps the box footprint on the belt (side guides)."""
        L, W, _ = SKUS[sku]
        half_across = (L * abs(np.sin(yaw)) + W * abs(np.cos(yaw))) / 2
        return max(0.0, belt_width / 2 - clearance - half_across)

    def centre(self, belt: Belt, travel: float) -> np.ndarray:
        """Centre of the TOP face in the robot frame (what the gripper targets)."""
        return belt.point(self.s0 + travel, self.lateral, self.size[2])

    def corners(self, belt: Belt, travel: float) -> np.ndarray:
        """8 x 3 robot-frame corners: 4 bottom then 4 top."""
        L, W, H = self.size
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        local = np.array([[L, W], [L, -W], [-L, -W], [-L, W]]) / 2
        along = self.s0 + travel + local[:, 0] * c - local[:, 1] * s
        lat = self.lateral + local[:, 0] * s + local[:, 1] * c
        return np.vstack([belt.point(along, lat, 0.0), belt.point(along, lat, H)])


# ---- rendering ----------------------------------------------------------------

def _fill(img, px, color):
    cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], color, lineType=cv2.LINE_AA, shift=4)


def _warp_texture(img, tex, quad_px):
    """Paste a texture onto the image at a projected quadrilateral (ideal pinhole)."""
    h, w = tex.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(src, np.float32(quad_px))
    size = (img.shape[1], img.shape[0])
    warped = cv2.warpPerspective(tex, H, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, size)
    m = (mask.astype(np.float32) / 255.0)[..., None]
    img[:] = (img * (1 - m) + warped * m).astype(np.uint8)


PAD = 200   # px of extra canvas around the ideal image


def _finish(cam: Camera, ideal: np.ndarray, rng) -> np.ndarray:
    img = cam.distort_image(ideal, PAD)
    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    noise = rng.normal(0, 2.5, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# calibration sheet: ArUco markers whose centres the robot touches
SHEET_SIZE = (0.60, 0.36)   # along, across (m)
SHEET_PX_PER_M = 2000
SHEET_MARKER = 0.060        # marker side (m)
SHEET_MARKERS = {i: (a, c) for i, (a, c) in enumerate(
    [(a, c) for c in (0.12, 0.0, -0.12) for a in (-0.23, 0.0, 0.23)])}
ARUCO_DICT = cv2.aruco.DICT_4X4_50


def sheet_texture() -> np.ndarray:
    A, Cw = SHEET_SIZE
    w, h = int(A * SHEET_PX_PER_M), int(Cw * SHEET_PX_PER_M)
    tex = np.full((h, w, 3), 235, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    m = int(SHEET_MARKER * SHEET_PX_PER_M)
    for i, (a, c) in SHEET_MARKERS.items():
        mk = cv2.aruco.generateImageMarker(d, i, m)
        u = int((a + A / 2) * SHEET_PX_PER_M) - m // 2
        v = int((Cw / 2 - c) * SHEET_PX_PER_M) - m // 2   # texture v goes to the right of the flow
        tex[v:v + m, u:u + m] = mk[..., None]
    return tex


def render_belt(cam: Camera, belt: Belt, travel: float, boxes: list[Box] = (),
                sheet_s: float | None = None, rng=None) -> np.ndarray:
    """Synthetic camera image of the belt at a given belt travel."""
    rng = rng or np.random.default_rng()
    w, h = cam.size
    img = np.full((h + 2 * PAD, w + 2 * PAD, 3), 38, np.uint8)
    proj = lambda P: cam.project(P, distort=False, pad=PAD)
    hw = belt.width / 2
    S = np.array([-2.5, 2.5])
    for side in (+1, -1):  # side rails
        rail = belt.point([S[0], S[1], S[1], S[0]], [side * hw, side * hw, side * (hw + 0.04), side * (hw + 0.04)], 0.02)
        _fill(img, proj(rail), (105, 108, 108))      # dark steel side guides
    _fill(img, proj(belt.point([S[0], S[1], S[1], S[0]], [hw, hw, -hw, -hw])), (78, 80, 80))
    if sheet_s is not None:
        A, Cw = SHEET_SIZE
        q = belt.point([sheet_s - A / 2, sheet_s + A / 2, sheet_s + A / 2, sheet_s - A / 2],
                       [Cw / 2, Cw / 2, -Cw / 2, -Cw / 2], 0.0005)
        _warp_texture(img, sheet_texture(), proj(q))
    for b in boxes:
        P = b.corners(belt, travel)
        bot, top = P[:4], P[4:]
        faces = [np.array([bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]]) for i in range(4)]
        faces.sort(key=lambda f: -np.linalg.norm(f.mean(0) - cam.C))
        for k, f in enumerate(faces):
            shade = 80 + 8 * k                 # sides are in shadow: darker than the lit top
            _fill(img, proj(f), (shade - 30, shade, shade + 25))
        _fill(img, proj(top), (120, 165, 200))
        # packing tape along the box's long axis
        mid = lambda a, c, f: a + (c - a) * f
        strip = np.array([mid(top[0], top[1], 0.4), mid(top[0], top[1], 0.6),
                          mid(top[3], top[2], 0.6), mid(top[3], top[2], 0.4)])
        _fill(img, proj(strip), (170, 195, 212))
    return _finish(cam, img, rng)


# checkerboard for camera (intrinsic) calibration
BOARD_INNER = (9, 6)       # inner corners across, down
BOARD_SQUARE = 0.030       # m
_BOARD_PX = 120            # texture px per square


def board_object_points() -> np.ndarray:
    cols, rows = BOARD_INNER
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * BOARD_SQUARE
    return objp


def render_checkerboard(cam: Camera, R_cb: np.ndarray, t_cb: np.ndarray, rng) -> np.ndarray:
    """Checkerboard held in front of the camera; R_cb, t_cb: board -> camera frame.
    Board origin = first inner corner."""
    cols, rows = BOARD_INNER
    nx, ny = cols + 1, rows + 1          # squares
    margin = 1                           # white border, in squares
    tex = np.full(((ny + 2 * margin) * _BOARD_PX, (nx + 2 * margin) * _BOARD_PX, 3), 240, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                y0, x0 = (j + margin) * _BOARD_PX, (i + margin) * _BOARD_PX
                tex[y0:y0 + _BOARD_PX, x0:x0 + _BOARD_PX] = 20
    sq = BOARD_SQUARE
    x0, y0 = -(1 + margin) * sq, -(1 + margin) * sq
    x1, y1 = x0 + (nx + 2 * margin) * sq, y0 + (ny + 2 * margin) * sq
    quad_b = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
    quad_c = (R_cb @ quad_b.T).T + t_cb
    px = quad_c[:, :2] / quad_c[:, 2:3] * [cam.K[0, 0], cam.K[1, 1]] + [cam.K[0, 2], cam.K[1, 2]] + PAD
    w, h = cam.size
    img = np.full((h + 2 * PAD, w + 2 * PAD, 3), 105, np.uint8)
    _warp_texture(img, tex, px)
    return _finish(cam, img, rng)
