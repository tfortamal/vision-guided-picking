"""Load the shelf layout and the shelf-to-robot calibration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


@dataclass(frozen=True)
class Slot:
    id: str
    x: float
    y: float
    w: float
    h: float
    target: str | None

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def corners(self) -> np.ndarray:
        """4x2 corners in shelf mm: TL, TR, BR, BL."""
        return np.array(
            [
                [self.x, self.y],
                [self.x + self.w, self.y],
                [self.x + self.w, self.y + self.h],
                [self.x, self.y + self.h],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ShelfConfig:
    width_mm: float
    height_mm: float
    slot_depth_mm: float
    marker_dict: str
    marker_size_mm: float
    marker_positions: dict[int, tuple[float, float]]
    slots: list[Slot]
    label_w_mm: float
    label_h_mm: float
    code_mm: float

    def slot(self, slot_id: str) -> Slot:
        for s in self.slots:
            if s.id == slot_id:
                return s
        raise KeyError(slot_id)

    @property
    def target_map(self) -> dict[str, str]:
        """box_id -> target slot_id."""
        return {s.target: s.id for s in self.slots if s.target}

    @property
    def box_ids(self) -> list[str]:
        return [s.target for s in self.slots if s.target]

    def marker_corners_mm(self, marker_id: int) -> np.ndarray:
        """4x2 marker corners in shelf mm, in ArUco order: TL, TR, BR, BL."""
        x, y = self.marker_positions[marker_id]
        m = self.marker_size_mm
        return np.array([[x, y], [x + m, y], [x + m, y + m], [x, y + m]], dtype=np.float64)


def load_shelf(path: str | Path | None = None) -> ShelfConfig:
    path = Path(path) if path else CONFIG_DIR / "slots.yaml"
    d = yaml.safe_load(Path(path).read_text())
    slots = [
        Slot(id=s["id"], x=float(s["x"]), y=float(s["y"]), w=float(s["w"]), h=float(s["h"]), target=s.get("target"))
        for s in d["slots"]
    ]
    ids = [s.id for s in slots]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate slot ids in slots.yaml")
    targets = [s.target for s in slots if s.target]
    if len(set(targets)) != len(targets):
        raise ValueError("a box id is the target of more than one slot")
    return ShelfConfig(
        width_mm=float(d["shelf"]["width_mm"]),
        height_mm=float(d["shelf"]["height_mm"]),
        slot_depth_mm=float(d["shelf"]["slot_depth_mm"]),
        marker_dict=d["markers"]["dictionary"],
        marker_size_mm=float(d["markers"]["size_mm"]),
        marker_positions={int(k): (float(v[0]), float(v[1])) for k, v in d["markers"]["positions"].items()},
        slots=slots,
        label_w_mm=float(d["label"]["width_mm"]),
        label_h_mm=float(d["label"]["height_mm"]),
        code_mm=float(d["label"]["code_mm"]),
    )


def load_shelf_to_robot(path: str | Path | None = None) -> dict[str, np.ndarray]:
    path = Path(path) if path else CONFIG_DIR / "shelf_to_robot.yaml"
    d = yaml.safe_load(Path(path).read_text())
    return {k: np.asarray(d[k], dtype=np.float64) for k in ("origin", "x_point", "y_point")}
