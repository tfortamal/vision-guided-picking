"""End-to-end demo: camera -> occupancy -> plan -> simulated robot -> verify.

    python run_demo.py                  # synthetic camera (default)
    python run_demo.py --seed 4 --out media/demo.mp4

The camera panel is a synthetic wall-camera image (see shelfsort/synth.py);
everything after it (marker calibration, slot reading, the stable-N-frames
tracker, the planner, the shelf-to-robot transform and the robot) is the
same code that runs on the real webcam in live.py.

After every robot move the vision pipeline re-reads the shelf and the move
is only marked done when the tracker confirms the box in its new slot.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from shelfsort.config import load_shelf, load_shelf_to_robot
from shelfsort.id_reader import EMPTY, UNREADABLE
from shelfsort.occupancy import OccupancyTracker
from shelfsort.pipeline import ShelfVision, draw_overlay
from shelfsort.planner import is_sorted, plan_sort
from shelfsort.sim_robot import ShelfSim
from shelfsort.synth import CAM_H, CAM_W, random_camera_homography, random_occupancy, render_frame
from shelfsort.transforms import apply_homography, frame_from_three_points, robot_to_shelf_mm

FPS = 25
W, H = 1280, 720
PANEL_W, PANEL_H = 640, 360
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, txt, org, scale=0.5, col=(230, 230, 230), th=1):
    cv2.putText(img, txt, org, FONT, scale, col, th, cv2.LINE_AA)


class Demo:
    def __init__(self, seed: int, out: Path):
        self.cfg = load_shelf()
        self.T = frame_from_three_points(**load_shelf_to_robot())
        self.rng = np.random.default_rng(seed)
        self.H_cam = random_camera_homography(self.cfg, self.rng, fill=0.80)
        self.vision = ShelfVision(self.cfg)
        self.tracker = OccupancyTracker([s.id for s in self.cfg.slots], stable_frames=4, unreadable_commit=125)
        self.truth = random_occupancy(self.cfg, self.rng)
        while is_sorted(self.truth, self.cfg.target_map):
            self.truth = random_occupancy(self.cfg, self.rng)
        self.sim = ShelfSim(self.cfg, self.T, PANEL_W, PANEL_H)
        self.sim.place_boxes(self.truth)
        self.writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        self.plan = None
        self.current_move = -1
        self.done_moves: list[int] = []
        self.log: list[str] = []
        self.title = ""
        self.hand_frames: set[int] = set()
        self.n = 0
        self.held_src: str | None = None
        self.stats = {"frames": 0, "skipped": 0, "ik_mm": 0.0, "verified": 0}

    # -- camera ----------------------------------------------------------
    def world_occupancy(self) -> dict:
        """What the camera should see: each box's slot from its actual position
        in the simulator (a box in the gripper is in no slot)."""
        occ = {s.id: None for s in self.cfg.slots}
        for b, pos in self.sim.box_positions().items():
            if b == self.sim.held:
                continue
            x, y, z = robot_to_shelf_mm(self.T, pos[None])[0]
            for s in self.cfg.slots:
                if z > 0 and s.x <= x <= s.x + s.w and s.y <= y <= s.y + s.h:
                    occ[s.id] = b
        return occ

    def camera_frame(self, occlude_pt_mm=None, hand=False):
        occ = self.world_occupancy()
        f = render_frame(self.cfg, occ, self.rng, H=self.H_cam, occlude=hand)
        img = f.image
        if occlude_pt_mm is not None:  # the robot arm reaching into the view
            tip = apply_homography(self.H_cam, np.array([occlude_pt_mm[:2]]))[0]
            base = np.array([CAM_W * 0.15, CAM_H + 60])
            d = tip - base
            d /= np.linalg.norm(d) + 1e-9
            nrm = np.array([-d[1], d[0]])
            poly = np.array([base + nrm * 70, tip + nrm * 38, tip + d * 20, tip - nrm * 38, base - nrm * 70], np.int32)
            cv2.fillPoly(img, [poly], (205, 205, 210))
            cv2.polylines(img, [poly], True, (120, 120, 125), 2, cv2.LINE_AA)
        return img

    def arm_point_mm(self):
        pos, _ = self.sim.ee_pose()
        q = robot_to_shelf_mm(self.T, pos[None])[0]
        return q if q[2] > -200 else None  # only when the gripper is near the shelf face

    # -- one video frame ---------------------------------------------------
    def step(self, hand=False, sim_frame=None):
        cam = self.camera_frame(self.arm_point_mm(), hand)
        res = self.vision.process(cam)
        self.stats["frames"] += 1
        if res.pose is None:
            self.tracker.skip()
            self.stats["skipped"] += 1
        else:
            for ev in self.tracker.update(res.readings, t=self.n / FPS):
                self.log.append(str(ev))
        overlay = draw_overlay(cam, self.cfg, res, self.tracker.occupancy)
        sim_img = cv2.cvtColor(sim_frame if sim_frame is not None else self.sim.render(), cv2.COLOR_RGB2BGR)
        self.label_sim(sim_img)
        self.writer.write(self.compose(overlay, sim_img))
        self.n += 1

    def label_sim(self, img):
        for b, pos in self.sim.box_positions().items():
            px = self.sim.project(pos + np.array([-0.045, 0, 0.0]))
            if px:
                put(img, b[-2:], (px[0] - 8, px[1] + 4), 0.38, (255, 255, 255), 2)
                put(img, b[-2:], (px[0] - 8, px[1] + 4), 0.38, (20, 20, 20), 1)

    def compose(self, cam, sim_img):
        canvas = np.full((H, W, 3), 28, np.uint8)
        canvas[:PANEL_H, :PANEL_W] = cv2.resize(cam, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        canvas[:PANEL_H, PANEL_W:] = sim_img
        put(canvas, "WALL CAMERA (synthetic) + vision overlay", (10, 20), 0.5, (255, 255, 255), 2)
        put(canvas, "ROBOT CELL: ABB IRB 120 (PyBullet, robot frame)", (PANEL_W + 10, 20), 0.5, (40, 40, 40), 2)
        y0 = PANEL_H
        put(canvas, self.title, (16, y0 + 32), 0.75, (255, 255, 255), 2)

        # occupancy grid (tracker state)
        put(canvas, "Occupancy (tracker, stable 4 frames)", (16, y0 + 66), 0.5, (180, 180, 180))
        gx, gy, cw, ch = 16, y0 + 78, 120, 70
        for i, s in enumerate(self.cfg.slots):
            r, c = divmod(i, 3)
            x, y = gx + c * (cw + 6), gy + r * (ch + 6)
            v = self.tracker.occupancy[s.id]
            if v is None:
                col, txt = (70, 70, 70), "empty"
            elif v == UNREADABLE:
                col, txt = (0, 140, 255), "?"
            elif v == s.target:
                col, txt = (40, 150, 40), v
            else:
                col, txt = (40, 40, 190), v
            cv2.rectangle(canvas, (x, y), (x + cw, y + ch), col, -1)
            put(canvas, s.id, (x + 6, y + 18), 0.45, (230, 230, 230))
            put(canvas, txt, (x + 6, y + 48), 0.55, (255, 255, 255), 2)
            tgt = s.target or "buffer"
            put(canvas, f"wants {tgt}", (x + 6, y + 64), 0.35, (220, 220, 220))

        # plan
        px = 410
        put(canvas, "Plan (minimum moves)", (px, y0 + 66), 0.5, (180, 180, 180))
        if self.plan is not None:
            for i, (b, s, d) in enumerate(self.plan.moves[:12]):
                col = (120, 120, 120)
                mark = "  "
                if i in self.done_moves:
                    col, mark = (90, 200, 90), "ok"
                elif i == self.current_move:
                    col, mark = (0, 220, 255), ">>"
                put(canvas, f"{mark} {i + 1:2d}. {b}  {s} -> {d}", (px, y0 + 92 + i * 21), 0.5, col, 1 if col == (120, 120, 120) else 2)
        else:
            put(canvas, "waiting for a confident reading of every slot", (px, y0 + 92), 0.45, (150, 150, 150))

        # log
        lx = 790
        put(canvas, "Event log", (lx, y0 + 66), 0.5, (180, 180, 180))
        for i, line in enumerate(self.log[-11:]):
            put(canvas, line[:58], (lx, y0 + 92 + i * 21), 0.42, (210, 210, 210))
        return canvas

    # -- story -------------------------------------------------------------
    def run(self):
        t0 = time.time()
        self.title = "1. Read the shelf: ArUco calibration + QR per slot"
        self.log.append("camera calibrated to shelf from 4 ArUco markers")
        for i in range(70):
            hand = 30 <= i < 46  # a person reaches in front of the shelf
            if i == 30:
                self.log.append("hand in view: readings ignored until stable")
            self.step(hand=hand)
        assert self.tracker.ready(), "tracker not ready"
        occ = self.tracker.occupancy
        if occ != self.truth:
            raise SystemExit(f"vision disagrees with ground truth: {occ} vs {self.truth}")
        self.log.append("occupancy confirmed for all 9 slots")

        self.plan = plan_sort(occ, self.cfg.target_map)
        self.title = f"2. Plan: {len(self.plan)} moves (one empty buffer slot, follow cycles)"
        self.log.append(f"plan: {len(self.plan)} moves")
        img = self.sim.render()
        for _ in range(45):
            self.step(sim_frame=img)

        self.sim.on_frame = lambda s: self.step()
        for i, (b, s, d) in enumerate(self.plan.moves):
            self.current_move = i
            self.title = f"3. Robot move {i + 1}/{len(self.plan)}: {b}  {s} -> {d}"
            self.held_src = s
            rep = self.sim.execute_move(b, s, d)
            self.stats["ik_mm"] = max(self.stats["ik_mm"], rep.max_ik_error_mm)
            self.truth[s], self.truth[d] = None, b
            self.held_src = None
            self.sim.go_home(18)  # park clear of the camera's view, then re-scan
            self.sim.on_frame = None
            img = self.sim.render()
            # verify with vision before the next move
            for _ in range(20):
                self.step(sim_frame=img)
                if self.tracker.occupancy.get(d) == b and self.tracker.occupancy.get(s) is None:
                    break
            ok = self.tracker.occupancy.get(d) == b
            if not ok:
                raise SystemExit(f"move {i + 1} not confirmed by vision")
            self.stats["verified"] += 1
            self.done_moves.append(i)
            self.log.append(f"move {i + 1} verified by camera: {b} in {d}")
            self.sim.on_frame = lambda s: self.step()
        self.sim.on_frame = None
        self.current_move = -1
        sorted_ok = is_sorted(self.tracker.occupancy, self.cfg.target_map)
        self.title = "4. Sorted and verified by the camera" if sorted_ok else "4. NOT sorted"
        self.log.append(f"done: sorted={sorted_ok}, max IK error {self.stats['ik_mm']:.2f} mm")
        img = self.sim.render()
        for _ in range(60):
            self.step(sim_frame=img)
        self.writer.release()
        self.sim.close()
        self.stats["seconds_to_render"] = round(time.time() - t0, 1)
        self.stats["video_seconds"] = round(self.n / FPS, 1)
        return sorted_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", default="media/demo_raw.mp4")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = Demo(a.seed, out)
    ok = d.run()
    log = Path("results/demo_log.txt")
    log.parent.mkdir(exist_ok=True)
    lines = [f"seed {a.seed}", f"plan ({len(d.plan)} moves):"] + [f"  {i + 1}. {b} {s} -> {t}" for i, (b, s, t) in enumerate(d.plan.moves)]
    lines += ["events:"] + [f"  {l}" for l in d.log] + [f"stats: {d.stats}", f"sorted: {ok}"]
    log.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
