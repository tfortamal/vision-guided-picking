"""Live run on the real webcam and the physical mock-up.

    python live.py --camera 0

Keys (with the video window focused):
    P   plan: print the move list with robot-frame targets (results/real/plan.txt)
    R   run the plan on the simulated robot, saved to media/real_run_sim.mp4
    V   start/stop recording the camera view to media/real_camera.mp4
    E   evaluate: read 100 frames without moving anything, write results/real/evaluation.md
    S   save a snapshot to results/real/
    Q   quit

For E, put the true layout in --truth, e.g.
    --truth "S1=BOX-03,S2=BOX-01,S3=,S4=BOX-02,..."   (empty after '=' means empty)
Without --truth, E reports consistency with the tracker's stable reading
instead of accuracy, and says so in the report.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from shelfsort.calibrate import Undistorter, load_camera_calibration
from shelfsort.capture import open_camera
from shelfsort.config import CONFIG_DIR, load_shelf, load_shelf_to_robot
from shelfsort.id_reader import EMPTY, UNREADABLE
from shelfsort.occupancy import OccupancyTracker
from shelfsort.pipeline import ShelfVision, draw_overlay
from shelfsort.planner import PlanError, plan_sort
from shelfsort.transforms import frame_from_three_points

OUT = Path("results/real")


def parse_truth(s: str | None):
    if not s:
        return None
    t = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        t[k.strip()] = v.strip() or None
    return t


def write_plan(cfg, T, occ, sim_for_coords=None):
    plan = plan_sort(occ, cfg.target_map)
    from shelfsort.sim_robot import GRIP_DEPTH  # constants only

    lines = [f"plan at {datetime.now():%Y-%m-%d %H:%M:%S}: {len(plan)} moves",
             f"missing: {plan.missing or 'none'}   unknown IDs: {plan.unknown or 'none'}"]
    for i, (b, s, d) in enumerate(plan.moves):
        line = f"{i + 1:2d}. {b}: {s} -> {d}"
        if sim_for_coords is not None:
            p0 = sim_for_coords.slot_front_center(s) + T[:3, 2] * GRIP_DEPTH
            p1 = sim_for_coords.slot_front_center(d) + T[:3, 2] * GRIP_DEPTH
            line += f"   pick {np.round(p0, 3).tolist()} m  place {np.round(p1, 3).tolist()} m (robot frame)"
        lines.append(line)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return plan


def run_sim(cfg, T, occ, plan, out="media/real_run_sim.mp4"):
    from shelfsort.sim_robot import ShelfSim

    sim = ShelfSim(cfg, T, 960, 540)
    sim.place_boxes(occ)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 540))

    def grab(s):
        vw.write(cv2.cvtColor(s.render(), cv2.COLOR_RGB2BGR))

    sim.on_frame = grab
    worst = 0.0
    for b, s, d in plan.moves:
        worst = max(worst, sim.execute_move(b, s, d).max_ik_error_mm)
        sim.go_home(18)
    vw.release()
    sim.close()
    print(f"simulated {len(plan)} moves, max IK error {worst:.2f} mm -> {out}")


def evaluate(cap, vis, cfg, truth, n=100):
    reads = {s.id: [] for s in cfg.slots}
    px, mm, times, skipped = [], [], [], 0
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        res = vis.process(frame)
        times.append(time.perf_counter() - t0)
        if res.pose is None:
            skipped += 1
            continue
        px.append(res.pose.reproj_px)
        mm.append(res.pose.reproj_mm)
        for s, r in res.readings.items():
            reads[s].append(None if r == EMPTY else r)
    if truth is None:
        ref = {s: max(set(v), key=v.count) if v else None for s, v in reads.items()}
        kind = "consistency with the most common reading (no --truth given: NOT accuracy)"
    else:
        ref = truth
        kind = "accuracy against --truth"
    rows, tot_ok, tot = [], 0, 0
    for s, v in reads.items():
        if not v:
            continue
        ok_n = sum(r == ref.get(s) for r in v)
        unread = sum(r == UNREADABLE for r in v)
        wrong = len(v) - ok_n - unread
        rows.append(f"| {s} | {ref.get(s) or 'empty'} | {100 * ok_n / len(v):.1f}% | {unread} | {wrong} |")
        tot_ok += ok_n
        tot += len(v)
    md = [
        f"# Real-camera evaluation ({datetime.now():%Y-%m-%d %H:%M})\n",
        f"Measure: {kind}. Frames: {n}, shelf not found in {skipped}.\n",
        f"Overall: **{100 * tot_ok / max(tot, 1):.1f}%** of slot readings correct.\n",
        "| Slot | Expected | Correct | Unreadable | Wrong |", "|---|---|---|---|---|", *rows,
        "",
        f"Calibration reprojection: {np.mean(px):.2f} px mean ({np.max(px):.2f} max), {np.mean(mm):.2f} mm mean ({np.max(mm):.2f} max)." if px else "No calibration (markers not found).",
        f"Processing time: {1000 * np.mean(times):.0f} ms per frame on this machine.",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "evaluation.md"
    p.write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--stable", type=int, default=5)
    a = ap.parse_args()

    cfg = load_shelf()
    T = frame_from_three_points(**load_shelf_to_robot())
    cap = open_camera(a.camera)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("could not read from the camera")
    und = None
    cal = load_camera_calibration(CONFIG_DIR / "camera_calibration.npz")
    if cal is not None:
        und = Undistorter(*cal, (frame.shape[1], frame.shape[0]))
        print("lens distortion correction: on")
    else:
        print("lens distortion correction: OFF (run calibrate_camera.py for better accuracy)")
    vis = ShelfVision(cfg, undistort=und)
    tracker = OccupancyTracker([s.id for s in cfg.slots], stable_frames=a.stable, unreadable_commit=60)
    truth = parse_truth(a.truth)
    recorder = None
    plan = None
    t_start = time.time()
    log: list[str] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = vis.process(frame)
        if res.pose is None:
            tracker.skip()
        else:
            for ev in tracker.update(res.readings, t=time.time() - t_start):
                log.append(str(ev))
                print(ev)
        shown = und(frame) if und is not None else frame
        view = draw_overlay(shown, cfg, res, tracker.occupancy)
        state = "READY: press P to plan" if tracker.ready() else f"waiting for stable reading: {tracker.needs_rescan()}"
        cv2.putText(view, state, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if tracker.ready() else (0, 165, 255), 2, cv2.LINE_AA)
        for i, line in enumerate(log[-5:]):
            cv2.putText(view, line, (12, 56 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if recorder is not None:
            recorder.write(view)
            cv2.circle(view, (view.shape[1] - 24, 24), 9, (0, 0, 255), -1)
        cv2.imshow("shelf sorting: live", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            OUT.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%H%M%S")
            cv2.imwrite(str(OUT / f"snap_{stamp}.png"), frame)
            cv2.imwrite(str(OUT / f"snap_{stamp}_overlay.png"), view)
            if res.rectified is not None:
                cv2.imwrite(str(OUT / f"snap_{stamp}_rectified.png"), res.rectified)
            print("saved snapshot", stamp)
        elif k == ord("v"):
            if recorder is None:
                Path("media").mkdir(exist_ok=True)
                recorder = cv2.VideoWriter("media/real_camera.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (view.shape[1], view.shape[0]))
                print("recording media/real_camera.mp4")
            else:
                recorder.release()
                recorder = None
                print("recording stopped")
        elif k == ord("p"):
            if not tracker.ready():
                print("not ready: some slots are unreadable:", tracker.needs_rescan())
                continue
            try:
                from shelfsort.sim_robot import ShelfSim

                sim = ShelfSim(cfg, T, 64, 36)
                plan = write_plan(cfg, T, tracker.occupancy, sim)
                sim.close()
            except PlanError as e:
                print("cannot plan:", e)
        elif k == ord("r"):
            if plan is None:
                print("press P first")
                continue
            run_sim(cfg, T, tracker.occupancy, plan)
        elif k == ord("e"):
            print("evaluating on 100 frames: do not touch the shelf...")
            evaluate(cap, vis, cfg, truth)
    if recorder is not None:
        recorder.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
