"""Evaluation on synthetic frames (section 6 of the project plan).

    python evaluate.py            # writes results/evaluation.md and results/evaluation.json

Every number is measured, with fixed seeds so it can be reproduced. These
are SYNTHETIC results: they test the software, not the real camera. The
same metrics are re-measured on the real mock-up with live.py --evaluate.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from shelfsort.config import load_shelf
from shelfsort.id_reader import EMPTY, UNREADABLE
from shelfsort.occupancy import OccupancyTracker
from shelfsort.pipeline import ShelfVision
from shelfsort.planner import is_sorted, lower_bound_moves, plan_sort
from shelfsort.synth import random_camera_homography, random_occupancy, render_frame
from shelfsort.transforms import apply_homography

CFG = load_shelf()
VIS = ShelfVision(CFG)


def read_rate(n_frames=100, hard=False, seed=0, kind="qr", code_mm=None, H=None):
    """Per-slot correct-read rate over n_frames (each frame: new shuffle, lighting, noise)."""
    rng = np.random.default_rng(seed)
    per_slot = {s.id: [0, 0] for s in CFG.slots}
    wrong_id = 0
    false_empty = 0
    times = []
    for _ in range(n_frames):
        occ = random_occupancy(CFG, rng)
        f = render_frame(CFG, occ, rng, H=H, hard=hard, kind=kind, code_mm=code_mm)
        t0 = time.perf_counter()
        res = VIS.process(f.image)
        times.append(time.perf_counter() - t0)
        for s, b in occ.items():
            if b is None:
                continue
            r = res.readings.get(s, UNREADABLE)
            per_slot[s][1] += 1
            per_slot[s][0] += r == b
            wrong_id += r not in (b, UNREADABLE, EMPTY)
            false_empty += r == EMPTY
    total_ok = sum(v[0] for v in per_slot.values())
    total = sum(v[1] for v in per_slot.values())
    return {
        "rate": total_ok / total,
        "per_slot": {k: v[0] / v[1] for k, v in per_slot.items() if v[1]},
        "wrong_id": wrong_id,
        "false_empty": false_empty,
        "reads": total,
        "ms_per_frame": 1000 * float(np.mean(times)),
    }


def occupancy_accuracy(n_shuffles=10, frames_per=40, seed=1):
    """Run the stable-N tracker over a stream with lighting changes and a hand
    passing in front; compare the committed table with ground truth."""
    rng = np.random.default_rng(seed)
    results = []
    for k in range(n_shuffles):
        H = random_camera_homography(CFG, rng)
        occ = random_occupancy(CFG, rng)
        tr = OccupancyTracker([s.id for s in CFG.slots], stable_frames=5)
        for i in range(frames_per):
            hand = 10 <= i < 22
            f = render_frame(CFG, occ, rng, H=H, hard=(i % 3 == 0), occlude=hand)
            res = VIS.process(f.image)
            if res.pose is None:
                tr.skip()
            else:
                tr.update(res.readings)
        committed = tr.occupancy
        correct = sum(committed[s] == occ[s] for s in occ)
        results.append({"shuffle": k, "correct_slots": correct, "of": len(occ), "ready": tr.ready(), "skipped_frames": tr.frames_skipped})
    return results


def calibration_error(n=100, seed=2, hard=False):
    rng = np.random.default_rng(seed)
    px, mm, slot_err_mm = [], [], []
    centres = np.array([s.center for s in CFG.slots])
    for _ in range(n):
        f = render_frame(CFG, random_occupancy(CFG, rng), rng, hard=hard)
        res = VIS.process(f.image)
        if res.pose is None:
            continue
        px.append(res.pose.reproj_px)
        mm.append(res.pose.reproj_mm)
        # true error of slot centres: true image position -> estimated shelf mm
        img_true = apply_homography(f.H_shelf_to_img, centres)
        est_mm = apply_homography(res.pose.H_img_to_shelf, img_true)
        slot_err_mm.append(np.max(np.linalg.norm(est_mm - centres, axis=1)))
    return {
        "frames": len(px),
        "reproj_px_mean": float(np.mean(px)), "reproj_px_max": float(np.max(px)),
        "reproj_mm_mean": float(np.mean(mm)), "reproj_mm_max": float(np.max(mm)),
        "slot_centre_err_mm_mean": float(np.mean(slot_err_mm)), "slot_centre_err_mm_max": float(np.max(slot_err_mm)),
    }


def bfs_min(occ, target):
    slots = sorted(occ)
    start = tuple(occ[s] for s in slots)
    def done(st):
        return all(b is None or b not in target or target[b] == s for s, b in zip(slots, st))
    q, seen = deque([(start, 0)]), {start}
    while q:
        st, d = q.popleft()
        if done(st):
            return d
        empties = [i for i, b in enumerate(st) if b is None]
        for i, b in enumerate(st):
            if b is None:
                continue
            for j in empties:
                n = list(st); n[i], n[j] = None, b; n = tuple(n)
                if n not in seen:
                    seen.add(n); q.append((n, d + 1))


def planner_moves(n=10, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        occ = random_occupancy(CFG, rng)
        p = plan_sort(occ, CFG.target_map)
        assert is_sorted(p.final, CFG.target_map)
        rows.append({
            "shuffle": k,
            "misplaced": sum(1 for s, b in occ.items() if b and CFG.target_map[b] != s),
            "moves": len(p),
            "formula_min": lower_bound_moves(occ, CFG.target_map),
            "bfs_min": bfs_min(occ, CFG.target_map),
        })
    return rows


def smallest_label(seed=4, n_frames=40):
    """Shrink the code on the label until reading fails, at a fixed camera view.
    Also report the camera's pixels per QR module / per EAN bar."""
    rng = np.random.default_rng(seed)
    H = random_camera_homography(CFG, rng, fill=0.80)
    # camera scale at the shelf: pixels per mm, from the homography near the centre
    c = np.array([[CFG.width_mm / 2, CFG.height_mm / 2], [CFG.width_mm / 2 + 10, CFG.height_mm / 2]])
    px_per_mm = float(np.linalg.norm(np.diff(apply_homography(H, c), axis=0)) / 10)
    qr_rows = []
    for mm in (50, 40, 30, 25, 20, 15):
        r = read_rate(n_frames, seed=seed + mm, code_mm=mm, H=H)
        qr_rows.append({"code_mm": mm, "px_per_module": px_per_mm * mm / 25, "rate": r["rate"], "wrong_id": r["wrong_id"]})
    ean_rows = []
    for mm in (50, 76):
        r = read_rate(n_frames // 2, seed=seed + mm, code_mm=mm, kind="ean13", H=H)
        ean_rows.append({"code_mm": mm, "px_per_bar": px_per_mm * mm / 113, "rate": r["rate"], "wrong_id": r["wrong_id"]})
    return {"camera_px_per_mm": px_per_mm, "qr": qr_rows, "ean13": ean_rows}


def main():
    t0 = time.time()
    out = {}
    print("read rate (normal)...")
    out["read_normal"] = read_rate(100, hard=False, seed=10)
    print("read rate (hard)...")
    out["read_hard"] = read_rate(100, hard=True, seed=11)
    print("occupancy accuracy...")
    out["occupancy"] = occupancy_accuracy()
    print("calibration...")
    out["calibration"] = calibration_error()
    out["calibration_hard"] = calibration_error(hard=True, seed=5)
    print("planner (with brute-force check)...")
    out["planner"] = planner_moves()
    print("smallest label...")
    out["smallest_label"] = smallest_label()
    out["seconds"] = round(time.time() - t0, 1)
    Path("results").mkdir(exist_ok=True)
    Path("results/evaluation.json").write_text(json.dumps(out, indent=2))
    Path("results/evaluation.md").write_text(to_markdown(out))
    print(to_markdown(out))


def pct(x):
    return f"{100 * x:.1f}%"


def to_markdown(o):
    rn, rh = o["read_normal"], o["read_hard"]
    occ = o["occupancy"]
    c, ch = o["calibration"], o["calibration_hard"]
    L = []
    L.append("# Evaluation (synthetic frames)\n")
    L.append("Measured by `python evaluate.py` with fixed seeds. These numbers test the **software** on synthetic wall-camera frames (1280x720, random perspective, lighting, blur, noise, JPEG, hand occlusion). They are not real-camera results; the real mock-up is measured separately (see `docs/real-run-guide.md`).\n")
    L.append("## 1. ID read rate (QR, 50 mm, per single frame, no temporal filtering)\n")
    L.append("| Conditions | Correct reads | Wrong ID | Box read as empty | Frames | Time per frame |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| Normal | {pct(rn['rate'])} ({rn['reads']} labels) | {rn['wrong_id']} | {rn['false_empty']} | 100 | {rn['ms_per_frame']:.0f} ms |")
    L.append(f"| Harsh (dim/bright, blur up to 1.6 px, heavy noise, JPEG 55) | {pct(rh['rate'])} ({rh['reads']} labels) | {rh['wrong_id']} | {rh['false_empty']} | 100 | {rh['ms_per_frame']:.0f} ms |")
    L.append("\nA failed read comes back as UNREADABLE (never as a wrong ID or as empty), so the tracker waits instead of acting on it.\n")
    L.append("Per-slot rate, harsh: " + ", ".join(f"{k} {pct(v)}" for k, v in rh["per_slot"].items()) + "\n")
    L.append("## 2. Occupancy table accuracy (stable-5-frames tracker, 40 frames per shuffle, hand in view for 12 frames, every third frame harsh)\n")
    tot = sum(r["correct_slots"] for r in occ)
    of = sum(r["of"] for r in occ)
    L.append(f"**{tot}/{of} slots correct across {len(occ)} shuffles ({pct(tot / of)})**; all shuffles ready to plan: {all(r['ready'] for r in occ)}.\n")
    L.append("## 3. Calibration error (ArUco, 16 corners)\n")
    L.append("| Conditions | Reprojection (px) mean / max | Reprojection on shelf (mm) mean / max | True slot-centre error (mm) mean / max |")
    L.append("|---|---|---|---|")
    L.append(f"| Normal | {c['reproj_px_mean']:.2f} / {c['reproj_px_max']:.2f} | {c['reproj_mm_mean']:.2f} / {c['reproj_mm_max']:.2f} | {c['slot_centre_err_mm_mean']:.2f} / {c['slot_centre_err_mm_max']:.2f} |")
    L.append(f"| Harsh | {ch['reproj_px_mean']:.2f} / {ch['reproj_px_max']:.2f} | {ch['reproj_mm_mean']:.2f} / {ch['reproj_mm_max']:.2f} | {ch['slot_centre_err_mm_mean']:.2f} / {ch['slot_centre_err_mm_max']:.2f} |")
    L.append("\nThe true slot-centre error is only measurable on synthetic frames (ground truth known). Synthetic frames have no lens distortion; on the webcam, run `calibrate_camera.py` first.\n")
    L.append("## 4. Moves per sort vs the minimum (8 boxes, 9 slots)\n")
    L.append("| Shuffle | Misplaced boxes | Planner moves | Formula minimum | Brute-force minimum |")
    L.append("|---|---|---|---|---|")
    for r in o["planner"]:
        L.append(f"| {r['shuffle']} | {r['misplaced']} | {r['moves']} | {r['formula_min']} | {r['bfs_min']} |")
    eq = all(r["moves"] == r["bfs_min"] for r in o["planner"])
    L.append(f"\nPlanner equals the brute-force minimum on every shuffle: **{eq}** (also checked on all 120 shuffles of a 5-slot shelf and 300 random cases with missing/unknown boxes in `tests/test_planner.py`).\n")
    sl = o["smallest_label"]
    L.append("## 5. Smallest readable label (fixed camera view, 40 frames per size)\n")
    L.append(f"Camera scale at the shelf: **{sl['camera_px_per_mm']:.2f} px/mm** (1280x720 camera, shelf filling 80% of the image height).\n")
    L.append("| QR edge (mm) | Pixels per module | Read rate | Wrong ID |")
    L.append("|---|---|---|---|")
    for r in sl["qr"]:
        L.append(f"| {r['code_mm']} | {r['px_per_module']:.2f} | {pct(r['rate'])} | {r['wrong_id']} |")
    L.append("\n| EAN-13 width (mm) | Pixels per bar | Read rate | Wrong ID |")
    L.append("|---|---|---|---|")
    for r in sl["ean13"]:
        L.append(f"| {r['code_mm']} | {r['px_per_bar']:.2f} | {pct(r['rate'])} | {r['wrong_id']} |")
    L.append("\nOn a clean image the OpenCV EAN-13 reader needed about 1.3 px per bar; a QR code packs the same ID into 21 modules instead of 95 bars, so it survives a wall camera's low resolution far better. Code 128 was dropped because OpenCV's barcode reader does not support it.\n")
    L.append(f"_Total evaluation time: {o['seconds']} s._\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
