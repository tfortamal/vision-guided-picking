"""Conveyor picking: calibrate the cell, then track boxes from the camera to the robot.

    python conveyor_demo.py            # writes results/conveyor_results.md/.json and media/conveyor/*.png

A simulated cell (belt, encoder, camera, boxes) is the ground truth. The
calibration and vision code only see what a real cell would give them: camera
images, encoder counts, and points touched by the robot's tool with teaching
error. Every number in the results is measured against the ground truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from conveyor.calibration import (ConveyorCal, belt_shift, calibrate_camera_to_robot, calibrate_conveyor,
                                  calibrate_intrinsics)
from conveyor.camera import Camera, look_at
from conveyor.scene import SHEET_MARKERS, SKUS, Belt, BeltMotion, Box, render_belt
from conveyor.tracking import detect_boxes, handover_message, track

ROOT = Path(__file__).parent
SEED = 7

# ---- the "real" cell (ground truth, unknown to the calibration and vision code)
BELT_ANGLE_DEG = 1.0            # belt is not exactly square to the robot
MM_PER_COUNT_TRUE = 0.0503      # real scale (roller wear, belt stretch)
MM_PER_COUNT_DATASHEET = 0.0500 # what the encoder and roller datasheets suggest
TEACH_SIGMA_MM = 0.25           # error of touching a point with the robot's tool
CAMERA_S = -0.70                # camera looks at this belt position (m upstream of the pick line)
V_NOMINAL = 0.30                # m/s
LATENCY_S = (0.04, 0.08)        # image arrival delay at the vision PC (software timestamps only)


def true_cell():
    d = np.array([np.sin(np.radians(BELT_ANGLE_DEG)), -np.cos(np.radians(BELT_ANGLE_DEG)), 0.0])
    belt = Belt(np.array([0.50, 0.0, 0.05]), d)
    look = belt.point(CAMERA_S)
    C = look + np.array([0.06, 0.0, 0.90])                     # on a stand, slightly to one side
    K = np.array([[1000.0, 0, 644.0], [0, 1000.0, 357.0], [0, 0, 1]])
    dist = np.array([-0.18, 0.06, 0.0004, -0.0003, 0.0])
    cam = Camera(K, dist, (1280, 720), look_at(C, look, d), C)
    return belt, cam


def counts(travel_m: float) -> int:
    return int(np.floor(travel_m * 1000.0 / MM_PER_COUNT_TRUE))


def touch(p: np.ndarray, rng) -> np.ndarray:
    return p + rng.normal(0, TEACH_SIGMA_MM / 1000.0, 3)


def stats(errs_mm):
    e = np.asarray(errs_mm)
    return {"mean": float(e.mean()), "p95": float(np.percentile(e, 95)), "max": float(e.max())}


def rot_angle_deg(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    rng = np.random.default_rng(SEED)
    belt, cam_true = true_cell()
    out_media = ROOT / "media" / "conveyor"
    out_media.mkdir(parents=True, exist_ok=True)
    R = {}

    # ---- 1. camera calibration
    intr = calibrate_intrinsics(cam_true, views=25, rng=rng)
    R["camera_calibration"] = {
        "views": intr.views, "rms_px": intr.rms_px,
        "focal_error_pct": float(abs(intr.K[0, 0] - cam_true.K[0, 0]) / cam_true.K[0, 0] * 100),
        "centre_error_px": float(np.linalg.norm(intr.K[:2, 2] - cam_true.K[:2, 2])),
    }
    cv2.imwrite(str(out_media / "1_checkerboard.png"), intr.example)

    # ---- 2. conveyor calibration: one belt mark touched upstream and downstream, 5 marks
    cals = []
    for k in range(5):
        lat, s_start, run = rng.uniform(-0.12, 0.12), -0.30, 0.60
        e0 = counts(10.0 * k)                                  # wherever the encoder happens to be
        p_up = touch(belt.point(s_start, lat), rng)
        p_dn = touch(belt.point(s_start + run, lat), rng)
        cals.append(calibrate_conveyor(p_up, e0, p_dn, e0 + counts(run)))
    d_avg = np.mean([c.direction for c in cals], axis=0)
    conv = ConveyorCal(d_avg / np.linalg.norm(d_avg), float(np.mean([c.mm_per_count for c in cals])),
                       float(np.mean([c.z_belt for c in cals])))
    R["conveyor_calibration"] = {
        "marks": len(cals),
        "mm_per_count": conv.mm_per_count, "mm_per_count_true": MM_PER_COUNT_TRUE,
        "scale_error_pct": float(abs(conv.mm_per_count - MM_PER_COUNT_TRUE) / MM_PER_COUNT_TRUE * 100),
        "datasheet_scale_error_pct": float(abs(MM_PER_COUNT_DATASHEET - MM_PER_COUNT_TRUE) / MM_PER_COUNT_TRUE * 100),
        "direction_error_deg": float(np.degrees(np.arccos(np.clip(conv.direction @ belt.direction, -1, 1)))),
        "belt_height_error_mm": float(abs(conv.z_belt - belt.p0[2]) * 1000),
    }

    # ---- 3. camera-to-robot calibration: sheet imaged under the camera, carried into reach, touched
    e_img = counts(3.0)
    sheet_img = render_belt(cam_true, belt, 0.0, sheet_s=CAMERA_S, rng=rng)
    jog = -CAMERA_S                                            # belt moves the sheet to the pick line
    e_touch = e_img + counts(jog)
    touched = {i: touch(belt.point(CAMERA_S + jog + a, c, 0.0005), rng) for i, (a, c) in SHEET_MARKERS.items()}
    ext = calibrate_camera_to_robot(sheet_img, e_img, touched, e_touch, intr, conv, cam_true.size)
    cam = ext.camera
    R["camera_to_robot_calibration"] = {
        "markers": ext.markers, "rms_px": ext.rms_px,
        "camera_position_error_mm": float(np.linalg.norm(cam.C - cam_true.C) * 1000),
        "camera_rotation_error_deg": rot_angle_deg(cam.R_rc, cam_true.R_rc),
    }
    vis = sheet_img.copy()
    for i, p in ext.image_px.items():
        q = cam.project((touched[i] - belt_shift(conv, e_touch - e_img))[None])[0]
        cv2.circle(vis, tuple(np.round(p).astype(int)), 9, (0, 200, 0), 2)
        cv2.drawMarker(vis, tuple(np.round(q).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.imwrite(str(out_media / "2_calibration_sheet.png"), vis)

    # ---- 4. runtime: boxes on a moving belt with speed drift and two stops
    n = 150
    gaps = rng.uniform(0.30, 0.50, n)
    s0 = CAMERA_S - 0.05 - np.cumsum(gaps)
    skus = rng.choice(list(SKUS), n)
    boxes = []
    for i in range(n):
        yaw = float(np.radians(rng.uniform(-45, 45)))
        lat_max = Box.max_lateral(str(skus[i]), yaw, belt.width)
        boxes.append(Box(f"BOX-{i:03d}", str(skus[i]), float(s0[i]), float(rng.uniform(-lat_max, lat_max)), yaw))
    duration = (-s0.min() + 0.5) / (V_NOMINAL * 0.85) + 10
    motion = BeltMotion(duration, MM_PER_COUNT_TRUE, V_NOMINAL, stops=((60.0, 61.5), (140.0, 143.0)), seed=SEED)

    rows = {k: [] for k in ["static", "time", "enc_datasheet", "enc_no_height", "enc"]}
    ang_err, z_err, sku_ok, found, example = [], [], 0, 0, None
    belt_rz = np.degrees(np.arctan2(belt.direction[1], belt.direction[0]))
    for b in boxes:
        trig = CAMERA_S + rng.uniform(-0.03, 0.03)               # photo-eye position tolerance
        t_cap = float(motion.time_at_travel(trig - b.s0))
        trav = float(motion.travel_at(t_cap))
        enc_latch = int(motion.encoder(t_cap))                   # latched in hardware at exposure
        t_stamp = t_cap + rng.uniform(*LATENCY_S)                # when the PC receives the image
        near = [o for o in boxes if abs(o.s0 + trav - CAMERA_S) < 0.9]
        img = render_belt(cam_true, belt, trav, near, rng=rng)
        dets = detect_boxes(img, cam, conv.z_belt)
        dets_flat = detect_boxes(img, cam, conv.z_belt, use_height=False)
        if not dets:
            continue
        truth_now = b.centre(belt, trav)
        k = int(np.argmin([np.linalg.norm(d.centre[:2] - truth_now[:2]) for d in dets]))
        det, det_flat = dets[k], dets_flat[k]
        if np.linalg.norm(det.centre[:2] - truth_now[:2]) > 0.05:
            continue
        found += 1
        sku_ok += det.sku == b.sku

        t_pick = float(motion.time_at_travel(-b.s0))              # box reaches the pick line
        truth = b.centre(belt, float(motion.travel_at(t_pick)))
        enc_now = int(motion.encoder(t_pick))
        conv_ds = ConveyorCal(conv.direction, MM_PER_COUNT_DATASHEET, conv.z_belt)
        dt = t_pick - (t_stamp - np.mean(LATENCY_S))              # best a timestamp can do: average latency removed
        preds = {
            "static": det.centre,
            "time": det.centre + conv.direction * V_NOMINAL * dt,
            "enc_datasheet": track(det.centre, enc_latch, enc_now, conv_ds),
            "enc_no_height": track(det_flat.centre, enc_latch, enc_now, conv),
            "enc": track(det.centre, enc_latch, enc_now, conv),
        }
        for key, p in preds.items():
            rows[key].append(np.linalg.norm(p[:2] - truth[:2]) * 1000)
        z_err.append(abs(preds["enc"][2] - truth[2]) * 1000)
        rz_true = (belt_rz + np.degrees(b.yaw) + (90 if SKUS[b.sku][0] < SKUS[b.sku][1] else 0)) % 180
        da = abs(det.rz_deg - rz_true) % 180
        ang_err.append(min(da, 180 - da))
        if example is None and b.sku == "B" and abs(np.degrees(b.yaw)) > 15:
            example = (img, det, handover_message(b.name, det, enc_latch), enc_latch)

    labels = {
        "static": "Pick where the camera saw it (no tracking)",
        "time": "Timestamp x nominal speed (average latency removed)",
        "enc_datasheet": "Encoder tracking, datasheet mm/count",
        "enc_no_height": "Encoder tracking, box height ignored (parallax)",
        "enc": "Encoder tracking, calibrated (final)",
    }
    R["runtime"] = {
        "boxes": n, "detected": found, "product_from_size_correct": sku_ok,
        "belt_speed_m_s": V_NOMINAL, "belt_speed_drift_pct": 12, "belt_stops": 2,
        "distance_camera_to_pick_m": -CAMERA_S,
        "xy_error_mm": {labels[k]: stats(v) for k, v in rows.items()},
        "z_error_mm": stats(z_err), "angle_error_deg": stats(ang_err),
        "example_message": example[2] if example else None,
    }

    if example:
        img, det, msg, enc = example
        vis = img.copy()
        cv2.polylines(vis, [np.round(det.contour_px).astype(np.int32)], True, (0, 220, 0), 2)
        c = tuple(np.round(det.centre_px).astype(int))
        cv2.circle(vis, c, 6, (0, 0, 255), -1)
        ax = np.radians(det.rz_deg)
        tip = cam.project((det.centre + 0.08 * np.array([np.cos(ax), np.sin(ax), 0]))[None])[0]
        cv2.arrowedLine(vis, c, tuple(np.round(tip).astype(int)), (0, 0, 255), 2, tipLength=0.2)
        x, y, z = det.centre * 1000
        for j, line in enumerate([f"product {det.sku}  x {x:.1f}  y {y:.1f}  z {z:.1f} mm  rz {det.rz_deg:.1f} deg",
                                  f"encoder latched at exposure: {enc}"]):
            cv2.putText(vis, line, (20, 40 + 34 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, line, (20, 40 + 34 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_media / "3_runtime_detection.png"), vis)
        tiles = [cv2.imread(str(out_media / f)) for f in ["1_checkerboard.png", "2_calibration_sheet.png", "3_runtime_detection.png"]]
        tiles = [cv2.resize(t, (640, 360), interpolation=cv2.INTER_AREA) for t in tiles]
        cv2.imwrite(str(out_media / "overview.png"), np.hstack(tiles))

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "conveyor_results.json").write_text(json.dumps(R, indent=2))
    write_markdown(R)
    print((ROOT / "results" / "conveyor_results.md").read_text())


def write_markdown(R):
    c1, c2, c3, rt = R["camera_calibration"], R["conveyor_calibration"], R["camera_to_robot_calibration"], R["runtime"]
    L = ["# Conveyor picking: results", "",
         "Simulated cell, measured against ground truth (`python conveyor_demo.py`). Camera images are synthetic; "
         "the calibration and vision code see only images, encoder counts and robot touches with "
         f"{TEACH_SIGMA_MM} mm teaching error.", "",
         "## Calibration", "",
         "| Step | Result |", "|---|---|",
         f"| 1. Camera (intrinsics), {c1['views']} checkerboard views | RMS reprojection {c1['rms_px']:.2f} px; focal length within {c1['focal_error_pct']:.2f}%; optical centre within {c1['centre_error_px']:.1f} px |",
         f"| 2. Conveyor, {c2['marks']} marks touched before and after a 0.6 m run | {c2['mm_per_count']:.5f} mm/count (true {c2['mm_per_count_true']}), scale error {c2['scale_error_pct']:.3f}% (datasheet value: {c2['datasheet_scale_error_pct']:.2f}%); direction within {c2['direction_error_deg']:.3f} deg; belt height within {c2['belt_height_error_mm']:.2f} mm |",
         f"| 3. Camera to robot, {c3['markers']} markers imaged, carried 0.7 m, touched | RMS reprojection {c3['rms_px']:.2f} px; camera position within {c3['camera_position_error_mm']:.1f} mm, orientation within {c3['camera_rotation_error_deg']:.3f} deg |",
         "", "## Runtime",
         "", f"{rt['detected']}/{rt['boxes']} boxes detected; product (and so height) from top-face size correct for {rt['product_from_size_correct']}/{rt['detected']}. "
         f"Belt {rt['belt_speed_m_s']} m/s with about +/-{rt['belt_speed_drift_pct']}% speed drift and {rt['belt_stops']} stops; "
         f"pick line {rt['distance_camera_to_pick_m']} m downstream of the camera.", "",
         "Position error at the pick line (XY, mm):", "",
         "| Method | Mean | 95th pct | Max |", "|---|---|---|---|"]
    for k, s in rt["xy_error_mm"].items():
        L.append(f"| {k} | {s['mean']:.1f} | {s['p95']:.1f} | {s['max']:.1f} |")
    L += ["", f"Final method: height error mean {rt['z_error_mm']['mean']:.2f} mm; angle error mean {rt['angle_error_deg']['mean']:.2f} deg, max {rt['angle_error_deg']['max']:.2f} deg.",
          "", "Example message from the vision PC to the robot (robot base frame, mm, deg, latched encoder count):",
          "", f"`{rt['example_message']}`", ""]
    (ROOT / "results" / "conveyor_results.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
