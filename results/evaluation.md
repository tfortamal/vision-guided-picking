# Evaluation (synthetic frames)

Measured by `python evaluate.py` with fixed seeds. These numbers test the **software** on synthetic wall-camera frames (1280x720, random perspective, lighting, blur, noise, JPEG, hand occlusion). They are not real-camera results; the real mock-up is measured separately (see `docs/real-run-guide.md`).

## 1. ID read rate (QR, 50 mm, per single frame, no temporal filtering)

| Conditions | Correct reads | Wrong ID | Box read as empty | Frames | Time per frame |
|---|---|---|---|---|---|
| Normal | 100.0% (800 labels) | 0 | 0 | 100 | 28 ms |
| Harsh (dim/bright, blur up to 1.6 px, heavy noise, JPEG 55) | 90.5% (800 labels) | 0 | 0 | 100 | 143 ms |

A failed read comes back as UNREADABLE (never as a wrong ID or as empty), so the tracker waits instead of acting on it.

Per-slot rate, harsh: S1 86.7%, S2 91.8%, S3 88.9%, S4 89.1%, S5 87.4%, S6 94.2%, S7 93.5%, S8 91.8%, S9 91.4%

## 2. Occupancy table accuracy (stable-5-frames tracker, 40 frames per shuffle, hand in view for 12 frames, every third frame harsh)

**90/90 slots correct across 10 shuffles (100.0%)**; all shuffles ready to plan: True.

## 3. Calibration error (ArUco, 16 corners)

| Conditions | Reprojection (px) mean / max | Reprojection on shelf (mm) mean / max | True slot-centre error (mm) mean / max |
|---|---|---|---|
| Normal | 0.50 / 1.24 | 0.38 / 0.95 | 0.35 / 0.65 |
| Harsh | 0.61 / 1.77 | 0.46 / 1.17 | 0.38 / 1.12 |

The true slot-centre error is only measurable on synthetic frames (ground truth known). Synthetic frames have no lens distortion; on the webcam, run `calibrate_camera.py` first.

## 4. Moves per sort vs the minimum (8 boxes, 9 slots)

| Shuffle | Misplaced boxes | Planner moves | Formula minimum | Brute-force minimum |
|---|---|---|---|---|
| 0 | 8 | 8 | 8 | 8 |
| 1 | 6 | 8 | 8 | 8 |
| 2 | 8 | 10 | 10 | 10 |
| 3 | 8 | 9 | 9 | 9 |
| 4 | 7 | 8 | 8 | 8 |
| 5 | 8 | 8 | 8 | 8 |
| 6 | 6 | 7 | 7 | 7 |
| 7 | 6 | 7 | 7 | 7 |
| 8 | 4 | 5 | 5 | 5 |
| 9 | 8 | 8 | 8 | 8 |

Planner equals the brute-force minimum on every shuffle: **True** (also checked on all 120 shuffles of a 5-slot shelf and 300 random cases with missing/unknown boxes in `tests/test_planner.py`).

## 5. Smallest readable label (fixed camera view, 40 frames per size)

Camera scale at the shelf: **1.29 px/mm** (1280x720 camera, shelf filling 80% of the image height).

| QR edge (mm) | Pixels per module | Read rate | Wrong ID |
|---|---|---|---|
| 50 | 2.58 | 100.0% | 0 |
| 40 | 2.06 | 92.2% | 0 |
| 30 | 1.55 | 44.1% | 0 |
| 25 | 1.29 | 49.7% | 0 |
| 20 | 1.03 | 0.0% | 0 |
| 15 | 0.77 | 0.0% | 0 |

| EAN-13 width (mm) | Pixels per bar | Read rate | Wrong ID |
|---|---|---|---|
| 50 | 0.57 | 0.0% | 0 |
| 76 | 0.87 | 0.0% | 0 |

On a clean image the OpenCV EAN-13 reader needed about 1.3 px per bar; a QR code packs the same ID into 21 modules instead of 95 bars, so it survives a wall camera's low resolution far better. Code 128 was dropped because OpenCV's barcode reader does not support it.

_Total evaluation time: 393.3 s._
