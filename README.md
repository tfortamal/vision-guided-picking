# Vision-guided picking: from camera pixels to robot coordinates

A fixed camera sees a box. How does the robot know exactly where to pick it, even when the box is on a moving conveyor?

The camera never gives the robot pixels. Three calibrations, done once at setup, turn a pixel into a position in the **robot's own coordinate frame**, and the conveyor encoder keeps that position up to date while the box travels to the robot. This repo builds that chain end to end and measures every step.

**Short guide (3 pages): [docs/vision-guided-picking.pdf](docs/vision-guided-picking.pdf)**

1. **Conveyor picking** (`conveyor/`): camera calibration, conveyor calibration, camera-to-robot calibration, coordinate handover and encoder-based conveyor tracking.
2. **Shelf sorting** (`shelfsort/`): the first version. A wall camera reads which box is in which shelf slot, the shelf is taught into the robot's frame from three points, and a simulated ABB IRB 120 sorts the boxes in the minimum number of moves.

---

## 1. Conveyor picking

![calibration and detection](media/conveyor/overview.png)

*Left: camera calibration with a checkerboard. Middle: camera-to-robot calibration; green = detected marker centres, red = the points the robot touched, projected back through the calibration. Right: a box detected at runtime, with the values handed to the robot.*

```
box outline (px) --1 camera calibration--> ray from the camera centre
                 --3 camera-to-robot calibration--> position in the robot frame (mm) + encoder count latched at exposure
                 --2 conveyor calibration--> pick target now = position + belt direction x (counts since) x mm per count
```

| Step | How | Result |
|---|---|---|
| 1. Camera calibration (intrinsics) | 25 checkerboard views, `calibrateCamera` | 0.17 px RMS, focal length within 0.07% |
| 2. Conveyor calibration | touch a belt mark with the robot's TCP, run the belt 0.6 m, touch it again (5 marks) | mm per count within 0.01%, direction within 0.02 deg |
| 3. Camera-to-robot calibration (eye-to-hand) | ArUco sheet imaged under the camera with the encoder latched, carried into reach, each marker touched; belt travel subtracted; `solvePnP` | 0.61 px RMS |
| 4. Detection and handover | top face outline mapped to robot mm on the plane of the box top; centre, angle, product from size; one message: `PICK,BOX-001,B,494.0,726.9,200.0,53.9,15908` | 150/150 detected and identified |
| 5. Conveyor tracking | position now = position at image + belt direction x (counts now - counts at image) x mm per count | see below |

**Pick position error** (150 boxes, belt 0.3 m/s with +/-12% speed drift and two stops, pick line 0.7 m after the camera):

| Method | Mean | 95th pct | Worst |
|---|---|---|---|
| Pick where the camera saw the box (no tracking) | 698 mm | 727 mm | 729 mm |
| Timestamp x nominal belt speed | 44 mm | 51 mm | 820 mm |
| Encoder tracking, datasheet mm per count | 3.7 mm | 3.8 mm | 3.9 mm |
| Encoder tracking, box height ignored (parallax) | 9.7 mm | 20.7 mm | 25.7 mm |
| **Encoder tracking, all three calibrations** | **0.8 mm** | **1.1 mm** | **1.1 mm** |

What each row teaches: the belt must be tracked; time is not a substitute for an encoder (latency jitter, speed drift, stops); the encoder scale must be measured, not taken from a datasheet; and a tall box must be measured on the plane of its top, not on the belt.

**How it is tested:** the cell (camera, lens distortion, belt, encoder, boxes) is simulated so every number can be checked against ground truth. The calibration and vision code only see what a real cell gives them: images, encoder counts, and points touched by the robot with 0.25 mm teaching error. The camera images are synthetic; the next step is a real camera and belt. Full results: [results/conveyor_results.md](results/conveyor_results.md).

```bash
.venv/bin/python conveyor_demo.py     # about 10 s
```

---

## 2. Shelf sorting (first version)

A fixed wall camera watches a 3 x 3 shelf. People put barcoded boxes into random slots; a robot arm has to sort them so every box ends up in its own slot.

![demo](media/demo_preview.gif)

*Left: wall camera (synthetic) with the vision overlay. Right: the robot cell in PyBullet, an ABB IRB 120 driven only by robot-frame targets. Bottom: the tracker's occupancy table, the plan, and the event log. After every move the camera re-reads the shelf, and the move counts as done only when the box is confirmed in its new slot. Full video: [media/demo.mp4](media/demo.mp4).*

### The key idea

Converting pixels to millimetres is only part of the answer. The camera and the robot each have their own coordinate system, and the robot only understands its own. So the job splits in two:

- **Geometry is calibrated once.** The slots do not move. Their positions are measured in a *shelf frame* (`config/slots.yaml`), and the shelf frame is tied to the robot by teaching three points with the robot's tool (`config/shelf_to_robot.yaml`, built with Gram-Schmidt in `transforms.py`), exactly how an ABB work object is defined.
- **Vision answers "what is where" at runtime.** The camera never computes a 3D pick pose. It only says which box is in which slot; the slot's robot coordinates are already known.

```
Camera ─► ArUco markers ─► homography image→shelf (mm) ─► rectified front-on shelf view
                                                             │
                                          per-slot crop ─► QR read / empty check
                                                             │
                                  stable-N-frames tracker ─► occupancy {slot: box}
                                                             │
                                                 planner ─► moves [(box, from, to)]
                                                             │
                     shelf frame (mm) ─► robot frame (m), taught once from 3 points
                                                             │
                          ABB IRB 120 (PyBullet sim) ─► pick, place, then re-scan
```

### Results

Measured with `python evaluate.py` on **synthetic** wall-camera frames: 1280x720, random perspective, lighting from dim to bright, blur, sensor noise, JPEG compression, and a hand passing in front. They test the software end to end; real-camera numbers come from the physical mock-up ([docs/real-run-guide.md](docs/real-run-guide.md)). Full tables: [results/evaluation.md](results/evaluation.md).

| Metric | Result |
|---|---|
| ID read rate, one frame, normal conditions | **100%** (800 labels) |
| ID read rate, one frame, harsh conditions | **90.5%** (800 labels); the rest come back as "unreadable", never as a wrong ID or as empty |
| Wrong IDs / boxes read as empty | **0 / 0** in 1,600 reads |
| Occupancy table with the stable-5-frames tracker (hand in view, every third frame harsh) | **90/90 slots correct** over 10 shuffles |
| Calibration: true slot-centre error | **0.35 mm** mean, 0.65 mm max (1.12 mm max in harsh frames) |
| Moves per sort | **equal to the brute-force minimum** on 10 random shuffles (5 to 10 moves); also on all 120 shuffles of a 5-slot shelf in the tests |
| Simulated ABB IRB 120 | 9 moves executed, every one confirmed by the camera; worst IK position error 0.05 mm |
| Processing time | 28 ms per frame (normal), M1 MacBook Air CPU |

#### What the evaluation taught me

- **QR beats a 1D barcode from a wall camera.** At 1.3 px per mm on the shelf, a 50 mm QR code has about 2.6 px per module and reads every time. A 50 mm EAN-13 has 0.6 px per bar and never reads; the decoder needs about 1.3 px per bar. Below about 2 px per module, QR reading falls off fast (40 mm: 92%, 30 mm: 44%, 20 mm: 0%). This gives a concrete rule for placing the camera.
- **The decoder matters as much as the camera.** On the same set of harsh frames, OpenCV's default QR decoder read 18% of labels and WeChat's decoder (in opencv-contrib) read 79%. The final reader (WeChat, then a 2x upscaled retry, then the default decoder on a sharpened copy) reads 90.5% in the evaluation.
- **"Empty" must never be a guess.** A first version decided "empty" from contrast, and read a slot hidden by an evenly lit hand as empty, which would have let the robot place a box on top of another. The fix compares each slot with the bare shelf face in the same frame: an empty slot is a dark recess, while a box or a hand is not. Every reading is now one of three: a box ID, EMPTY, or UNREADABLE, and UNREADABLE blocks planning instead of being treated as free.
- **Re-scan only when the arm is parked.** The arm hides slots while it works, so verification happens after it moves clear of the camera's view.

### The planner

A move picks one box and places it in an empty slot. With at least one empty slot, the misplaced boxes form chains (a box's target slot is free) and cycles (every target slot is held by another misplaced box). A chain costs one move per box; a cycle costs one extra move, to park a box in the buffer and open the cycle. So the minimum is

> **misplaced boxes + cycles that contain no empty slot**

and the greedy rule "move a box straight into its free target slot if you can, otherwise park one box from a cycle in a free slot" achieves it. `tests/test_planner.py` checks this against breadth-first search over every shuffle of a 5-slot shelf and 300 random cases with missing boxes and unknown IDs. Unknown IDs are moved out of any slot a real box needs, and reported; a missing box simply leaves its slot free as an extra buffer.

### Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # see the note in requirements.txt for PyBullet on macOS
.venv/bin/python -m pytest -q                    # 141 tests (shelf and conveyor)
.venv/bin/python conveyor_demo.py                # conveyor: calibration + tracking -> results/conveyor_results.md
.venv/bin/python run_demo.py                     # shelf: end-to-end demo video -> media/demo_raw.mp4
.venv/bin/python evaluate.py                     # results/evaluation.md
.venv/bin/python make_printables.py              # markers, labels and checkerboard (A4, true scale)
.venv/bin/python calibrate_camera.py --camera 0  # lens distortion (real camera)
.venv/bin/python live.py --camera 0              # live run on the real shelf
```

### Repo

```
config/        slots.yaml (shelf geometry, mm), shelf_to_robot.yaml (3 taught points)
conveyor/      camera (pixel <-> robot frame), scene (simulated cell), calibration, tracking
conveyor_demo.py  calibrate the conveyor cell and track 150 boxes
shelfsort/     config, synth (synthetic camera), calibrate (ArUco + lens), slots (rectify, crops),
               id_reader (QR / EAN-13 / empty), occupancy (tracker), planner, transforms,
               sim_robot (PyBullet, ABB IRB 120), capture, labels, pipeline
tests/         planner (with brute-force minimality), vision, transforms, conveyor
run_demo.py    synthetic end-to-end demo video
evaluate.py    the metrics above
live.py        real webcam: overlay, plan, simulate, evaluate, record
docs/          vision-guided-picking.pdf (short guide), real-run-guide.md (build, calibrate, measure)
printables/    shelf_printables.pdf
assets/        abb_irb120/ (IRB 120 model from ROS-Industrial, Apache-2.0, see NOTICE.md)
results/       conveyor_results.md / .json, evaluation.md / .json, demo_log.txt
media/         conveyor/ (calibration and detection images), demo.mp4, demo_preview.gif
```

### Real-world issues, honestly

- **Label visibility:** a wall camera only reads labels facing it. Real sites use labelling standards, several cameras, or a wrist camera for the final check.
- **Resolution:** measured above. Work out pixels per module from the field of view before choosing the camera and label size.
- **Occlusion:** handled with stable-N-frames logic, by never treating unreadable as empty, and by re-scanning when the arm is parked.
- **Verification:** a real cell should confirm each pick at the gripper (read the label with a second camera) before placing.
- **Camera drift:** the markers are re-detected every frame, so a knocked camera re-calibrates itself, and losing the markers stops the system instead of using a stale calibration.
- **The plane assumption:** the homography maps the marker plane. Labels must sit roughly in that plane; a full 3D pick pose per box would need depth or a second view.
- **Safety:** a real cell needs guarding or a collaborative robot, and a stop when a person enters.

**Limits of this prototype:** the camera frames used for the metrics above are synthetic; the simulation is kinematic (no grasp physics or collision checking); the gripper is a simple generic two-finger model, not a specific product.

### The robot: ABB IRB 120

The simulated arm is an ABB IRB 120-3/0.58 (6 axes, 580 mm reach, 3 kg payload), using ABB's kinematics and meshes as published by ROS-Industrial ([assets/abb_irb120/NOTICE.md](assets/abb_irb120/NOTICE.md)), with a simple two-finger gripper added. The program follows the structure of an ABB RAPID pick-and-place routine:

- **Work object:** the shelf frame is taught from three points (`config/shelf_to_robot.yaml`), so every slot target is expressed in shelf coordinates and moves with the shelf if it is re-taught.
- **MoveJ for travel, MoveL near the shelf:** the arm travels between slots with joint-interpolated moves (fast, and no wrist singularities on the way), and goes into and out of a slot along straight lines so the gripper never sweeps across the shelf.
- **Home position in joints:** the arm parks with the tool pointing down, clear of the camera's view, before every re-scan.
- **Tool centre point:** targets are given for the TCP between the fingers, with z pointing out of the tool (the tool0 convention).

Moving this to a real IRB 120 means sending the same targets as RAPID `robtarget`s (or over Externally Guided Motion / a socket) instead of to PyBullet; the vision and the planner do not change.

## Origin

This started as an interview question I could not answer well: how does the robot know where the object is, when the camera has detected it? Building it properly was the best way to learn the answer.
