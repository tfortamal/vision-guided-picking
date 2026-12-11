# Real run guide: the physical mock-up with the MacBook webcam

The software is finished and tested on synthetic frames. This guide takes it onto a real shelf and a real camera, so the README and the LinkedIn post can report **measured** numbers. Budget: one afternoon.

## 1. What you need

- A 3 x 3 shelf: a shoe rack, a small bookshelf, or cardboard. Slot openings about 110 x 100 mm suit the printed labels. The exact size does not matter: you measure it in step 3.
- 8 small boxes (or folded card) at least 90 mm wide and 85 mm tall at the front, so a label fits.
- **Black card or paper for the back and floor of every slot.** The pipeline decides "empty" by comparing a slot with the bare shelf face around it: an empty slot must look clearly darker than the face. A light-coloured, brightly lit empty slot would be read as "occupied but unreadable" (safe, but it blocks planning).
- A light, plain shelf face (white card works well) around the markers.
- A printer, scissors, tape or glue stick, a ruler.

## 2. Print

```bash
.venv/bin/python make_printables.py   # printables/shelf_printables.pdf
```

Print at **100% / actual size** (not "fit to page"). Measure the 100 mm scale bar: if it is not 100 mm, fix the printer setting and print again.

- Page 1: ArUco markers 0 to 3 (40 mm squares). Cut each with its white border.
- Pages 2 and 3: labels BOX-01 to BOX-08, plus BOX-99 (an ID that is not in the config, for the "unknown box" test).
- Page 4: the checkerboard. Glue it to stiff card so it stays flat.

## 3. Build and measure

1. Stick marker 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left on the shelf face, flat and square, outside the slots.
2. Stick a label flat on the front of each box, centred, facing out.
3. Measure in millimetres, with the **top-left corner of marker 0 as (0, 0)**, x to the right and y down:
   - the top-left corner of each marker;
   - the marker's black square edge (should be 40);
   - for each slot, the top-left corner of the opening and its width and height.
4. Put the numbers into `config/slots.yaml`. This file is the only place the geometry lives.
5. Keep the box fronts roughly flush with the shelf face. The method assumes the labels lie in the plane of the markers; a box pushed 30 mm deep shows up as a small shift (parallax), which the slot crop tolerates but should not be exaggerated.

## 4. Place the camera

- Point the MacBook at the shelf, about 60 to 80 cm away, slightly above the shelf centre, and **do not move it again**. A knocked camera is caught (the markers are re-detected every frame), but it spoils a recording.
- **The shelf must fill at least about 80% of the image height.** From the synthetic evaluation: a 50 mm QR code needs about 2.5 pixels per module to read every time, which at 720p means about 1.3 px per mm on the shelf. Smaller than that and reading drops quickly (40 mm QR: 92%, 30 mm: 44%).
- Even light from the front or side; avoid a window behind the shelf and direct glare on the labels (glossy paper reflects).

If macOS asks, allow camera access for Terminal (System Settings > Privacy & Security > Camera).

## 5. Calibrate the lens (5 minutes)

```bash
.venv/bin/python calibrate_camera.py --camera 0 --square 18   # use the square size you measured
```

Hold the checkerboard at 15 to 20 different positions and angles, including the image corners; press SPACE for each view (only when the corners show in colour), then C. It saves `config/camera_calibration.npz` and prints the RMS error (under about 0.5 px is good). `live.py` uses it automatically.

## 6. Run live

```bash
.venv/bin/python live.py --camera 0
```

- Slot outlines are drawn on the video: green = right box, red = wrong box, grey = empty, orange "?" = cannot read yet.
- Wait for **READY**, then press **P**: the move list with robot-frame pick and place coordinates is printed and saved to `results/real/plan.txt`.
- Move the boxes by hand following the plan, one move at a time, and watch each event appear in the log after the stable-frames delay. This is you playing the robot, with the camera checking every move.
- Press **R** to run the same plan on the simulated ABB IRB 120 (`media/real_run_sim.mp4`).

## 7. Measure (for the README and the post)

1. **Read rate and calibration error:** set up a shuffle, write it down, then

   ```bash
   .venv/bin/python live.py --camera 0 --truth "S1=BOX-03,S2=BOX-01,S3=,S4=BOX-02,S5=BOX-05,S6=BOX-08,S7=BOX-07,S8=BOX-04,S9=BOX-06"
   ```

   and press **E** (do not touch the shelf for about 5 seconds). The report goes to `results/real/evaluation.md`. Repeat for 10 different shuffles (copy each report out before the next, or rename the file).
2. **Occupancy accuracy:** for each of the 10 shuffles, note whether the committed table matched what you placed.
3. **Lighting test:** repeat one shuffle with the room light off / a lamp moved.
4. **Smallest label:** print the labels at smaller `code_mm` in `config/slots.yaml` (40, 30, 25), re-run `make_printables.py`, and find where reading stops.
5. **Unknown ID:** put the BOX-99 box on the shelf and press P: the plan reports it and moves it out of any slot a real box needs.
6. **Occlusion:** wave a hand in front of the shelf: no events should be logged.

Report the numbers you actually measure. Do not round up.

## 8. Record the demo (60 to 90 seconds)

1. Press **V** to start recording the camera view (`media/real_camera.mp4`).
2. Shuffle, wait for READY, press P, then do the moves by hand.
3. Press V to stop, then R for the simulated arm video.
4. Put the two side by side (any editor, or ask Claude to do it with ffmpeg).

## Known limits (say these in the write-up)

- A homography maps the **plane** of the markers. Labels must be roughly in that plane; a 3D pick pose for each box would need a depth estimate or a second view.
- The simulation is kinematic (no grasp physics, no collision checks).
- The MacBook webcam ignores manual exposure settings on macOS, so lighting changes reach the image; the face-relative empty check and the stable-frames tracker are what absorb them.
