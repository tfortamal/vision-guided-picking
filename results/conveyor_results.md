# Conveyor picking: results

Simulated cell, measured against ground truth (`python conveyor_demo.py`). Camera images are synthetic; the calibration and vision code see only images, encoder counts and robot touches with 0.25 mm teaching error.

## Calibration

| Step | Result |
|---|---|
| 1. Camera (intrinsics), 25 checkerboard views | RMS reprojection 0.17 px; focal length within 0.07%; optical centre within 0.9 px |
| 2. Conveyor, 5 marks touched before and after a 0.6 m run | 0.05030 mm/count (true 0.0503), scale error 0.008% (datasheet value: 0.60%); direction within 0.020 deg; belt height within 0.01 mm |
| 3. Camera to robot, 9 markers imaged, carried 0.7 m, touched | RMS reprojection 0.61 px; camera position within 7.3 mm, orientation within 0.506 deg |

## Runtime

150/150 boxes detected; product (and so height) from top-face size correct for 150/150. Belt 0.3 m/s with about +/-12% speed drift and 2 stops; pick line 0.7 m downstream of the camera.

Position error at the pick line (XY, mm):

| Method | Mean | 95th pct | Max |
|---|---|---|---|
| Pick where the camera saw it (no tracking) | 698.2 | 726.7 | 729.1 |
| Timestamp x nominal speed (average latency removed) | 44.4 | 51.4 | 820.1 |
| Encoder tracking, datasheet mm/count | 3.7 | 3.8 | 3.9 |
| Encoder tracking, box height ignored (parallax) | 9.7 | 20.7 | 25.7 |
| Encoder tracking, calibrated (final) | 0.8 | 1.1 | 1.1 |

Final method: height error mean 0.01 mm; angle error mean 0.06 deg, max 0.26 deg.

Example message from the vision PC to the robot (robot base frame, mm, deg, latched encoder count):

`PICK,BOX-001,B,494.0,726.9,200.0,53.9,15908`
