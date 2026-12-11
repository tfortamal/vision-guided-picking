"""Vision-guided picking from a moving conveyor.

How a fixed camera tells a robot where to pick a box that keeps moving:

  1. camera calibration   (intrinsics: focal length, centre, lens distortion)
  2. conveyor calibration (belt direction and mm per encoder count)
  3. camera-to-robot calibration (where the camera sits in the robot base frame)
  4. runtime: detect the box, convert pixels to robot millimetres, latch the
     encoder count at the moment of exposure, and hand the robot
     (position, angle, encoder count); the robot adds the belt travel since.

Modules: camera (pinhole model, pixel <-> robot frame), scene (synthetic
images), calibration (steps 1-3), tracking (belt, encoder, detection, handover).
"""
