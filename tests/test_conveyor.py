"""Conveyor picking: geometry, calibration and tracking checks."""
import numpy as np
import pytest

from conveyor.calibration import (ConveyorCal, belt_shift, calibrate_camera_to_robot, calibrate_conveyor,
                                  calibrate_intrinsics)
from conveyor.scene import SHEET_MARKERS, BeltMotion, Box, render_belt
from conveyor.tracking import detect_boxes, handover_message, track
from conveyor_demo import CAMERA_S, MM_PER_COUNT_TRUE, true_cell


@pytest.fixture(scope="module")
def cell():
    return true_cell()


def test_pixel_to_plane_inverts_projection(cell):
    belt, cam = cell
    rng = np.random.default_rng(0)
    P = belt.point(CAMERA_S + rng.uniform(-0.3, 0.3, 50), rng.uniform(-0.15, 0.15, 50), 0.1)
    back = cam.pixels_to_plane(cam.project(P), 0.1 + belt.p0[2])
    assert np.abs(back - P).max() < 1e-9


def test_conveyor_calibration_exact_without_noise(cell):
    belt, _ = cell
    e0, run = 1000, 0.6
    counts = int(round(run * 1000 / MM_PER_COUNT_TRUE))
    cal = calibrate_conveyor(belt.point(-0.3), e0, belt.point(-0.3 + run), e0 + counts)
    assert np.degrees(np.arccos(cal.direction @ belt.direction)) < 1e-6
    assert abs(cal.mm_per_count - MM_PER_COUNT_TRUE) / MM_PER_COUNT_TRUE < 1e-3
    assert np.allclose(belt_shift(cal, counts), belt.direction * run, atol=1e-4)


def test_encoder_counts_travel_not_time():
    m = BeltMotion(20.0, 0.05, stops=((5.0, 8.0),), seed=1)
    assert m.encoder(6.5) == m.encoder(7.5)            # belt stopped: no counts while time passes
    assert m.encoder(10.0) > m.encoder(9.0)


def test_track_moves_target_with_belt():
    conv = ConveyorCal(np.array([0.0, -1.0, 0.0]), 0.05, 0.05)
    p = track(np.array([0.5, 0.7, 0.2]), 1000, 1000 + 14000, conv)   # 14000 counts x 0.05 mm = 0.7 m
    assert np.allclose(p, [0.5, 0.0, 0.2])


def test_full_chain_picks_within_2mm(cell):
    """Calibrate from images and touches, then predict a box's pick position."""
    belt, cam_true = cell
    rng = np.random.default_rng(3)
    intr = calibrate_intrinsics(cam_true, views=12, rng=rng)
    conv = calibrate_conveyor(belt.point(-0.3, 0.05), 0, belt.point(0.3, 0.05),
                              int(round(600 / MM_PER_COUNT_TRUE)))
    e_img, jog = 50_000, -CAMERA_S
    e_touch = e_img + int(round(jog * 1000 / MM_PER_COUNT_TRUE))
    sheet = render_belt(cam_true, belt, 0.0, sheet_s=CAMERA_S, rng=rng)
    touched = {i: belt.point(CAMERA_S + jog + a, c, 0.0005) for i, (a, c) in SHEET_MARKERS.items()}
    cam = calibrate_camera_to_robot(sheet, e_img, touched, e_touch, intr, conv, cam_true.size).camera

    box = Box("BOX-1", "B", CAMERA_S, 0.03, np.radians(25))
    img = render_belt(cam_true, belt, 0.0, [box], rng=rng)
    dets = detect_boxes(img, cam, conv.z_belt)
    assert len(dets) == 1 and dets[0].sku == "B"
    counts = int(round(jog * 1000 / MM_PER_COUNT_TRUE))
    pick = track(dets[0].centre, e_img, e_img + counts, conv)
    truth = box.centre(belt, jog)
    assert np.linalg.norm(pick - truth) * 1000 < 2.0
    assert handover_message("BOX-1", dets[0], e_img).startswith("PICK,BOX-1,B,")
