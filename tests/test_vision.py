"""Vision tests on synthetic frames (ground truth known exactly)."""
import numpy as np
import pytest

from shelfsort.config import load_shelf, load_shelf_to_robot
from shelfsort.id_reader import EMPTY, UNREADABLE
from shelfsort.occupancy import OccupancyTracker
from shelfsort.pipeline import ShelfVision
from shelfsort.synth import render_frame, random_occupancy
from shelfsort.transforms import (
    apply_homography,
    frame_from_three_points,
    robot_to_shelf_mm,
    shelf_mm_to_robot,
)

CFG = load_shelf()


def test_calibration_matches_ground_truth():
    rng = np.random.default_rng(0)
    vis = ShelfVision(CFG)
    for _ in range(10):
        f = render_frame(CFG, random_occupancy(CFG, rng), rng)
        res = vis.process(f.image)
        assert res.pose is not None
        centres = np.array([s.center for s in CFG.slots])
        est = apply_homography(res.pose.H_shelf_to_img, centres)
        true = apply_homography(f.H_shelf_to_img, centres)
        assert np.max(np.linalg.norm(est - true, axis=1)) < 2.0  # px
        assert res.pose.reproj_mm < 1.5


def test_reads_every_slot_on_normal_frames():
    rng = np.random.default_rng(1)
    vis = ShelfVision(CFG)
    for _ in range(10):
        occ = random_occupancy(CFG, rng)
        res = vis.process(render_frame(CFG, occ, rng).image)
        for s, b in occ.items():
            assert res.readings[s] == (EMPTY if b is None else b)


def test_never_reads_a_wrong_id_on_hard_frames():
    rng = np.random.default_rng(2)
    vis = ShelfVision(CFG)
    for _ in range(10):
        occ = random_occupancy(CFG, rng)
        res = vis.process(render_frame(CFG, occ, rng, hard=True, occlude=True).image)
        for s, b in occ.items():
            r = res.readings[s]
            assert r in (UNREADABLE, EMPTY if b is None else b)


def test_tracker_ignores_a_brief_occlusion():
    tr = OccupancyTracker(["S1", "S2"], stable_frames=3, unreadable_commit=10)
    for _ in range(3):
        tr.update({"S1": "BOX-01", "S2": EMPTY})
    assert tr.occupancy == {"S1": "BOX-01", "S2": None} and tr.ready()
    for _ in range(5):  # hand in front of S1
        tr.update({"S1": UNREADABLE, "S2": EMPTY})
    assert tr.occupancy["S1"] == "BOX-01"
    assert tr.events == []


def test_tracker_logs_a_real_change_after_n_frames():
    tr = OccupancyTracker(["S1", "S2"], stable_frames=3)
    for _ in range(3):
        tr.update({"S1": "BOX-01", "S2": EMPTY})
    tr.update({"S1": EMPTY, "S2": "BOX-01"})
    tr.update({"S1": EMPTY, "S2": "BOX-01"})
    assert tr.occupancy["S1"] == "BOX-01"  # not yet stable
    tr.update({"S1": EMPTY, "S2": "BOX-01"}, t=1.0)
    assert tr.occupancy == {"S1": None, "S2": "BOX-01"}
    assert len(tr.events) == 2


def test_three_point_frame_round_trip():
    pts = load_shelf_to_robot()
    T = frame_from_three_points(pts["origin"], pts["x_point"], pts["y_point"])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3))
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    # the shelf origin maps to the taught origin; 400 mm along x maps to x_point
    assert np.allclose(shelf_mm_to_robot(T, [[0, 0]])[0], pts["origin"])
    assert np.allclose(shelf_mm_to_robot(T, [[400, 0]])[0], pts["x_point"])
    p = np.array([[123.0, 45.0, 30.0]])
    assert np.allclose(robot_to_shelf_mm(T, shelf_mm_to_robot(T, p)), p)


def test_three_point_frame_tolerates_teaching_error():
    pts = load_shelf_to_robot()
    y_noisy = pts["y_point"] + np.array([0.002, -0.001, 0.0])  # 2 mm off
    T = frame_from_three_points(pts["origin"], pts["x_point"], y_noisy)
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3))


def test_collinear_points_rejected():
    with pytest.raises(ValueError):
        frame_from_three_points([0, 0, 0], [1, 0, 0], [2, 0, 0])
