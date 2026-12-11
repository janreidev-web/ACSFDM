"""Tests for ground-plane calibration and Bird's-Eye IPM transforms."""

import numpy as np
import pytest

from acsfdm.calibration import GroundCalibration


def test_onboard_extrinsics_roundtrip():
    cal = GroundCalibration.from_onboard_extrinsics(
        frame_width=960,
        frame_height=540,
        mount_height_cm=48.0,
        pitch_deg=42.0,
        cam_offset_y_cm=-30.0,
        hfov_deg=68.0,
    )
    ground_pts = np.array([[0.0, 0.0], [-33.0, 40.0], [33.0, 75.0], [0.0, 100.0]])
    img_pts = cal.ground_to_image(ground_pts)
    assert not np.isnan(img_pts).any()
    # Nozzle target (0, 0) should lie inside lower half of frame
    assert 0 <= img_pts[0, 0] <= 960
    assert 270 <= img_pts[0, 1] <= 540

    recovered = cal.image_to_ground(img_pts)
    np.testing.assert_allclose(recovered, ground_pts, atol=1e-4)


def test_overhead_4point_roundtrip_and_persistence(tmp_path):
    cal = GroundCalibration.from_overhead_bounds(
        frame_width=960,
        frame_height=540,
        x_min_cm=-66.0,
        x_max_cm=66.0,
        y_min_cm=-20.0,
        y_max_cm=240.0,
    )
    gnd = np.array([[-33.0, 30.0], [0.0, 47.78], [33.0, 80.78], [0.0, 220.0]])
    px = cal.ground_to_image(gnd)
    recovered = cal.image_to_ground(px)
    np.testing.assert_allclose(recovered, gnd, atol=1e-4)

    cal_file = tmp_path / "cal.json"
    cal.save(cal_file)
    loaded = GroundCalibration.load(cal_file)
    np.testing.assert_allclose(loaded.h_ground_to_img, cal.h_ground_to_img, atol=1e-8)


def test_clip_ground_segment_shallow_pitch():
    cal = GroundCalibration.from_onboard_extrinsics(pitch_deg=15.0, mount_height_cm=45.0, cam_offset_y_cm=-20.0)
    # Segment starting behind camera and extending forward
    clipped = cal.clip_ground_segment((0.0, -40.0), (0.0, 120.0), min_w=4.0)
    assert clipped is not None
    p1, p2 = clipped
    assert p1[1] > -40.0
    assert p2 == (0.0, 120.0)
    # Completely behind camera should clip to None
    assert cal.clip_ground_segment((0.0, -90.0), (0.0, -50.0), min_w=4.0) is None
