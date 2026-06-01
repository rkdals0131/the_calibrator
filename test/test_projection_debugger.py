"""Tests for projection debug image helpers."""

import numpy as np
import pytest

try:
    from the_calibrator.calibration.projection import CameraModel, Transform
    from the_calibrator.tools.projection_debugger import (
        _draw_debug_overlay,
        _draw_projected_pixels,
        _project_debug_points,
        _sample_points,
        _scale_camera_model,
    )
except Exception as exc:  # pragma: no cover - exercised only without ROS env
    pytestmark = pytest.mark.skip(f'Projection debugger dependencies unavailable: {exc}')


def test_projection_debugger_scales_intrinsics_to_live_image_size():
    """A 800x600 calibration scales cleanly onto a 1600x1200 image."""
    camera = CameraModel.from_values(800, 600, 400.0, 300.0, 400.0, 300.0)
    scaled = _scale_camera_model(camera, 1600, 1200)
    assert scaled.width == 1600
    assert scaled.height == 1200
    np.testing.assert_allclose(
        scaled.camera_matrix,
        [[800.0, 0.0, 800.0], [0.0, 600.0, 600.0], [0.0, 0.0, 1.0]],
    )


def test_projection_debugger_projects_center_point_with_distortion_path():
    """Projection debug path uses OpenCV projection and keeps visible points."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    points = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, -1.0]])
    uv, depth = _project_debug_points(
        points,
        camera,
        Transform.identity(),
        min_depth_m=0.2,
    )
    np.testing.assert_allclose(uv, [[800.0, 600.0]])
    np.testing.assert_allclose(depth, [4.0])


def test_projection_debugger_samples_points_deterministically():
    """Large clouds are stride-sampled without random ordering changes."""
    points = np.arange(30, dtype=np.float64).reshape(10, 3)
    sampled = _sample_points(points, max_points=4)
    np.testing.assert_array_equal(sampled, points[::3])


def test_projection_debugger_draws_visible_points():
    """Overlay rendering modifies the image when a point projects into view."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    overlay, count = _draw_debug_overlay(
        image,
        np.array([[0.0, 0.0, 4.0]]),
        camera,
        Transform.identity(),
        min_depth_m=0.2,
    )
    assert count == 1
    assert np.count_nonzero(overlay) > 0


def test_projection_debugger_draws_larger_projected_pixels():
    """Point radius increases the visible footprint of each projected point."""
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    uv = np.array([[10.0, 10.0]])
    colors = np.array([[[0, 255, 255]]], dtype=np.uint8)
    _draw_projected_pixels(image, uv, colors, radius_px=2)
    assert np.count_nonzero(image) > 2
    assert np.count_nonzero(image[8:13, 8:13]) > 2
