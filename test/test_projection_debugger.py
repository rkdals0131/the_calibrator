"""Tests for projection debug image helpers."""

import numpy as np
import pytest

try:
    from the_calibrator.calibration.projection import CameraModel, Transform
    from the_calibrator.tools.projection_debugger import (
        _parse_args,
        _depth_colors,
        _draw_debug_overlay,
        _draw_projected_pixels,
        _project_debug_points,
        _sample_points,
        _scale_camera_model,
        ProjectionDebugNode,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - only without ROS env
    if exc.name not in {'rclpy', 'message_filters', 'sensor_msgs', 'cv_bridge'}:
        raise
    pytestmark = pytest.mark.skip(f'ROS dependency unavailable: {exc}')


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


def test_projection_debugger_orders_projected_points_far_to_near():
    """Painting order must end on the nearest point so it stays visible."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    # Three points on the same optical ray, supplied nearest first.
    points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 8.0], [0.0, 0.0, 5.0]])
    uv, depth = _project_debug_points(
        points,
        camera,
        Transform.identity(),
        min_depth_m=0.2,
    )
    np.testing.assert_allclose(depth, [8.0, 5.0, 2.0])
    np.testing.assert_allclose(uv, [[800.0, 600.0]] * 3)


def test_projection_debugger_colors_the_nearest_point_last():
    """The nearest point's color survives when several share one pixel."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    overlay, count = _draw_debug_overlay(
        image,
        np.array([[0.0, 0.0, 25.0], [0.0, 0.0, 1.0]]),
        camera,
        Transform.identity(),
        min_depth_m=0.2,
        point_radius_px=1,
        color_max_depth_m=30.0,
    )
    assert count == 2
    near_color = _depth_colors(np.array([1.0]), 0.2, 30.0).reshape(3)
    np.testing.assert_array_equal(overlay[600, 800], near_color)


def test_projection_debugger_depth_colors_use_a_fixed_range():
    """Identical depths map to identical colors regardless of the other points."""
    lonely = _depth_colors(np.array([10.0]), 0.2, 30.0).reshape(3)
    crowded = _depth_colors(
        np.array([0.5, 10.0, 29.0]), 0.2, 30.0
    ).reshape(-1, 3)[1]
    np.testing.assert_array_equal(lonely, crowded)
    # Out-of-range depths clamp instead of rescaling the palette.
    np.testing.assert_array_equal(
        _depth_colors(np.array([500.0]), 0.2, 30.0),
        _depth_colors(np.array([30.0]), 0.2, 30.0),
    )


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


def test_debugger_loads_bound_intrinsic_and_rejects_stale_chain(tmp_path):
    """The consumer follows the extrinsic manifest, then enforces latest freshness."""
    from the_calibrator.storage.artifacts import (
        bound_artifact,
        publish_extrinsic_run,
        publish_intrinsic_run,
    )

    intrinsic_data = {
        'image_width': 800,
        'image_height': 600,
        'calibration_rms_px': 0.4,
        'valid_image_count': 20,
        'quality_label': 'GOOD',
        'camera_matrix': {
            'rows': 3, 'cols': 3,
            'data': [500.0, 0.0, 400.0, 0.0, 500.0, 300.0, 0.0, 0.0, 1.0],
        },
        'distortion_model': 'plumb_bob',
        'distortion_coefficients': {
            'rows': 1, 'cols': 5, 'data': [0.0] * 5,
        },
    }
    intrinsic = publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=intrinsic_data, status='accepted'
    )
    intrinsic_path = bound_artifact(
        intrinsic, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    publish_extrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_path=intrinsic_path,
        correspondences_data={'points': []},
        extrinsic_data={
            'source_frame': 'os_lidar',
            'target_frame': 'left_cam_optical_frame',
            'image_size': [800, 600],
            'correspondence_count': 6,
            'quality': {'mean_error_px': 1.0, 'p95_error_px': 2.0},
            'T_camera_optical_from_lidar': np.eye(4),
        },
        status='accepted',
    )
    args = _parse_args(['--camera', 'left'])
    sensors = {'storage': {'root_dir': str(tmp_path)}}
    camera, transform, warning = ProjectionDebugNode._load_calibration_bundle(
        object(), args, sensors
    )
    assert (camera.width, camera.height) == (800, 600)
    assert transform.source_frame == 'os_lidar'
    assert warning == ''

    changed = dict(intrinsic_data)
    changed['calibration_rms_px'] = 0.3
    publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=changed, status='accepted'
    )
    with pytest.raises(ValueError, match='STALE'):
        ProjectionDebugNode._load_calibration_bundle(object(), args, sensors)
