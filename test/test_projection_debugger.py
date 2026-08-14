"""Tests for projection debug image helpers."""

from copy import deepcopy

import numpy as np
import pytest

try:
    from the_calibrator.calibration.projection import CameraModel, Transform
    from the_calibrator.tools.projection_debugger import (
        _parse_args,
        _intensity_colors,
        _draw_debug_overlay,
        _draw_projected_pixels,
        _project_debug_points,
        _sample_points,
        _scale_camera_model,
        _y_colors,
        ProjectionDebugNode,
    )
    from the_calibrator.tools.projection_diagnostic import (
        _persist_snapshot,
        analyze_snapshot,
        load_snapshot,
        render_baseline_artifacts,
    )
    from the_calibrator.storage.yaml_io import read_yaml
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


def test_projection_diagnostic_persists_only_baseline_snapshot(tmp_path):
    """Stored diagnostics remain reproducible and never contain tuned K/D."""
    camera = CameraModel.from_values(
        800, 600, 700.0, 700.0, 400.0, 300.0,
        [-0.1, 0.02, 0.001, -0.001, 0.0],
    )
    transform = Transform.identity()
    transform_matrix = np.eye(4)
    points = np.array([
        [0.0, 0.0, 5.0],
        [1.0, 0.0, 5.0],
        [0.0, 0.0, -1.0],
    ])
    directory = tmp_path / 'diagnostics' / 'session_left'
    metadata = {
        'kind': 'projection_diagnostic_snapshot',
        'camera': 'left',
        'image': {
            'artifact': 'image.png',
            'topic': '/camera',
            'transport': 'raw',
            'encoding': 'bgr8',
            'frame_id': transform.target_frame,
            'stamp_sec': 10.0,
            'size': [800, 600],
        },
        'cloud': {
            'artifact': 'cloud.npz',
            'topic': '/ouster/points',
            'frame_id': transform.source_frame,
            'stamp_sec': 9.99,
            'point_count': len(points),
            'fields': ['ring'],
        },
        'stamp_delta_sec': 0.01,
        'camera_matrix': camera.camera_matrix.tolist(),
        'distortion_coefficients': camera.distortion.reshape(-1).tolist(),
        'distortion_model': camera.distortion_model,
        'T_camera_optical_from_lidar': transform_matrix.tolist(),
        'source_frame': transform.source_frame,
        'target_frame': transform.target_frame,
        'extrinsic_run_id': 'extrinsic-run',
        'intrinsic_run_id': 'intrinsic-run',
        'intrinsic_path': '',
        'extrinsic_path': '',
        'warning': '',
        'deskew_applied': False,
    }
    _persist_snapshot(
        directory,
        np.full((600, 800, 3), 20, dtype=np.uint8),
        points,
        {'ring': np.array([0, 0, 1])},
        metadata,
        render_baseline=True,
    )
    snapshot = load_snapshot(directory)
    analysis = analyze_snapshot(snapshot)
    render_baseline_artifacts(snapshot)

    assert analysis['stats']['total_points'] == 3
    assert analysis['stats']['projectable_points'] == 2
    assert (directory / 'baseline' / 'ring_topology.png').is_file()
    report = read_yaml(directory / 'report.yaml')
    assert report['baseline_only'] is True
    stored = read_yaml(directory / 'snapshot.yaml')
    assert stored['distortion_coefficients'] == metadata[
        'distortion_coefficients'
    ]
    assert 'override' not in stored


def test_projection_debugger_projects_center_point_with_distortion_path():
    """Projection debug path uses OpenCV projection and keeps visible points."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    points = np.array([[0.0, 0.0, 4.0], [0.0, 0.0, -1.0]])
    uv, depth, source_indices = _project_debug_points(
        points,
        camera,
        Transform.identity(),
        min_depth_m=0.2,
    )
    np.testing.assert_allclose(uv, [[800.0, 600.0]])
    np.testing.assert_allclose(depth, [4.0])
    np.testing.assert_array_equal(source_indices, [0])


def test_projection_debugger_orders_projected_points_far_to_near():
    """Painting order must end on the nearest point so it stays visible."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    # Three points on the same optical ray, supplied nearest first.
    points = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 8.0], [0.0, 0.0, 5.0]])
    uv, depth, source_indices = _project_debug_points(
        points,
        camera,
        Transform.identity(),
        min_depth_m=0.2,
    )
    np.testing.assert_allclose(depth, [8.0, 5.0, 2.0])
    np.testing.assert_allclose(uv, [[800.0, 600.0]] * 3)
    np.testing.assert_array_equal(source_indices, [1, 2, 0])


def test_projection_debugger_colors_the_nearest_point_last():
    """The nearest point's color survives when several share one pixel."""
    camera = CameraModel.from_values(1600, 1200, 800.0, 800.0, 800.0, 600.0)
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    overlay, count = _draw_debug_overlay(
        image,
        np.array([[0.0, 0.0, 25.0], [0.0, 0.0, 1.0]]),
        np.array([400.0, 1.0]),
        camera,
        Transform.identity(),
        min_depth_m=0.2,
        point_radius_px=1,
    )
    assert count == 2
    near_color = _intensity_colors(np.array([1.0])).reshape(3)
    np.testing.assert_array_equal(overlay[600, 800], near_color)


def test_projection_debugger_intensity_colors_use_a_fixed_range():
    """Identical intensities map identically regardless of the other points."""
    lonely = _intensity_colors(np.array([100.0])).reshape(3)
    crowded = _intensity_colors(
        np.array([1.0, 100.0, 400.0])
    ).reshape(-1, 3)[1]
    np.testing.assert_array_equal(lonely, crowded)
    # Out-of-range intensity clamps instead of rescaling the palette.
    np.testing.assert_array_equal(
        _intensity_colors(np.array([500.0])),
        _intensity_colors(np.array([400.0])),
    )


def test_projection_debugger_y_colors_run_red_to_violet_and_clamp():
    """Y min/max produce an unambiguous red-to-violet fixed rainbow."""
    colors = _y_colors(np.array([-20.0, -10.0, 10.0, 20.0]), -10.0, 10.0)
    np.testing.assert_array_equal(colors[0], colors[1])
    np.testing.assert_array_equal(colors[2], colors[3])
    np.testing.assert_array_equal(colors[1, 0], [0, 0, 255])
    assert colors[2, 0, 0] > colors[2, 0, 2] > colors[2, 0, 1]


def test_projection_debugger_parses_y_transformer_bounds():
    """The direct CLI accepts the same Y color contract as debug.launch.py."""
    args = _parse_args([
        '--color-transformer', 'Y',
        '--y-min-value', '-5.5',
        '--y-max-value', '6.5',
    ])
    assert args.color_transformer == 'Y'
    assert args.y_min_value == -5.5
    assert args.y_max_value == 6.5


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
        np.array([200.0]),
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


def test_debugger_combines_latest_intrinsic_with_existing_extrinsic(tmp_path):
    """A new intrinsic is used without replacing the accepted transform."""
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

    changed = deepcopy(intrinsic_data)
    changed['calibration_rms_px'] = 0.3
    changed['camera_matrix']['data'][0] = 510.0
    publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=changed, status='accepted'
    )
    camera, transform, warning = ProjectionDebugNode._load_calibration_bundle(
        object(), args, sensors
    )
    assert camera.camera_matrix[0, 0] == 510.0
    np.testing.assert_allclose(transform.rotation, np.eye(3))
    np.testing.assert_allclose(transform.translation, np.zeros(3))
    assert warning == ''
