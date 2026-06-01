"""Tests for separated command-line calibration tools."""

from types import SimpleNamespace

import numpy as np

from the_calibrator.calibration.extrinsic import Correspondence
from the_calibrator.calibration.intrinsic import camera_info_yaml, IntrinsicResult
from the_calibrator.calibration.projection import CameraModel, project_points, Transform
from the_calibrator.storage.yaml_io import read_yaml, write_yaml
from the_calibrator.tools import extrinsic_calibrator
from the_calibrator.tools import intrinsic_calibrator
from the_calibrator.tools.extrinsic_calibrator import (
    _load_correspondences,
    _mouse_wheel_delta,
    _nearest_projected_point,
    _selection_marker,
    _solve,
    _write_correspondences,
)


def test_extrinsic_solve_uses_latest_flat_calibration_files(tmp_path):
    """Extrinsic solve reads latest flat YAML inputs and writes a transform."""
    camera = CameraModel.from_values(800, 600, 500.0, 500.0, 400.0, 300.0)
    intrinsic = IntrinsicResult(camera, 0.1, 12, (800, 600))
    write_yaml(tmp_path / 'left_intrinsic_20260101_000000000000.yaml',
               camera_info_yaml(intrinsic, 'left_camera'))
    write_yaml(tmp_path / 'left_intrinsic_20260101_000001000000.yaml',
               camera_info_yaml(intrinsic, 'left_camera'))
    points = np.array([
        [-0.5, -0.3, 3.0],
        [0.5, -0.3, 3.2],
        [-0.5, 0.3, 3.4],
        [0.5, 0.3, 3.6],
        [0.0, 0.0, 4.0],
        [0.2, -0.4, 4.2],
        [-0.2, 0.4, 4.4],
    ])
    uv, mask = project_points(points, camera, Transform.identity())
    assert mask.all()
    correspondences = [
        Correspondence(idx + 1, tuple(image_uv), tuple(point_xyz))
        for idx, (image_uv, point_xyz) in enumerate(zip(uv, points))
    ]
    _write_correspondences(tmp_path / 'left_correspondences.yaml', correspondences)
    args = extrinsic_calibrator._parse_args(['--camera', 'left'])
    output = _solve(args, {'storage': {'root_dir': str(tmp_path)}})
    data = read_yaml(output)
    matrix = np.asarray(data['T_camera_optical_from_lidar'])
    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-5)
    assert data['intrinsic_path'].endswith(
        'left_intrinsic_20260101_000001000000.yaml'
    )
    assert output.name.startswith('left_extrinsic_')


def test_tool_modules_import():
    """All console script modules import without executing their workflows."""
    modules = [
        'the_calibrator.tools.fov_simulator',
        'the_calibrator.tools.intrinsic_calibrator',
        'the_calibrator.tools.live_focus_fov',
        'the_calibrator.tools.projection_debugger',
    ]
    for module in modules:
        __import__(module)


def test_intrinsic_save_key_debounce(monkeypatch):
    """Repeated save key events inside the cooldown are ignored."""
    now = {'value': 10.0}
    monkeypatch.setattr(intrinsic_calibrator.time, 'monotonic',
                        lambda: now['value'])
    state = {}
    assert intrinsic_calibrator._key_allowed(ord('s'), state)
    now['value'] += intrinsic_calibrator.SAVE_KEY_COOLDOWN_SEC / 2.0
    assert not intrinsic_calibrator._key_allowed(ord('s'), state)
    now['value'] += intrinsic_calibrator.SAVE_KEY_COOLDOWN_SEC
    assert intrinsic_calibrator._key_allowed(ord('s'), state)


def test_intrinsic_cli_defaults_to_v4l2_source():
    """Intrinsic launch-first entry uses direct V4L2 capture by default."""
    args = intrinsic_calibrator._parse_args([])
    assert args.source == 'v4l2'


def test_extrinsic_cli_accepts_v4l2_source_overrides():
    """Extrinsic can select direct V4L2 image capture from launch/CLI."""
    args = extrinsic_calibrator._parse_args([
        '--camera', 'right',
        '--source', 'v4l2',
        '--device', '/dev/video2',
        '--width', '1600',
        '--height', '1200',
        '--fps', '20',
        '--fourcc', 'MJPG',
        '--exposure', '156',
        '--gain', '0',
    ])
    assert args.camera == 'right'
    assert args.source == 'v4l2'
    assert args.device == '/dev/video2'
    assert args.width == 1600
    assert args.height == 1200
    assert args.fps == 20.0
    assert args.fourcc == 'MJPG'
    assert args.exposure == 156
    assert args.gain == 0


def test_intrinsic_default_output_is_flat_timestamp_yaml(tmp_path):
    """Intrinsic default output uses flat timestamped YAML files."""
    output = intrinsic_calibrator._default_output(
        {'storage': {'root_dir': str(tmp_path)}}, 'left'
    )
    assert output.parent == tmp_path
    assert output.name.startswith('left_intrinsic_')
    assert output.suffix == '.yaml'


def test_extrinsic_mouse_wheel_delta_fallback(monkeypatch):
    """Mouse-wheel zoom works on OpenCV builds without getMouseWheelDelta."""
    monkeypatch.delattr(extrinsic_calibrator.cv2, 'getMouseWheelDelta',
                        raising=False)
    assert _mouse_wheel_delta(120 << 16) == 120
    assert _mouse_wheel_delta((0xFFFF & -120) << 16) == -120


def test_extrinsic_picker_selects_nearest_projected_point():
    """Custom Open3D picker maps mouse pixels to nearest projected point."""
    params = SimpleNamespace(
        intrinsic=SimpleNamespace(
            intrinsic_matrix=np.array([
                [100.0, 0.0, 50.0],
                [0.0, 100.0, 50.0],
                [0.0, 0.0, 1.0],
            ]),
            width=100,
            height=100,
        ),
        extrinsic=np.eye(4),
    )
    points = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    assert _nearest_projected_point(points, params, 51.0, 50.0) == 0
    assert _nearest_projected_point(points, params, 70.0, 50.0) == 1
    assert _nearest_projected_point(points, params, 5.0, 5.0) is None


def test_extrinsic_picker_marker_is_small():
    """Custom selected-point marker stays bounded instead of Open3D's huge marker."""
    points = np.array([[0.0, 0.0, 1.0], [2.0, 4.0, 7.0]])
    marker = _selection_marker(points, [0])
    marker_points = np.asarray(marker.points)
    span = marker_points.max(axis=0) - marker_points.min(axis=0)
    assert np.max(span) <= 0.5


def test_extrinsic_correspondence_yaml_is_simple_latest_rows(tmp_path):
    """Latest correspondences are stored as [x, y, z, u, v] rows."""
    path = tmp_path / 'left_correspondences.yaml'
    _write_correspondences(path, [
        Correspondence(1, (10.0, 20.0), (1.0, 2.0, 3.0)),
        Correspondence(2, (30.0, 40.0), (4.0, 5.0, 6.0)),
    ])
    data = read_yaml(path)
    assert data == {
        'columns': ['x', 'y', 'z', 'u', 'v'],
        'points': [
            [1.0, 2.0, 3.0, 10.0, 20.0],
            [4.0, 5.0, 6.0, 30.0, 40.0],
        ],
    }
    loaded = _load_correspondences(path)
    assert loaded[1].lidar_xyz == (4.0, 5.0, 6.0)
    assert loaded[1].image_uv == (30.0, 40.0)
