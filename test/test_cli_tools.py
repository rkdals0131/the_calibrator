"""Tests for separated command-line calibration tools."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

from the_calibrator.calibration.extrinsic import Correspondence
from the_calibrator.calibration.intrinsic import camera_info_yaml, IntrinsicResult
from the_calibrator.calibration.projection import CameraModel, project_points, Transform
from the_calibrator.extrinsic.session import ExtrinsicSession
from the_calibrator.storage.artifacts import load_latest_run, publish_intrinsic_run
from the_calibrator.storage.yaml_io import read_yaml
from the_calibrator.tools import extrinsic_calibrator
from the_calibrator.tools import intrinsic_calibrator
from the_calibrator.tools.extrinsic_calibrator import (
    _load_correspondences,
    _mouse_wheel_delta,
    _nearest_projected_point,
    _prepare_solution,
    _publish_solution,
    _selection_marker,
    _write_correspondences,
)


def test_extrinsic_solve_publishes_accepted_immutable_run(tmp_path):
    """Reviewed quality-passing output advances the accepted latest pointer."""
    camera = CameraModel.from_values(800, 600, 500.0, 500.0, 400.0, 300.0)
    intrinsic = IntrinsicResult(camera, 0.1, 12, (800, 600))
    intrinsic_run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=camera_info_yaml(intrinsic, 'left_camera'),
        status='accepted',
    )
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
    args = extrinsic_calibrator._parse_args(['--camera', 'left'])
    session = ExtrinsicSession(
        'left', (800, 600), 'os_lidar', 'left_cam_optical_frame', 0.05
    )
    session.correspondences.extend(correspondences)
    sensors = {
        'storage': {'root_dir': str(tmp_path)},
        'images': {'left': {'optical_frame': 'left_cam_optical_frame'}},
        'lidar': {'expected_cloud_frame': 'os_lidar'},
        'sync': {'slop_sec': 0.05},
    }
    calibration = {
        'extrinsic': {
            'min_correspondences': 6,
            'quality': {
                'max_mean_error_px': 5.0,
                'max_p95_error_px': 8.0,
                'min_inlier_ratio': 0.7,
                'min_positive_depth_ratio': 1.0,
            },
        },
    }
    prepared, intrinsic_path, _camera = _prepare_solution(
        args, sensors, calibration, session
    )
    assert prepared.passes_quality
    output = _publish_solution(
        args, sensors, session, prepared, intrinsic_path, accept=True
    )
    data = read_yaml(output)
    matrix = np.asarray(data['T_camera_optical_from_lidar'])
    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-5)
    assert data['source_frame'] == 'os_lidar'
    assert data['target_frame'] == 'left_cam_optical_frame'
    latest = load_latest_run(tmp_path, 'left', 'extrinsic')
    assert latest.directory == output.parent
    assert latest.manifest['intrinsic_sha256'] == intrinsic_run.manifest['intrinsic_sha256']
    newer_intrinsic = IntrinsicResult(camera, 0.2, 13, (800, 600))
    publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=camera_info_yaml(newer_intrinsic, 'left_camera'),
        status='accepted',
    )
    with pytest.raises(ValueError, match='stale or unaccepted intrinsic'):
        _publish_solution(
            args, sensors, session, prepared, intrinsic_path, accept=True
        )
    candidate = _publish_solution(
        args, sensors, session, prepared, intrinsic_path, accept=False
    )
    assert read_yaml(candidate)['status'] == 'candidate'


def test_extrinsic_review_pages_keep_points_on_their_capture_image():
    """Each review shot draws only its own correspondences; resume gets no overlay."""
    camera = CameraModel.from_values(100, 100, 50.0, 50.0, 50.0, 50.0)
    session = ExtrinsicSession(
        'left', (100, 100), 'os_lidar', 'left_cam_optical_frame', 0.05
    )
    for stamp, uv, xyz in (
        (1.0, (20.0, 20.0), (-0.6, -0.6, 1.0)),
        (2.0, (80.0, 80.0), (0.6, 0.6, 1.0)),
    ):
        session.append_sample(
            image_points=[uv],
            cloud_points=[xyz],
            image_size=(100, 100),
            image_frame='left_cam_optical_frame',
            cloud_frame='os_lidar',
            image_stamp_sec=stamp,
            cloud_stamp_sec=stamp,
            image=np.zeros((100, 100, 3), dtype=np.uint8),
        )
    solution = SimpleNamespace(
        transform=Transform.identity(),
        errors_px=np.array([1.0, 2.0]),
    )
    pages = extrinsic_calibrator._review_pages(
        camera, session, SimpleNamespace(solution=solution)
    )
    assert [label for label, _page in pages] == [
        'shot 1 (1 points)',
        'shot 2 (1 points)',
        'coverage/residual heatmap',
    ]
    assert np.count_nonzero(pages[0][1][20, 20])
    assert not np.count_nonzero(pages[0][1][80, 80])
    assert np.count_nonzero(pages[1][1][80, 80])
    assert not np.count_nonzero(pages[1][1][20, 20])

    resumed = ExtrinsicSession(
        'left', (100, 100), 'os_lidar', 'left_cam_optical_frame', 0.05,
        correspondences=list(session.correspondences),
    )
    resumed_pages = extrinsic_calibrator._review_pages(
        camera, resumed, SimpleNamespace(solution=solution)
    )
    assert resumed_pages[0][0] == 'resumed points (no source image)'


def test_tool_modules_import():
    """All console script modules import without executing their workflows."""
    modules = [
        'the_calibrator.tools.calib_home',
        'the_calibrator.tools.calib_home_ui',
        'the_calibrator.tools.intrinsic_calibrator',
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


def test_intrinsic_cli_has_only_ros_image_input():
    """Intrinsic no longer exposes direct camera source or setting overrides."""
    args = intrinsic_calibrator._parse_args([])
    assert args.camera == 'left'
    assert args.target == 'checkerboard'
    for name in ('source', 'device', 'width', 'height', 'fps', 'fourcc',
                 'exposure', 'gain'):
        assert not hasattr(args, name)


def test_intrinsic_uses_neutral_topic_key_for_right_storage(monkeypatch):
    """The selected side names the artifact, not the bench capture topic."""
    seen = []

    def fail_after_recording(_sensors, topic_key):
        seen.append(topic_key)
        raise RuntimeError('stop after source selection')

    monkeypatch.setattr(intrinsic_calibrator.rclpy, 'init', lambda args=None: None)
    monkeypatch.setattr(intrinsic_calibrator.rclpy, 'ok', lambda: False)
    monkeypatch.setattr(intrinsic_calibrator.cv2, 'destroyAllWindows', lambda: None)
    monkeypatch.setattr(
        intrinsic_calibrator, 'IntrinsicImageNode', fail_after_recording
    )
    args = intrinsic_calibrator._parse_args(['--camera', 'right'])
    configs = SimpleNamespace(sensors={})

    with pytest.raises(RuntimeError, match='stop after source selection'):
        intrinsic_calibrator._run_ros(args, configs, None, None, None)

    assert args.camera == 'right'
    assert seen == ['camera']


def test_intrinsic_save_publishes_selected_side(monkeypatch, tmp_path):
    """The selected side stores only views retained by the final solve."""
    camera = CameraModel.from_values(
        800, 600, 500.0, 500.0, 400.0, 300.0
    )
    result = IntrinsicResult(
        camera=camera,
        rms_px=0.1,
        valid_image_count=1,
        image_size=(800, 600),
        quality_label='GOOD',
        per_view_errors_px=(2.0, 0.1),
        removed_capture_indices=(0,),
    )
    physical = SimpleNamespace(as_yaml=lambda: {'valid': True})
    candidate = SimpleNamespace(
        name='k3_fixed',
        result=result,
        physical=physical,
        as_yaml=lambda: {'name': 'k3_fixed'},
    )
    selection = SimpleNamespace(
        selected=candidate,
        candidates=(candidate,),
        accepted=True,
        reason='test selection',
        as_yaml=lambda: {'selected_model': 'k3_fixed'},
    )
    captured = {}

    monkeypatch.setattr(
        intrinsic_calibrator,
        'calibrate_intrinsic_candidates',
        lambda *_args, **_kwargs: selection,
    )
    monkeypatch.setattr(
        intrinsic_calibrator,
        'camera_info_yaml',
        lambda _result, name: {
            'camera_name': name,
            'calibration_rms_px': 0.1,
            'valid_image_count': 1,
        },
    )
    monkeypatch.setattr(
        intrinsic_calibrator,
        'corner_coverage_heatmap',
        lambda *_args: {'counts': [[1]]},
    )
    monkeypatch.setattr(
        intrinsic_calibrator, 'reprojection_stats', lambda _values: None
    )
    monkeypatch.setattr(
        intrinsic_calibrator, 'intrinsic_std_summary', lambda *_args: {}
    )
    monkeypatch.setattr(
        intrinsic_calibrator, 'intrinsic_debug_artifacts', lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        intrinsic_calibrator,
        '_coverage_snapshot',
        lambda *_args: (
            {'counts': [[1]]},
            SimpleNamespace(ready=True, sector_coverage=None),
        ),
    )

    def publish(root, **kwargs):
        captured.update({'root': root, **kwargs})
        return SimpleNamespace(directory=tmp_path / 'runs' / 'right-run')

    monkeypatch.setattr(intrinsic_calibrator, 'publish_intrinsic_run', publish)
    args = intrinsic_calibrator._parse_args(['--camera', 'right'])
    session = intrinsic_calibrator.CaptureSession(
        corners=[
            np.zeros((4, 1, 2), dtype=np.float32),
            np.ones((4, 1, 2), dtype=np.float32),
        ],
        ids=[
            np.arange(4, dtype=np.int32).reshape(-1, 1),
            np.arange(4, dtype=np.int32).reshape(-1, 1),
        ],
        frames=[
            np.zeros((20, 20, 3), dtype=np.uint8),
            np.ones((20, 20, 3), dtype=np.uint8),
        ],
        source_capture_indices=[55, 56],
        image_size=(800, 600),
    )
    calibration = {
        'intrinsic': {
            'min_captures': 1,
            'quality_labels': {'usable_rms_px': 1.0},
            'save_capture_frames': True,
        },
        'checkerboard': {'squares_x': 9, 'squares_y': 10},
    }

    path, _result = intrinsic_calibrator._save(
        args,
        {'storage': {'root_dir': str(tmp_path)}},
        calibration,
        object(),
        session,
    )

    assert captured['camera'] == 'right'
    assert captured['intrinsic_data']['camera_name'] == 'right_camera'
    assert captured['intrinsic_data']['outlier_removed_capture_indices'] == [55]
    assert captured['intrinsic_data']['captured_frame_count'] == 1
    with np.load(io.BytesIO(captured['extra_artifacts']['observations.npz'])) as obs:
        np.testing.assert_array_equal(obs['source_capture_indices'], [56])
    assert 'captures/001.png' in captured['extra_artifacts']
    assert 'captures/002.png' not in captured['extra_artifacts']
    assert path.name == 'intrinsic.yaml'


def test_intrinsic_capture_detects_only_the_selected_full_frame(monkeypatch):
    """Space capture runs the accurate detector once on the displayed source."""
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    frame[123, 456] = (7, 8, 9)
    corners = np.array([
        [[100.0, 100.0]],
        [[200.0, 100.0]],
        [[100.0, 200.0]],
        [[200.0, 200.0]],
    ], dtype=np.float32)
    ids = np.arange(4, dtype=np.int32).reshape(-1, 1)

    class Detector:
        calls = 0

        def detect(self, image):
            self.calls += 1
            assert image.shape == (600, 800, 3)
            np.testing.assert_array_equal(image[123, 456], [7, 8, 9])
            return SimpleNamespace(
                charuco_corners=corners,
                charuco_ids=ids,
            )

    pose = intrinsic_calibrator.CharucoPose(0.5, 0.5, 0.2, 15.0, 1.5)
    accepted = intrinsic_calibrator.CaptureGateResult(
        True,
        'ready to capture',
        corner_count=4,
        blur_laplacian=100.0,
        pose=pose,
    )
    monkeypatch.setattr(
        intrinsic_calibrator,
        'evaluate_capture',
        lambda *_args, **_kwargs: accepted,
    )
    detector = Detector()
    session = intrinsic_calibrator.CaptureSession()
    display_state = {'show_hud': True}

    done = intrinsic_calibrator._handle_key(
        SimpleNamespace(),
        SimpleNamespace(),
        object(),
        frame,
        detector,
        object(),
        session,
        lambda _message: None,
        ord(' '),
        {},
        {},
        display_state,
    )

    assert not done
    assert detector.calls == 1
    assert session.image_size == (800, 600)
    assert len(session.frames) == 1
    np.testing.assert_array_equal(session.frames[0], frame)
    assert display_state['capture_gate'] is accepted


def test_extrinsic_cli_has_only_synchronized_ros_input():
    """Extrinsic no longer exposes V4L2 or latest-cloud capture controls."""
    args = extrinsic_calibrator._parse_args([
        '--camera', 'right',
    ])
    assert args.camera == 'right'
    for name in ('source', 'device', 'width', 'height', 'fps', 'fourcc',
                 'exposure', 'gain', 'cloud_accumulation_frames'):
        assert not hasattr(args, name)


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
