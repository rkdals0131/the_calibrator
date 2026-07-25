"""Tests for the ROS-independent calibration home dashboard decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from the_calibrator.storage.artifacts import (
    bound_artifact,
    publish_extrinsic_run,
    publish_intrinsic_run,
)
from the_calibrator.storage.status import (
    OK,
    PipelineReport,
    required_topics,
    scan_pipeline,
    StageStatus,
)
from the_calibrator.tools import calib_home
from the_calibrator.tools import calib_home_ui as ui


def _intrinsic(rms=0.4):
    return {
        'image_width': 800,
        'image_height': 600,
        'calibration_rms_px': rms,
        'valid_image_count': 20,
        'quality_label': 'GOOD',
    }


def _extrinsic(camera):
    return {
        'source_frame': 'os_lidar',
        'target_frame': f'{camera}_cam_optical_frame',
        'image_size': [800, 600],
        'correspondence_count': 10,
        'quality': {'mean_error_px': 1.0, 'p95_error_px': 2.0},
    }


def _configs(tmp_path):
    sensors = {'storage': {'root_dir': str(tmp_path)}}
    calibration = {
        'intrinsic': {
            'min_captures': 10,
            'quality_labels': {'usable_rms_px': 1.0},
        },
        'extrinsic': {
            'quality': {'max_mean_error_px': 5.0, 'max_p95_error_px': 8.0},
        },
    }
    return sensors, calibration


def _publish_pair(tmp_path, camera):
    intrinsic = publish_intrinsic_run(
        tmp_path, camera=camera, intrinsic_data=_intrinsic(), status='accepted'
    )
    intrinsic_path = bound_artifact(
        intrinsic, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    publish_extrinsic_run(
        tmp_path,
        camera=camera,
        intrinsic_path=intrinsic_path,
        correspondences_data={'points': [[0, 0, 1, 1, 1]]},
        extrinsic_data=_extrinsic(camera),
        status='accepted',
    )


def test_scan_is_read_only_and_recommends_left_first(tmp_path, monkeypatch):
    """Repeated scans do not write and choose left intrinsic deterministically."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('environment', OK, 'test environment'),
    )
    sensors, calibration = _configs(tmp_path)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    report = scan_pipeline(sensors, calibration, check_topics=False)
    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    assert before == after
    assert report.next_command.endswith('camera:=left')
    assert 'intrinsic left' in report.next_message


def test_new_intrinsic_marks_bound_extrinsic_stale(tmp_path, monkeypatch):
    """Changing accepted intrinsic breaks the old extrinsic freshness chain."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('environment', OK, 'test environment'),
    )
    _publish_pair(tmp_path, 'left')
    _publish_pair(tmp_path, 'right')
    publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=_intrinsic(0.3), status='accepted'
    )
    sensors, calibration = _configs(tmp_path)
    report = scan_pipeline(sensors, calibration, check_topics=False)
    left_extrinsic = next(
        stage for stage in report.stages if stage.name == 'extrinsic left'
    )
    assert left_extrinsic.state == 'STALE'
    assert 'bound intrinsic' in left_extrinsic.detail
    assert report.next_command.endswith('camera:=left')


def test_required_topics_come_from_sensor_config():
    """Verification checks the configured topics, not the graph topic count."""
    sensors = {
        'images': {
            'image_transport': 'raw',
            'left': {'raw_topic': '/perception/camera/left/source/image_raw'},
            'right': {'raw_topic': '/perception/camera/right/source/image_raw'},
        },
        'lidar': {'points_topic': '/ouster/points'},
    }
    assert required_topics(sensors) == [
        '/perception/camera/left/source/image_raw',
        '/perception/camera/right/source/image_raw',
        '/ouster/points',
    ]
    assert required_topics({}) == []


def test_environment_status_does_not_require_direct_camera_devices(monkeypatch):
    """ROS-only calibration readiness is independent of /dev/video paths."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(status.importlib.util, 'find_spec', lambda _name: object())
    result = status._environment_status({
        'images': {
            'v4l2': {
                'left': {'device': '/dev/definitely-not-a-camera'},
            },
        },
    })
    assert result == StageStatus(
        'environment', OK, 'runtime dependencies available'
    )


def _report():
    """Build one synthetic pipeline report for rendering and dispatch."""
    return PipelineReport(
        (
            StageStatus('environment', OK, 'test environment'),
            StageStatus('intrinsic left', 'MISSING', 'no accepted run'),
        ),
        'Run intrinsic left: no accepted run',
        'ros2 launch the_calibrator intrinsic.launch.py camera:=left',
    )


def _reader(responses):
    """Return a scripted ascii_input replacement."""
    remaining = list(responses)

    def read(_console, _prompt):
        return remaining.pop(0) if remaining else ''

    return read


def _recording_runner(calls):
    """Return a subprocess.run replacement that records its invocations."""

    def runner(argv, **kwargs):
        calls.append((list(argv), kwargs))
        return SimpleNamespace(returncode=0)

    return runner


def test_action_catalog_keys_are_unique_and_unreserved():
    """Menu keys collide neither with each other nor with reserved keys."""
    actions = ui.action_catalog(None)
    keys = [action.key for action in actions]
    assert len(keys) == len(set(keys))
    assert not set(keys) & {'V', 'D', 'H', 'R', 'Q'}


def test_catalog_matches_status_recommended_command(tmp_path, monkeypatch):
    """Menu 1 launches the same command the status engine recommends."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('environment', OK, 'test environment'),
    )
    sensors, calibration = _configs(tmp_path)
    report = scan_pipeline(sensors, calibration, check_topics=False)
    intrinsic = next(
        action for action in ui.action_catalog(None) if action.key == '1'
    )
    assert report.next_command.startswith(' '.join(intrinsic.argv))


def test_resolve_action_preserves_config_context_for_launch_and_run():
    """Resolved tools use the same configs and output root as the dashboard."""
    intrinsic = next(
        action for action in ui.action_catalog(
            '/data', '/tmp/sensors.yaml', '/tmp/calibration.yaml'
        ) if action.key == '1'
    )
    argv = ui.resolve_action(
        intrinsic,
        'right',
        '/data',
        '/tmp/sensors.yaml',
        '/tmp/calibration.yaml',
    )
    assert argv == (
        'ros2', 'launch', 'the_calibrator', 'intrinsic.launch.py',
        'camera:=right',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/data',
    )
    focus = next(
        action for action in ui.action_catalog(None) if action.key == '5'
    )
    assert ui.resolve_action(
        focus,
        None,
        '/data',
        '/tmp/sensors.yaml',
        '/tmp/calibration.yaml',
    ) == (
        'ros2', 'run', 'the_calibrator', 'live_focus_fov',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
    )


def test_render_dashboard_shows_stages_and_next_command():
    """The rich dashboard includes stages, verdict icons, and the menu."""
    console = Console(record=True, width=200)
    ui.render_dashboard(
        console,
        _report(),
        ui.action_catalog(None),
        calib_root=Path('/data/calib'),
        config_dir=Path('/config'),
        clear=False,
    )
    text = console.export_text()
    assert 'intrinsic left' in text
    assert '❌' in text
    assert 'intrinsic.launch.py' in text
    assert '/data/calib' in text
    assert 'Quit' in text


def test_quality_report_renders_published_runs(tmp_path):
    """The V menu report shows RMS, gates, and intrinsic freshness."""
    _publish_pair(tmp_path, 'left')
    _sensors, calibration = _configs(tmp_path)
    summary = ui.quality_summary(tmp_path, calibration)
    assert summary[('left', 'intrinsic')] is not None
    assert summary[('right', 'intrinsic')] is None
    console = Console(record=True, width=200)
    ui.render_quality_report(console, summary, calibration, tmp_path)
    text = console.export_text()
    assert 'left intrinsic' in text
    assert 'RMS' in text
    assert 'GOOD' in text
    assert 'mean error' in text
    assert 'accepted latest와 일치' in text
    assert 'accepted run 없음' in text


def test_latest_debug_images_lists_newest_run_per_kind(tmp_path):
    """Debug listing finds run-local debug PNGs, including rejected runs."""
    publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic(),
        status='rejected',
        extra_artifacts={'debug/coverage_heatmap.png': b'PNG'},
    )
    entries = ui.latest_debug_images(tmp_path)
    assert len(entries) == 1
    label, path = entries[0]
    assert 'left intrinsic' in label
    assert '(rejected)' in label
    assert path.name == 'coverage_heatmap.png'
    assert path.is_file()


def test_dispatch_quit_and_rescan_do_not_run_commands(tmp_path):
    """Q ends the loop and R rescans without spawning anything."""
    calls = []
    args = calib_home._parse_args(['--no-topics'])
    configs = SimpleNamespace(
        sensors={'storage': {'root_dir': str(tmp_path)}},
        calibration={},
        package_share=tmp_path,
    )
    console = Console(record=True, width=120)
    runner = _recording_runner(calls)
    assert calib_home._dispatch(
        console, 'q', _report(), configs, args,
        reader=_reader([]), runner=runner,
    ) is False
    assert calib_home._dispatch(
        console, 'r', _report(), configs, args,
        reader=_reader([]), runner=runner,
    ) is True
    assert calls == []


def test_dispatch_menu_one_runs_launch_without_timeout(tmp_path):
    """Menu 1 resolves prompts into launch argv and runs untimed."""
    calls = []
    args = calib_home._parse_args([
        '--no-topics',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ])
    configs = SimpleNamespace(
        sensors={'storage': {'root_dir': str(tmp_path)}},
        calibration={},
        package_share=tmp_path,
    )
    console = Console(record=True, width=120)
    keep = calib_home._dispatch(
        console, '1', _report(), configs, args,
        reader=_reader(['2', 'y', '']),
        runner=_recording_runner(calls),
    )
    assert keep is True
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        'ros2', 'launch', 'the_calibrator', 'intrinsic.launch.py',
        'camera:=right',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/tmp/calib',
    ]
    assert kwargs == {'check': False}


def test_dispatch_enter_runs_recommended_command(tmp_path):
    """The bare Enter selection runs the recommended next command."""
    calls = []
    args = calib_home._parse_args([
        '--no-topics',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ])
    configs = SimpleNamespace(
        sensors={'storage': {'root_dir': str(tmp_path)}},
        calibration={},
        package_share=tmp_path,
    )
    console = Console(record=True, width=120)
    calib_home._dispatch(
        console, '', _report(), configs, args,
        reader=_reader(['y', '']),
        runner=_recording_runner(calls),
    )
    assert calls[0][0] == [
        'ros2', 'launch', 'the_calibrator', 'intrinsic.launch.py',
        'camera:=left',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/tmp/calib',
    ]


def test_report_json_round_trips():
    """The JSON report parses and keeps stages plus the next action."""
    parsed = json.loads(calib_home.report_json(_report()))
    assert parsed['next_command'].endswith('camera:=left')
    assert parsed['stages'][0] == {
        'name': 'environment',
        'state': 'OK',
        'detail': 'test environment',
    }
