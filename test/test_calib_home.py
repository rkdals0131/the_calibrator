"""Tests for the ROS-independent calibration home dashboard decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from the_calibrator.storage.artifacts import (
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


def _configs(tmp_path):
    sensors = {
        'storage': {'root_dir': str(tmp_path)},
        'images': {
            'image_transport': 'compressed',
            'camera': {
                'compressed_topic': (
                    '/the_calibrator/camera/image_raw/compressed'
                ),
            },
        },
    }
    calibration = {
        'intrinsic': {
            'default_target': 'checkerboard',
            'min_captures': 10,
            'quality_labels': {'usable_rms_px': 1.0},
        },
    }
    return sensors, calibration


def test_scan_is_read_only_and_recommends_generic_intrinsic(tmp_path, monkeypatch):
    """Repeated scans do not write and recommend the neutral camera workflow."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('실행 환경', OK, '테스트 환경'),
    )
    sensors, calibration = _configs(tmp_path)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    report = scan_pipeline(
        sensors,
        calibration,
        check_topics=False,
        device='/dev/video6',
        target='checkerboard',
    )
    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    assert before == after
    assert report.next_command.endswith(
        'device:=/dev/video6 target:=checkerboard'
    )
    assert 'camera 카메라 인트린직' in report.next_message


def test_accepted_generic_intrinsic_completes_current_hmi_stage(
    tmp_path, monkeypatch
):
    """The current HMI stops at the accepted neutral intrinsic artifact."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('실행 환경', OK, '테스트 환경'),
    )
    publish_intrinsic_run(
        tmp_path,
        camera='camera',
        intrinsic_data=_intrinsic(0.3),
        status='accepted',
    )
    sensors, calibration = _configs(tmp_path)
    report = scan_pipeline(sensors, calibration, check_topics=False)
    intrinsic = next(
        stage
        for stage in report.stages
        if stage.name == 'camera 카메라 인트린직'
    )
    assert intrinsic.state == OK
    assert intrinsic.detail == 'RMS 0.300px / 유효 촬영 20장'
    assert report.next_message.startswith('카메라 인트린직 결과가 준비')


def test_required_topics_come_from_sensor_config():
    """Verification checks the configured topics, not the graph topic count."""
    sensors = {
        'images': {
            'image_transport': 'raw',
            'camera': {'raw_topic': '/the_calibrator/camera/image_raw'},
        },
    }
    assert required_topics(sensors) == ['/the_calibrator/camera/image_raw']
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
        '실행 환경', OK, '필요한 프로그램이 준비됨'
    )


def _report():
    """Build one synthetic pipeline report for rendering and dispatch."""
    return PipelineReport(
        (
            StageStatus('실행 환경', OK, '테스트 환경'),
            StageStatus(
                'camera 카메라 인트린직',
                'MISSING',
                '승인된 결과가 아직 없음',
            ),
        ),
        'camera 카메라 인트린직을 측정하세요: 승인된 결과가 아직 없음',
        'ros2 launch the_calibrator intrinsic_bringup.launch.py '
        'device:=/dev/video2 target:=checkerboard',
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
        lambda _sensors: StageStatus('실행 환경', OK, '테스트 환경'),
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
        '/dev/video6',
        'charuco',
        '/data',
        '/tmp/sensors.yaml',
        '/tmp/calibration.yaml',
    )
    assert argv == (
        'ros2', 'launch', 'the_calibrator', 'intrinsic_bringup.launch.py',
        'device:=/dev/video6',
        'target:=charuco',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/data',
    )

    extrinsic = next(
        action for action in ui.action_catalog(None) if action.key == '2'
    )
    assert ui.resolve_action(
        extrinsic,
        camera='right',
        calib_dir='/data',
        sensors_config='/tmp/sensors.yaml',
        calibration_config='/tmp/calibration.yaml',
    ) == (
        'ros2', 'launch', 'the_calibrator', 'extrinsic.launch.py',
        'camera:=right',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/data',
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
    assert 'camera 카메라 인트린직' in text
    assert '❌' in text
    assert '현재 상태' in text
    assert '다음 행동' in text
    assert '/data/calib' in text
    assert '종료' in text


def test_quality_report_renders_published_runs(tmp_path):
    """The V menu report shows the neutral camera intrinsic statistics."""
    publish_intrinsic_run(
        tmp_path,
        camera='camera',
        intrinsic_data=_intrinsic(),
        status='accepted',
    )
    _sensors, calibration = _configs(tmp_path)
    summary = ui.quality_summary(tmp_path, calibration)
    assert summary[('camera', 'intrinsic')] is not None
    console = Console(record=True, width=200)
    ui.render_quality_report(console, summary, calibration, tmp_path)
    text = console.export_text()
    assert 'camera 카메라 인트린직' in text
    assert 'RMS' in text
    assert 'GOOD' in text


def test_latest_debug_images_lists_newest_run_per_kind(tmp_path):
    """Debug listing finds run-local debug PNGs, including rejected runs."""
    publish_intrinsic_run(
        tmp_path,
        camera='camera',
        intrinsic_data=_intrinsic(),
        status='rejected',
        extra_artifacts={'debug/coverage_heatmap.png': b'PNG'},
    )
    entries = ui.latest_debug_images(tmp_path)
    assert len(entries) == 1
    label, path = entries[0]
    assert 'camera intrinsic' in label
    assert '(rejected)' in label
    assert path.name == 'coverage_heatmap.png'
    assert path.is_file()


def test_debug_images_follow_manifest_after_nested_folder_rename(tmp_path):
    """Debug discovery uses recursive manifests and stable run IDs."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='camera',
        intrinsic_data=_intrinsic(),
        status='rejected',
        run_id='stable-camera-run',
        extra_artifacts={'debug/coverage_heatmap.png': b'PNG'},
    )
    renamed = tmp_path / 'runs' / 'manual' / 'renamed-folder'
    renamed.parent.mkdir()
    run.directory.rename(renamed)

    entries = ui.latest_debug_images(tmp_path)

    assert len(entries) == 1
    assert 'stable-camera-run' in entries[0][0]
    assert entries[0][1] == renamed / 'debug' / 'coverage_heatmap.png'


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


def test_dispatch_menu_one_runs_launch_without_timeout(tmp_path, monkeypatch):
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
    monkeypatch.setattr(
        ui,
        'capture_devices',
        lambda: (
            ('/dev/video2', 'test camera'),
            ('/dev/video6', 'test camera 2'),
        ),
    )
    keep = calib_home._dispatch(
        console, '1', _report(), configs, args,
        reader=_reader(['2', '2', 'y', '']),
        runner=_recording_runner(calls),
    )
    assert keep is True
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        'ros2', 'launch', 'the_calibrator', 'intrinsic_bringup.launch.py',
        'device:=/dev/video6',
        'target:=charuco',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/tmp/calib',
    ]
    assert kwargs == {'check': False}


def test_dispatch_menu_two_selects_camera_and_runs_extrinsic(tmp_path):
    """Menu 2 launches camera-LiDAR extrinsic for the selected camera."""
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
        console,
        '2',
        _report(),
        configs,
        args,
        reader=_reader(['2', 'y', '']),
        runner=_recording_runner(calls),
    )

    assert keep is True
    assert calls[0][0] == [
        'ros2', 'launch', 'the_calibrator', 'extrinsic.launch.py',
        'camera:=right',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/tmp/calib',
    ]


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
        'ros2', 'launch', 'the_calibrator', 'intrinsic_bringup.launch.py',
        'device:=/dev/video2',
        'target:=checkerboard',
        'sensors_config:=/tmp/sensors.yaml',
        'calibration_config:=/tmp/calibration.yaml',
        'calib_dir:=/tmp/calib',
    ]


def test_report_json_round_trips():
    """The JSON report parses and keeps stages plus the next action."""
    parsed = json.loads(calib_home.report_json(_report()))
    assert parsed['next_command'].endswith(
        'device:=/dev/video2 target:=checkerboard'
    )
    assert parsed['stages'][0] == {
        'name': '실행 환경',
        'state': 'OK',
        'detail': '테스트 환경',
    }
