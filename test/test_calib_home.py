"""Tests for the ROS-independent calibration home dashboard decisions."""

import json
from pathlib import Path
import signal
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
    scan_runtime_stages,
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
            'left': {
                'compressed_topic': '/camera/left/image/compressed',
            },
            'right': {
                'compressed_topic': '/camera/right/image/compressed',
            },
        },
        'lidar': {'points_topic': '/ouster/points'},
    }
    calibration = {
        'intrinsic': {
            'default_target': 'checkerboard',
            'min_captures': 10,
            'quality_labels': {'usable_rms_px': 1.0},
        },
    }
    return sensors, calibration


def test_scan_is_read_only_and_recommends_left_intrinsic(tmp_path, monkeypatch):
    """Repeated scans do not write and recommend the first left-side result."""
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
        target='checkerboard',
    )
    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    assert before == after
    assert report.next_command == (
        'intrinsic_calibrator --target checkerboard --camera left'
    )
    assert 'left 카메라 인트린직' in report.next_message


def test_accepted_left_intrinsic_advances_to_right_intrinsic(
    tmp_path, monkeypatch
):
    """The recommendation ladder advances from left to right intrinsic."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('실행 환경', OK, '테스트 환경'),
    )
    publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic(0.3),
        status='accepted',
    )
    sensors, calibration = _configs(tmp_path)
    report = scan_pipeline(sensors, calibration, check_topics=False)
    intrinsic = next(
        stage
        for stage in report.stages
        if stage.name == 'left 카메라 인트린직'
    )
    assert intrinsic.state == OK
    assert intrinsic.detail == 'RMS 0.300px / 유효 촬영 20장'
    assert report.next_message.startswith('right 카메라 인트린직을 측정')
    assert report.next_command.endswith('--camera right')


def test_targetless_nid_extrinsic_does_not_invent_pixel_error(tmp_path):
    """Accepted targetless runs report their native metric and stay current."""
    intrinsic = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic(0.3),
        status='accepted',
    )
    intrinsic_path = bound_artifact(
        intrinsic, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    publish_extrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_path=intrinsic_path,
        correspondences_data={
            'applicable': False,
            'reason': 'targetless NID registration',
        },
        extrinsic_data={
            'source_frame': 'os_lidar',
            'target_frame': 'left_cam_optical_frame',
            'image_size': [800, 600],
            'correspondence_count': 0,
            'T_camera_optical_from_lidar': [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            'quality': {
                'metric': 'normalized_information_distance',
                'bag_count': 5,
            },
        },
        status='accepted',
    )
    sensors, calibration = _configs(tmp_path)

    report = scan_pipeline(sensors, calibration, check_topics=False)
    extrinsic = next(
        stage for stage in report.stages
        if stage.name == 'left 카메라-LiDAR 익스트린직'
    )

    assert extrinsic.state == OK
    assert extrinsic.detail == 'targetless NID / 5개 bag'


def test_required_topics_come_from_sensor_config():
    """Verification checks the configured topics, not the graph topic count."""
    sensors = {
        'images': {
            'image_transport': 'raw',
            'left': {'raw_topic': '/camera/left/image'},
            'right': {'raw_topic': '/camera/right/image'},
        },
        'lidar': {'points_topic': '/ouster/points'},
    }
    assert required_topics(sensors) == [
        '/camera/left/image',
        '/camera/right/image',
        '/ouster/points',
    ]
    assert required_topics({}) == []


def test_topic_publisher_count_reads_the_ros_graph_contract(monkeypatch):
    """Duplicate-driver gating uses publisher count, not topic-name presence."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status.subprocess,
        'run',
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout='Type: sensor_msgs/msg/Image\nPublisher count: 2\n'
            'Subscription count: 1\n',
            stderr='',
        ),
    )

    assert status.topic_publisher_count('/camera/image') == (2, None)


def test_topic_publisher_count_treats_unknown_topic_as_unused(monkeypatch):
    """An absent topic is available for the hub-owned camera publisher."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status.subprocess,
        'run',
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout='',
            stderr="Unknown topic '/camera/image'\n",
        ),
    )

    assert status.topic_publisher_count('/camera/image') == (0, None)


def test_runtime_scan_reports_devices_camera_topics_and_lidar(monkeypatch):
    """One runtime scan distinguishes devices, both images, and LiDAR."""
    import the_calibrator.storage.status as status

    sensors, _calibration = _configs(Path('/tmp/calib'))
    monkeypatch.setattr(
        ui, 'capture_devices', lambda: (('/dev/video2', 'camera'),)
    )
    monkeypatch.setattr(
        status,
        'visible_topics',
        lambda _sensors, timeout_sec=1.0: (
            frozenset({'/camera/left/image/compressed'}), None
        ),
    )

    stages = scan_runtime_stages(sensors)

    assert [stage.name for stage in stages] == [
        '카메라 장치', '카메라 토픽', 'LiDAR 토픽'
    ]
    assert [stage.state for stage in stages] == ['OK', 'MISSING', 'MISSING']
    assert stages[2].detail == 'LiDAR 드라이버를 별도 터미널에서 실행하세요'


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
                'left 카메라 인트린직',
                'MISSING',
                '승인된 결과가 아직 없음',
            ),
        ),
        'left 카메라 인트린직을 측정하세요: 승인된 결과가 아직 없음',
        'intrinsic_calibrator --target checkerboard --camera left',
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


class _FakeProcess:
    """Minimal Popen stand-in for owned camera-driver lifecycle tests."""

    def __init__(self, returncode=None, pid=987654):
        self.returncode = returncode
        self.pid = pid
        self.wait_calls = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        return self.returncode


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


def test_resolve_action_preserves_config_context_for_console_scripts():
    """Resolved tools use the same configs and output root as the dashboard."""
    intrinsic = next(
        action for action in ui.action_catalog(
            '/data', '/tmp/sensors.yaml', '/tmp/calibration.yaml'
        ) if action.key == '1'
    )
    argv = ui.resolve_action(
        intrinsic,
        device='/dev/video6',
        target='charuco',
        camera='right',
        calib_dir='/data',
        sensors_config='/tmp/sensors.yaml',
        calibration_config='/tmp/calibration.yaml',
    )
    assert argv == (
        'intrinsic_calibrator',
        '--target', 'charuco',
        '--camera', 'right',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/data',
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
        'extrinsic_calibrator', '--camera', 'right',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/data',
    )

    diagnostic = next(
        action for action in ui.action_catalog(None) if action.key == '3'
    )
    assert ui.resolve_action(
        diagnostic,
        camera='left',
        calib_dir='/data',
        sensors_config='/tmp/sensors.yaml',
        calibration_config='/tmp/calibration.yaml',
    ) == (
        'projection_diagnostic', 'capture', '--camera', 'left',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/data',
    )


def test_extrinsic_action_uses_console_script_beside_running_hub(
    tmp_path, monkeypatch
):
    """A ros2-run hub finds its sibling package console script directly."""
    install_dir = tmp_path / 'lib' / 'the_calibrator'
    install_dir.mkdir(parents=True)
    hub = install_dir / 'calib_home'
    extrinsic = install_dir / 'extrinsic_calibrator'
    hub.touch(mode=0o755)
    extrinsic.touch(mode=0o755)
    monkeypatch.setattr(calib_home.sys, 'argv', [str(hub)])

    assert calib_home._resolve_sibling_console_script((
        'extrinsic_calibrator', '--camera', 'right'
    )) == (
        str(extrinsic), '--camera', 'right'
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
    assert 'left 카메라 인트린직' in text
    assert '❌' in text
    assert '현재 상태' in text
    assert '다음 행동' in text
    assert '/data/calib' in text
    assert '종료' in text


def test_quality_report_renders_published_runs(tmp_path):
    """The V menu report shows only left/right intrinsic statistics."""
    publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic(),
        status='accepted',
    )
    _sensors, calibration = _configs(tmp_path)
    summary = ui.quality_summary(tmp_path, calibration)
    assert summary[('left', 'intrinsic')] is not None
    assert ('camera', 'intrinsic') not in summary
    console = Console(record=True, width=200)
    ui.render_quality_report(console, summary, calibration, tmp_path)
    text = console.export_text()
    assert 'left 카메라 인트린직' in text
    assert 'RMS' in text
    assert 'GOOD' in text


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


def test_debug_images_follow_manifest_after_nested_folder_rename(tmp_path):
    """Debug discovery uses recursive manifests and stable run IDs."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='right',
        intrinsic_data=_intrinsic(),
        status='rejected',
        run_id='stable-right-run',
        extra_artifacts={'debug/coverage_heatmap.png': b'PNG'},
    )
    renamed = tmp_path / 'runs' / 'manual' / 'renamed-folder'
    renamed.parent.mkdir()
    run.directory.rename(renamed)

    entries = ui.latest_debug_images(tmp_path)

    assert len(entries) == 1
    assert 'stable-right-run' in entries[0][0]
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


def test_dispatch_menu_one_runs_direct_console_script(tmp_path, monkeypatch):
    """Menu 1 owns a camera and directly runs the intrinsic console script."""
    calls = []
    driver_calls = []
    args = calib_home._parse_args([
        '--no-topics',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ])
    sensors, calibration = _configs(tmp_path)
    configs = SimpleNamespace(
        sensors=sensors,
        calibration=calibration,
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
    monkeypatch.setattr(
        calib_home,
        'topic_publisher_count',
        lambda _topic, timeout_sec=1.0: (1, None),
    )

    def start_driver(argv, **kwargs):
        driver_calls.append((list(argv), kwargs))
        return _FakeProcess()

    keep = calib_home._dispatch(
        console, '1', _report(), configs, args,
        reader=_reader(['2', '2', '2', 'y', '']),
        runner=_recording_runner(calls),
        driver_starter=start_driver,
    )
    assert keep is True
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == [
        'intrinsic_calibrator', '--target', 'charuco', '--camera', 'right',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ]
    assert kwargs == {'check': False}
    driver_argv, driver_kwargs = driver_calls[0]
    assert driver_argv[0].endswith('/lib/usb_cam/usb_cam_node_exe')
    assert any(value.endswith('params_right.yaml') for value in driver_argv)
    assert 'video_device:=/dev/video6' in driver_argv
    assert driver_kwargs == {'start_new_session': True}


def test_dispatch_menu_two_runs_console_script_when_preflight_passes(
    tmp_path, monkeypatch
):
    """Menu 2 directly runs the console script after all prerequisites pass."""
    calls = []
    driver_calls = []
    args = calib_home._parse_args([
        '--no-topics',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ])
    configs = SimpleNamespace(
        sensors={
            'storage': {'root_dir': str(tmp_path)},
            'images': {
                'image_transport': 'raw',
                'right': {
                    'raw_topic': '/camera/right/image',
                    'compressed_topic': '/camera/right/image/compressed',
                    'camera_info_topic': '/camera/right/camera_info',
                    'optical_frame': 'right_optical',
                },
            },
            'lidar': {'points_topic': '/ouster/points'},
        },
        calibration={},
        package_share=tmp_path,
    )
    console = Console(record=True, width=120)
    publish_intrinsic_run(
        tmp_path,
        camera='right',
        intrinsic_data=_intrinsic(),
        status='accepted',
    )

    def visible(_sensors, timeout_sec=1.0):
        return frozenset({'/ouster/points'}), None

    publisher_reads = {'count': 0}

    def publisher_count(_topic, timeout_sec=1.0):
        publisher_reads['count'] += 1
        return (0 if publisher_reads['count'] == 1 else 1), None

    def start_driver(argv, **kwargs):
        driver_calls.append((list(argv), kwargs))
        return _FakeProcess()

    monkeypatch.setattr(calib_home, 'visible_topics', visible)
    monkeypatch.setattr(
        calib_home, 'topic_publisher_count', publisher_count
    )
    monkeypatch.setattr(
        ui,
        'capture_devices',
        lambda: (
            ('/dev/video2', 'camera A'),
            ('/dev/video6', 'camera B'),
        ),
    )

    keep = calib_home._dispatch(
        console,
        '2',
        _report(),
        configs,
        args,
        reader=_reader(['2', '2', 'y', '']),
        runner=_recording_runner(calls),
        driver_starter=start_driver,
    )

    assert keep is True
    assert calls[0][0] == [
        'extrinsic_calibrator', '--camera', 'right',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ]
    driver_argv = driver_calls[0][0]
    assert driver_argv[0].endswith('/lib/usb_cam/usb_cam_node_exe')
    assert driver_argv[1:3] == ['--ros-args', '--params-file']
    assert driver_argv[3].endswith('/config/params_right.yaml')
    assert 'video_device:=/dev/video6' in driver_argv
    assert 'camera_name:=right_source_camera' in driver_argv
    assert 'frame_id:=right_optical' in driver_argv
    assert 'image_raw:=/camera/right/image' in driver_argv
    assert 'image_raw/compressed:=/camera/right/image/compressed' in driver_argv
    assert 'camera_info:=/camera/right/camera_info' in driver_argv
    assert 'pixel_format:=mjpeg2rgb' in driver_argv
    assert driver_calls[0][1] == {'start_new_session': True}


def test_dispatch_menu_two_blocks_missing_intrinsic_and_lidar(
    tmp_path, monkeypatch
):
    """Missing intrinsic and LiDAR inputs prevent process execution."""
    calls = []
    args = calib_home._parse_args(['--calib-dir', str(tmp_path)])
    configs = SimpleNamespace(
        sensors={
            'storage': {'root_dir': str(tmp_path)},
            'images': {'image_transport': 'raw'},
            'lidar': {'points_topic': '/ouster/points'},
        },
        calibration={},
        package_share=tmp_path,
    )
    monkeypatch.setattr(
        calib_home,
        'visible_topics',
        lambda _sensors, timeout_sec=1.0: (frozenset(), None),
    )
    monkeypatch.setattr(
        calib_home,
        'topic_publisher_count',
        lambda _topic, timeout_sec=1.0: (0, None),
    )
    console = Console(record=True, width=160)

    keep = calib_home._dispatch(
        console,
        '2',
        _report(),
        configs,
        args,
        reader=_reader(['1', '']),
        runner=_recording_runner(calls),
    )

    assert keep is True
    assert calls == []
    text = console.export_text()
    assert '인트린직을 먼저 측정하세요' in text
    assert 'LiDAR 드라이버를 별도 터미널에서 실행하세요' in text


def test_dispatch_menu_two_blocks_existing_camera_publisher(
    tmp_path, monkeypatch
):
    """An external side publisher cannot bypass the selected device identity."""
    calls = []
    driver_calls = []
    sensors, calibration = _configs(tmp_path)
    publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic(),
        status='accepted',
    )
    configs = SimpleNamespace(
        sensors=sensors,
        calibration=calibration,
        package_share=tmp_path,
    )
    monkeypatch.setattr(
        calib_home,
        'visible_topics',
        lambda _sensors, timeout_sec=1.0: (
            frozenset({
                '/camera/left/image/compressed',
                '/ouster/points',
            }),
            None,
        ),
    )
    monkeypatch.setattr(
        calib_home,
        'topic_publisher_count',
        lambda _topic, timeout_sec=1.0: (1, None),
    )
    monkeypatch.setattr(
        ui, 'capture_devices', lambda: (('/dev/video2', 'camera'),)
    )
    console = Console(record=True, width=160)

    keep = calib_home._dispatch(
        console,
        '2',
        _report(),
        configs,
        calib_home._parse_args([]),
        reader=_reader(['1', '1', '']),
        runner=_recording_runner(calls),
        driver_starter=lambda *args, **kwargs: driver_calls.append(
            (args, kwargs)
        ),
    )

    assert keep is True
    assert calls == []
    assert driver_calls == []
    text = console.export_text()
    assert '기존 publisher 1개가 있음' in text
    assert '기존 카메라 드라이버를 종료하고 다시 시도하세요' in text


def test_owned_camera_cleanup_targets_only_its_process_group():
    """Camera cleanup signals the exact stored process group and reaps it."""
    process = _FakeProcess(pid=4321)
    active = {'value': True}
    signals = []

    def send(process_group, stop_signal):
        signals.append((process_group, stop_signal))
        active['value'] = False

    calib_home._stop_owned_process_group(
        process,
        4321,
        signal_group=send,
        group_exists=lambda process_group: (
            process_group == 4321 and active['value']
        ),
        sleeper=lambda _duration: None,
    )

    assert signals == [(4321, signal.SIGINT)]
    assert process.wait_calls == [0.5]


def test_camera_driver_exit_before_topic_blocks_calibrator():
    """A driver that exits before publication cannot start calibration."""
    ready, detail = calib_home._wait_for_camera_topic(
        _FakeProcess(returncode=7),
        '/camera/left/image',
        lambda: (0, None),
        timeout_sec=1.0,
    )

    assert not ready
    assert '종료 코드 7' in detail


def test_dispatch_enter_runs_recommended_command(tmp_path, monkeypatch):
    """The bare Enter selection runs the recommended next command."""
    calls = []
    args = calib_home._parse_args([
        '--no-topics',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ])
    sensors, calibration = _configs(tmp_path)
    configs = SimpleNamespace(
        sensors=sensors,
        calibration=calibration,
        package_share=tmp_path,
    )
    console = Console(record=True, width=120)
    driver_calls = []
    monkeypatch.setattr(
        ui, 'capture_devices', lambda: (('/dev/video2', 'camera'),)
    )
    monkeypatch.setattr(
        calib_home,
        'topic_publisher_count',
        lambda _topic, timeout_sec=1.0: (1, None),
    )

    def start_driver(argv, **kwargs):
        driver_calls.append((list(argv), kwargs))
        return _FakeProcess()

    calib_home._dispatch(
        console, '', _report(), configs, args,
        reader=_reader(['1', '1', '1', 'y', '']),
        runner=_recording_runner(calls),
        driver_starter=start_driver,
    )
    assert calls[0][0] == [
        'intrinsic_calibrator', '--target', 'checkerboard', '--camera', 'left',
        '--sensors-config', '/tmp/sensors.yaml',
        '--calibration-config', '/tmp/calibration.yaml',
        '--calib-dir', '/tmp/calib',
    ]
    assert driver_calls


def test_report_json_round_trips():
    """The JSON report parses and keeps stages plus the next action."""
    parsed = json.loads(calib_home.report_json(_report()))
    assert parsed['next_command'].endswith(
        '--target checkerboard --camera left'
    )
    assert parsed['stages'][0] == {
        'name': '실행 환경',
        'state': 'OK',
        'detail': '테스트 환경',
    }
