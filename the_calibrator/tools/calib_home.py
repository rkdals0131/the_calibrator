"""Interactive calibration hub: dashboard, menus, and direct tool execution."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Iterator

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from rich.console import Console
from rich.panel import Panel

from the_calibrator.config.loader import configured_image_topic, load_config_set
from the_calibrator.storage.calibration_paths import (
    calibration_root,
    latest_calibration_path,
)
from the_calibrator.storage.status import (
    scan_pipeline,
    topic_publisher_count,
    visible_topics,
)
from the_calibrator.tools import calib_home_ui as ui
from the_calibrator.tools.projection_diagnostic import (
    diagnostic_session_directory,
)


CAMERA_START_TIMEOUT_SEC = 10.0


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--device', default='/dev/video2')
    parser.add_argument(
        '--target', choices=['checkerboard', 'charuco'], default='checkerboard'
    )
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--no-topics', action='store_true')
    return parser.parse_args(argv)


def _scan(args: argparse.Namespace) -> tuple[Any, Any]:
    """Load configs and produce one read-only pipeline report."""
    configs = load_config_set(
        sensors_path=args.sensors_config,
        calibration_path=args.calibration_config,
        calib_dir=args.calib_dir,
    )
    report = scan_pipeline(
        configs.sensors,
        configs.calibration,
        check_topics=not args.no_topics,
        target=args.target,
    )
    return configs, report


def report_json(report: Any) -> str:
    """Serialize one pipeline report for non-interactive consumers."""
    return json.dumps(
        {
            'stages': [
                {
                    'name': stage.name,
                    'state': stage.state,
                    'detail': stage.detail,
                }
                for stage in report.stages
            ],
            'next_message': report.next_message,
            'next_command': report.next_command,
        },
        indent=2,
    )


def _resolved_recommendation(report: Any, args: argparse.Namespace) -> str:
    """Render the exact recommendation that Enter will execute."""
    return ' '.join(ui.resolve_command(
        tuple(report.next_command.split()),
        calib_dir=args.calib_dir,
        sensors_config=args.sensors_config,
        calibration_config=args.calibration_config,
    ))


def _run_command(
    console: Console,
    argv: tuple[str, ...],
    output_hint: str,
    *,
    reader: Callable[[Console, str], str | None] = ui.ascii_input,
    runner: Callable[..., Any] = subprocess.run,
    gate_checks: tuple[ui.GateCheck, ...] = (),
    camera: str | None = None,
    driver_argv: tuple[str, ...] = (),
    driver_starter: Callable[..., Any] = subprocess.Popen,
    image_topic: str | None = None,
    publisher_probe: Callable[[], tuple[int | None, str | None]] | None = None,
) -> None:
    """
    Confirm and run one interactive tool without any timeout.

    The spawned calibrators are operator-driven OpenCV/ROS sessions, so
    they run until the operator quits them.
    """
    command = ' '.join(argv)
    if gate_checks:
        ui.render_extrinsic_confirmation(
            console, str(camera), gate_checks, command
        )
        failed = [check for check in gate_checks if not check.passed]
        if failed:
            console.print('[red]사전 조건이 충족되지 않아 실행하지 않습니다.[/red]')
            for check in failed:
                console.print(f'- {check.next_action}')
            ui.pause(console, reader=reader)
            return
    else:
        console.print(Panel(
            f'{output_hint}\n\n[dim]내부 실행 명령: {command}[/dim]',
            title='작업 실행 확인',
            border_style='cyan',
        ))
    if not ui.confirm(console, reader=reader):
        return
    try:
        if driver_argv:
            console.print(
                f'[cyan]카메라 드라이버를 시작합니다: '
                f'{" ".join(driver_argv)}[/cyan]'
            )
            driver_failure = None
            with _owned_process_group(
                driver_argv, starter=driver_starter
            ) as driver:
                ready, detail = _wait_for_camera_topic(
                    driver,
                    str(image_topic),
                    publisher_probe,
                    timeout_sec=CAMERA_START_TIMEOUT_SEC,
                )
                if not ready:
                    driver_failure = detail
                else:
                    console.print(
                        '[cyan]카메라 토픽이 준비되었습니다. '
                        '캘리브레이션 도구를 시작합니다.[/cyan]'
                    )
                    completed = runner(list(argv), check=False)
            if driver_failure is not None:
                console.print(Panel(
                    driver_failure,
                    title='카메라 드라이버 시작 실패',
                    border_style='red',
                ))
                ui.pause(console, reader=reader)
                return
        else:
            console.print(
                '[cyan]실행 중... 도구 창에서 종료(q/esc)하면 '
                '허브로 돌아옵니다.[/cyan]'
            )
            completed = runner(list(argv), check=False)
    except FileNotFoundError as exc:
        console.print(Panel(
            f'명령을 찾을 수 없습니다: {exc.filename}',
            title='실행 실패',
            border_style='red',
        ))
        ui.pause(console, reader=reader)
        return
    except KeyboardInterrupt:
        console.print('\n[yellow]도구 실행이 중단되었습니다.[/yellow]')
        ui.pause(console, reader=reader)
        return
    code = int(getattr(completed, 'returncode', 0) or 0)
    console.print(Panel(
        f'작업이 끝났습니다. (종료 코드: {code})',
        title='작업 종료',
        border_style='green' if code == 0 else 'yellow',
    ))
    ui.pause(console, reader=reader)


def _camera_driver_command(
    configs: Any,
    camera: str,
    device: str,
    *,
    params_camera: str | None = None,
) -> tuple[str, ...]:
    """Build one direct usb_cam executable command for a selected role."""
    images = configs.sensors.get('images', {})
    camera_config = images.get(camera, {})
    neutral = camera == 'camera'
    base_topic = (
        '/the_calibrator/camera'
        if neutral else f'/perception/camera/{camera}/source'
    )
    raw_topic = str(
        camera_config.get('raw_topic', f'{base_topic}/image_raw')
    )
    compressed_topic = str(camera_config.get(
        'compressed_topic', f'{base_topic}/image_raw/compressed'
    ))
    camera_info_topic = str(camera_config.get(
        'camera_info_topic', f'{base_topic}/camera_info'
    ))
    frame_id = str(
        camera_config.get(
            'optical_frame',
            'calibration_camera_optical_frame'
            if neutral else f'{camera}_cam_optical_frame',
        )
    )
    transport = str(images.get('image_transport', 'raw'))
    usb_cam_share = Path(get_package_share_directory('usb_cam'))
    usb_cam_executable = (
        Path(get_package_prefix('usb_cam'))
        / 'lib' / 'usb_cam' / 'usb_cam_node_exe'
    )
    params_file = (
        usb_cam_share / 'config'
        / f'params_{params_camera or camera}.yaml'
    )
    if neutral:
        camera_name = 'calibration_camera'
        node_name = 'the_calibrator_intrinsic_camera'
    else:
        camera_name = f'{camera}_source_camera'
        node_name = f'the_calibrator_{camera}_camera'
    command = [
        str(usb_cam_executable),
        '--ros-args',
        '--params-file', str(params_file),
        '-p', f'video_device:={device}',
        '-p', f'camera_name:={camera_name}',
        '-p', f'frame_id:={frame_id}',
        '-r', f'__node:={node_name}',
        '-r', f'image_raw:={raw_topic}',
        '-r', f'image_raw/compressed:={compressed_topic}',
        '-r', f'camera_info:={camera_info_topic}',
    ]
    if transport == 'raw':
        command.extend(['-p', 'pixel_format:=mjpeg2rgb'])
    return tuple(command)


def _resolve_sibling_console_script(
    argv: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve a package console script beside the running hub executable."""
    if not argv or Path(argv[0]).name != argv[0]:
        return argv
    hub_executable = Path(sys.argv[0])
    if not hub_executable.is_absolute():
        return argv
    candidate = hub_executable.with_name(argv[0])
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return (str(candidate), *argv[1:])
    return argv


def _process_group_exists(process_group: int) -> bool:
    """Return whether the exact owned process group still has members."""
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_owned_process_group(
    process: Any,
    process_group: int,
    *,
    signal_group: Callable[[int, int], None] = os.killpg,
    group_exists: Callable[[int], bool] = _process_group_exists,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Stop and reap only the process group created for one camera session."""
    for stop_signal, timeout_sec in (
        (signal.SIGINT, 3.0),
        (signal.SIGTERM, 2.0),
        (signal.SIGKILL, 1.0),
    ):
        if not group_exists(process_group):
            break
        try:
            signal_group(process_group, stop_signal)
        except ProcessLookupError:
            break
        deadline = clock() + timeout_sec
        while group_exists(process_group) and clock() < deadline:
            process.poll()
            sleeper(0.05)
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass


@contextmanager
def _owned_process_group(
    argv: tuple[str, ...],
    *,
    starter: Callable[..., Any] = subprocess.Popen,
) -> Iterator[Any]:
    """Own one new-session process group for exactly one tool invocation."""
    process = starter(list(argv), start_new_session=True)
    process_group = int(process.pid)
    try:
        yield process
    finally:
        _stop_owned_process_group(process, process_group)


def _wait_for_camera_topic(
    process: Any,
    image_topic: str,
    publisher_probe: Callable[[], tuple[int | None, str | None]] | None,
    *,
    timeout_sec: float,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    """Wait until the owned driver publishes the configured image topic."""
    if publisher_probe is None:
        return False, '카메라 publisher 확인 함수를 사용할 수 없습니다.'
    deadline = clock() + timeout_sec
    last_error = None
    while clock() < deadline:
        returncode = process.poll()
        if returncode is not None:
            return False, f'카메라 드라이버가 종료 코드 {returncode}로 끝났습니다.'
        publisher_count, last_error = publisher_probe()
        if last_error is None and publisher_count and publisher_count > 0:
            return True, f'{image_topic} publisher가 준비됨'
        sleeper(0.25)
    detail = f'{image_topic}이 {timeout_sec:.0f}초 안에 나타나지 않았습니다.'
    if last_error:
        detail += f' 마지막 ROS 그래프 오류: {last_error}'
    return False, detail


def _extrinsic_preflight(
    configs: Any,
    camera: str,
    device: str,
) -> tuple[ui.GateCheck, ...]:
    """Check the three external prerequisites for one extrinsic session."""
    try:
        intrinsic = latest_calibration_path(
            configs.sensors, camera, 'intrinsic'
        )
        intrinsic_check = ui.GateCheck(
            '승인된 인트린직', True, str(intrinsic), ''
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        intrinsic_check = ui.GateCheck(
            '승인된 인트린직',
            False,
            str(exc),
            f'{camera} 카메라 인트린직을 먼저 측정하세요.',
        )

    visible, graph_error = visible_topics(configs.sensors, timeout_sec=1.0)
    image_topic = configured_image_topic(configs.sensors, camera)[1]
    points_topic = str(
        configs.sensors.get('lidar', {}).get('points_topic', '')
    )
    publisher_count, publisher_error = topic_publisher_count(
        image_topic, timeout_sec=1.5
    )
    image_in_use = publisher_count is not None and publisher_count > 0
    image_available = (
        graph_error is None
        and publisher_error is None
        and publisher_count == 0
    )
    lidar_visible = graph_error is None and bool(points_topic) \
        and points_topic in visible
    image_error = graph_error or publisher_error
    if image_error:
        image_detail = f'{image_topic}: {image_error}'
    elif image_in_use:
        image_detail = (
            f'{image_topic}에 기존 publisher {publisher_count}개가 있음'
        )
    else:
        image_detail = f'{device}로 허브가 {image_topic}을 생성함'
    lidar_detail = (
        f'{points_topic}이 보임'
        if lidar_visible else (
            f'{points_topic}: {graph_error}' if graph_error
            else f'{points_topic}이 보이지 않음'
        )
    )
    return (
        intrinsic_check,
        ui.GateCheck(
            '카메라 토픽 사용 가능',
            image_available,
            image_detail,
            (
                f'{camera} 토픽을 발행 중인 기존 카메라 드라이버를 '
                '종료하고 다시 시도하세요.'
                if image_in_use else 'ROS 그래프 상태를 확인하세요.'
            ),
        ),
        ui.GateCheck(
            'LiDAR points 토픽',
            lidar_visible,
            lidar_detail,
            'LiDAR 드라이버를 별도 터미널에서 실행하세요.',
        ),
    )


def _run_extrinsic_action(
    console: Console,
    action: ui.ActionSpec,
    configs: Any,
    args: argparse.Namespace,
    camera: str,
    device: str,
    output_hint: str,
    *,
    reader: Callable[[Console, str], str | None],
    runner: Callable[..., Any],
    driver_starter: Callable[..., Any],
) -> None:
    """Run one manually identified camera as an owned extrinsic dependency."""
    argv = ui.resolve_action(
        action,
        device=device,
        target=args.target,
        camera=camera,
        calib_dir=args.calib_dir,
        sensors_config=args.sensors_config,
        calibration_config=args.calibration_config,
    )
    argv = _resolve_sibling_console_script(argv)
    image_topic = configured_image_topic(configs.sensors, camera)[1]
    _run_command(
        console,
        argv,
        output_hint,
        reader=reader,
        runner=runner,
        gate_checks=_extrinsic_preflight(configs, camera, device),
        camera=camera,
        driver_argv=_camera_driver_command(configs, camera, device),
        driver_starter=driver_starter,
        image_topic=image_topic,
        publisher_probe=lambda: topic_publisher_count(
            image_topic, timeout_sec=1.5
        ),
    )


def _run_intrinsic_action(
    console: Console,
    action: ui.ActionSpec,
    configs: Any,
    args: argparse.Namespace,
    camera: str,
    device: str,
    target: str,
    output_hint: str,
    *,
    reader: Callable[[Console, str], str | None],
    runner: Callable[..., Any],
    driver_starter: Callable[..., Any],
) -> None:
    """Run the neutral camera and intrinsic console script under hub ownership."""
    argv = ui.resolve_action(
        action,
        device=device,
        target=target,
        camera=camera,
        calib_dir=args.calib_dir,
        sensors_config=args.sensors_config,
        calibration_config=args.calibration_config,
    )
    argv = _resolve_sibling_console_script(argv)
    image_topic = configured_image_topic(configs.sensors, 'camera')[1]
    _run_command(
        console,
        argv,
        output_hint,
        reader=reader,
        runner=runner,
        driver_argv=_camera_driver_command(
            configs, 'camera', device, params_camera=camera
        ),
        driver_starter=driver_starter,
        image_topic=image_topic,
        publisher_probe=lambda: topic_publisher_count(
            image_topic, timeout_sec=1.5
        ),
    )


def _projection_diagnostic_preflight(
    configs: Any,
    camera: str,
    device: str,
    lidar_topic: str,
) -> tuple[ui.GateCheck, ...]:
    """Check the exact artifact, camera-topic, and selected-LiDAR boundaries."""
    try:
        extrinsic = latest_calibration_path(
            configs.sensors, camera, 'extrinsic'
        )
        artifact_check = ui.GateCheck(
            '승인된 K/D/T bundle', True, str(extrinsic), ''
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        artifact_check = ui.GateCheck(
            '승인된 K/D/T bundle',
            False,
            str(exc),
            f'{camera} 익스트린직을 먼저 완료하세요.',
        )
    image_topic = configured_image_topic(configs.sensors, camera)[1]
    publisher_count, publisher_error = topic_publisher_count(
        image_topic, timeout_sec=1.5
    )
    image_available = publisher_error is None and publisher_count == 0
    image_detail = (
        f'{device}로 허브가 {image_topic}을 생성함'
        if image_available else (
            f'{image_topic}: {publisher_error}' if publisher_error
            else f'{image_topic}에 기존 publisher {publisher_count}개가 있음'
        )
    )
    visible, graph_error = visible_topics(configs.sensors, timeout_sec=1.0)
    lidar_visible = graph_error is None and lidar_topic in visible
    lidar_detail = (
        f'{lidar_topic}이 보임'
        if lidar_visible else (
            f'{lidar_topic}: {graph_error}' if graph_error
            else f'{lidar_topic}이 보이지 않음'
        )
    )
    return (
        artifact_check,
        ui.GateCheck(
            '카메라 토픽 사용 가능',
            image_available,
            image_detail,
            '기존 카메라 publisher를 종료하고 다시 시도하세요.',
        ),
        ui.GateCheck(
            '선택 LiDAR points 토픽',
            lidar_visible,
            lidar_detail,
            'LiDAR 드라이버를 별도 터미널에서 실행하세요.',
        ),
    )


def _run_projection_diagnostic_action(
    console: Console,
    configs: Any,
    args: argparse.Namespace,
    camera: str,
    device: str,
    lidar_topic: str,
    alternate_intrinsic: str | None,
    *,
    reader: Callable[[Console, str], str | None],
    runner: Callable[..., Any],
    driver_starter: Callable[..., Any],
) -> None:
    """Capture under camera ownership, release it, then open offline view."""
    root = Path(calibration_root(configs.sensors))
    settings = configs.calibration.get('projection_diagnostic', {})
    session_dir = diagnostic_session_directory(
        root,
        camera,
        str(settings.get('snapshot_subdir', 'diagnostics')),
    )
    capture_argv = (
        'projection_diagnostic', 'capture',
        '--camera', camera,
        '--lidar-topic', lidar_topic,
        '--session-dir', str(session_dir),
    )
    if alternate_intrinsic:
        capture_argv += ('--intrinsic', alternate_intrinsic)
    capture_argv = ui.resolve_command(
        capture_argv,
        calib_dir=args.calib_dir,
        sensors_config=args.sensors_config,
        calibration_config=args.calibration_config,
    )
    capture_argv = _resolve_sibling_console_script(capture_argv)
    checks = _projection_diagnostic_preflight(
        configs, camera, device, lidar_topic
    )
    ui.render_gate_confirmation(
        console,
        f'{camera} one-shot 투영 진단 실행 확인',
        checks,
        ' '.join(capture_argv),
    )
    failed = [check for check in checks if not check.passed]
    if failed:
        for check in failed:
            console.print(f'- {check.next_action}')
        ui.pause(console, reader=reader)
        return
    if not ui.confirm(console, reader=reader):
        return
    image_topic = configured_image_topic(configs.sensors, camera)[1]
    completed = None
    try:
        with _owned_process_group(
            _camera_driver_command(configs, camera, device),
            starter=driver_starter,
        ) as driver:
            ready, detail = _wait_for_camera_topic(
                driver,
                image_topic,
                lambda: topic_publisher_count(
                    image_topic, timeout_sec=1.5
                ),
                timeout_sec=CAMERA_START_TIMEOUT_SEC,
            )
            if not ready:
                console.print(Panel(
                    detail,
                    title='카메라 드라이버 시작 실패',
                    border_style='red',
                ))
                return
            console.print('[cyan]동기화 snapshot을 한 쌍 캡처합니다.[/cyan]')
            completed = runner(list(capture_argv), check=False)
    except (FileNotFoundError, OSError) as exc:
        console.print(Panel(str(exc), title='진단 실행 실패', border_style='red'))
        ui.pause(console, reader=reader)
        return
    code = int(getattr(completed, 'returncode', 1) or 0)
    if code != 0:
        console.print(Panel(
            f'snapshot 캡처가 종료 코드 {code}로 실패했습니다.',
            title='진단 실행 실패',
            border_style='red',
        ))
        ui.pause(console, reader=reader)
        return
    view_argv = _resolve_sibling_console_script((
        'projection_diagnostic', 'view', '--session-dir', str(session_dir)
    ))
    console.print(
        '[cyan]카메라 드라이버를 정리했습니다. '
        '고정 snapshot viewer를 엽니다.[/cyan]'
    )
    viewer = runner(list(view_argv), check=False)
    viewer_code = int(getattr(viewer, 'returncode', 0) or 0)
    console.print(Panel(
        f'진단 세션: {session_dir}\nviewer 종료 코드: {viewer_code}',
        title='투영 진단 종료',
        border_style='green' if viewer_code == 0 else 'yellow',
    ))
    ui.pause(console, reader=reader)


def _camera_option(argv: tuple[str, ...]) -> str | None:
    """Return the explicit camera value from console argv."""
    for index, value in enumerate(argv):
        if value == '--camera' and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _option_value(argv: tuple[str, ...], name: str) -> str | None:
    """Return one two-token CLI option value."""
    try:
        index = argv.index(name)
    except ValueError:
        return None
    return argv[index + 1] if index + 1 < len(argv) else None


def _debug_image_menu(
    console: Console,
    root: Path,
    *,
    reader: Callable[[Console, str], str | None] = ui.ascii_input,
    opener: Callable[..., Any] = subprocess.Popen,
) -> None:
    """List the newest debug images and open one with xdg-open."""
    entries = ui.latest_debug_images(root)
    ui.render_debug_image_list(console, entries)
    if not entries:
        ui.pause(console, reader=reader)
        return
    raw = reader(console, '열어볼 번호 (Enter=돌아가기) > ')
    if not raw:
        return
    if raw.isdigit() and 1 <= int(raw) <= len(entries):
        path = entries[int(raw) - 1][1]
        try:
            opener(
                ['xdg-open', str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            console.print(f'[green]이미지 뷰어로 열었습니다: {path}[/green]')
        except (FileNotFoundError, OSError):
            console.print(
                f'[yellow]xdg-open 실패. 직접 여세요: {path}[/yellow]'
            )
    else:
        console.print('[yellow]잘못된 번호입니다.[/yellow]')
    ui.pause(console, reader=reader)


def _dispatch(
    console: Console,
    choice: str,
    report: Any,
    configs: Any,
    args: argparse.Namespace,
    *,
    reader: Callable[[Console, str], str | None] = ui.ascii_input,
    runner: Callable[..., Any] = subprocess.run,
    opener: Callable[..., Any] = subprocess.Popen,
    driver_starter: Callable[..., Any] = subprocess.Popen,
) -> bool:
    """Handle one menu selection; False ends the interactive loop."""
    key = choice.strip().upper()
    root = Path(calibration_root(configs.sensors))
    config_dir = configs.package_share / 'config'
    actions = ui.action_catalog(
        args.calib_dir,
        args.sensors_config,
        args.calibration_config,
        args.device,
        args.target,
    )
    if key == 'Q':
        return False
    if key == 'R':
        return True
    if key == '':
        recommended = tuple(report.next_command.split())
        argv = ui.resolve_command(
            recommended,
            calib_dir=args.calib_dir,
            sensors_config=args.sensors_config,
            calibration_config=args.calibration_config,
        )
        executable = Path(recommended[0]).name if recommended else ''
        camera = _camera_option(argv)
        if executable in {'intrinsic_calibrator', 'extrinsic_calibrator'}:
            selected_camera = ui.prompt_camera(
                console,
                default=camera or 'left',
                allow_both=False,
                reader=reader,
            )
            if selected_camera is None:
                return True
            device = ui.prompt_device(
                console, default=args.device, reader=reader
            )
            if device is None:
                return True
            if executable == 'intrinsic_calibrator':
                target = ui.prompt_target(
                    console,
                    default=_option_value(argv, '--target') or args.target,
                    reader=reader,
                )
                if target is None:
                    return True
                intrinsic_action = next(
                    item for item in actions if item.key == '1'
                )
                _run_intrinsic_action(
                    console,
                    intrinsic_action,
                    configs,
                    args,
                    selected_camera,
                    device,
                    target,
                    report.next_message,
                    reader=reader,
                    runner=runner,
                    driver_starter=driver_starter,
                )
            else:
                extrinsic_action = next(
                    item for item in actions if item.key == '2'
                )
                _run_extrinsic_action(
                    console,
                    extrinsic_action,
                    configs,
                    args,
                    selected_camera,
                    device,
                    report.next_message,
                    reader=reader,
                    runner=runner,
                    driver_starter=driver_starter,
                )
            return True
        _run_command(
            console,
            argv,
            report.next_message,
            reader=reader,
            runner=runner,
            camera=camera,
        )
        return True
    if key == 'H':
        ui.render_help(console, config_dir=config_dir, calib_root=root)
        ui.pause(console, reader=reader)
        return True
    if key == 'V':
        summary = ui.quality_summary(root, configs.calibration)
        ui.render_quality_report(
            console, summary, configs.calibration, root
        )
        ui.pause(console, reader=reader)
        return True
    if key == 'D':
        _debug_image_menu(console, root, reader=reader, opener=opener)
        return True
    action = next(
        (item for item in actions if item.key == key),
        None,
    )
    if action is None:
        console.print(
            '[yellow]알 수 없는 입력입니다. 메뉴의 키만 사용하세요.[/yellow]'
        )
        ui.pause(console, reader=reader)
        return True
    camera = None
    if action.needs_camera:
        camera = ui.prompt_camera(
            console, default='left', allow_both=False, reader=reader
        )
        if camera is None:
            return True
    device = args.device
    if action.needs_device:
        device = ui.prompt_device(console, default=args.device, reader=reader)
        if device is None:
            return True
    target = args.target
    if action.needs_target:
        target = ui.prompt_target(console, default=args.target, reader=reader)
        if target is None:
            return True
    if action.key == '3' and camera:
        default_lidar = str(
            configs.sensors.get('lidar', {}).get(
                'points_topic', '/ouster/points'
            )
        )
        lidar_topic = ui.prompt_topic(
            console,
            'LiDAR points 토픽',
            default_lidar,
            reader=reader,
        )
        if lidar_topic is None:
            return True
        raw_intrinsic = reader(
            console,
            '다른 intrinsic YAML (Enter=extrinsic에 묶인 기본값, q=취소) > ',
        )
        if raw_intrinsic is None or raw_intrinsic.strip().lower() == 'q':
            return True
        alternate_intrinsic = raw_intrinsic.strip() or None
        _run_projection_diagnostic_action(
            console,
            configs,
            args,
            camera,
            str(device),
            lidar_topic,
            alternate_intrinsic,
            reader=reader,
            runner=runner,
            driver_starter=driver_starter,
        )
        return True
    if action.key == '2' and camera:
        _run_extrinsic_action(
            console,
            action,
            configs,
            args,
            camera,
            device,
            action.output_hint,
            reader=reader,
            runner=runner,
            driver_starter=driver_starter,
        )
        return True
    if action.key == '1' and camera:
        _run_intrinsic_action(
            console,
            action,
            configs,
            args,
            camera,
            str(device),
            target,
            action.output_hint,
            reader=reader,
            runner=runner,
            driver_starter=driver_starter,
        )
        return True
    argv = ui.resolve_action(
        action,
        device=device,
        target=target,
        camera=camera,
        calib_dir=args.calib_dir,
        sensors_config=args.sensors_config,
        calibration_config=args.calibration_config,
    )
    _run_command(
        console,
        argv,
        action.output_hint,
        reader=reader,
        runner=runner,
        camera=camera,
    )
    return True


def _interactive_loop(console: Console, args: argparse.Namespace) -> int:
    """Render a stable dashboard, read one action, and refresh on return."""
    while True:
        configs, report = _scan(args)
        root = Path(calibration_root(configs.sensors))
        actions = ui.action_catalog(
            args.calib_dir,
            args.sensors_config,
            args.calibration_config,
            args.device,
            args.target,
        )
        ui.render_dashboard(
            console,
            report,
            actions,
            calib_root=root,
            config_dir=configs.package_share / 'config',
            next_command=_resolved_recommendation(report, args),
        )
        raw = ui.ascii_input(
            console,
            '선택 (Enter=추천, 1=인트린직, 2=익스트린직, '
            'V=품질, D=그림, Q=종료) > ',
        )
        if raw is None:
            return 0
        if not _dispatch(console, raw, report, configs, args):
            return 0


def main(argv: list[str] | None = None) -> int:
    """Run the calibration hub or one non-interactive status render."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.json:
        _configs, report = _scan(args)
        print(report_json(report), flush=True)
        return 0
    console = Console()
    interactive = (
        not args.once and sys.stdin.isatty() and sys.stdout.isatty()
    )
    if not interactive:
        configs, report = _scan(args)
        ui.render_dashboard(
            console,
            report,
            ui.action_catalog(
                args.calib_dir,
                args.sensors_config,
                args.calibration_config,
                args.device,
                args.target,
            ),
            calib_root=Path(calibration_root(configs.sensors)),
            config_dir=configs.package_share / 'config',
            clear=False,
            next_command=_resolved_recommendation(report, args),
        )
        return 0
    return _interactive_loop(console, args)


if __name__ == '__main__':
    raise SystemExit(main())
