"""Interactive calibration hub: rich dashboard, menus, and tool launcher."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel

from the_calibrator.config.loader import load_config_set
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.status import scan_pipeline
from the_calibrator.tools import calib_home_ui as ui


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
        device=args.device,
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
) -> None:
    """
    Confirm and run one interactive tool without any timeout.

    The spawned calibrators are operator-driven OpenCV/ROS sessions, so
    they run until the operator quits them.
    """
    command = ' '.join(argv)
    console.print(Panel(
        f'{output_hint}\n\n[dim]내부 실행 명령: {command}[/dim]',
        title='작업 실행 확인',
        border_style='cyan',
    ))
    if not ui.confirm(console, reader=reader):
        return
    console.print(
        '[cyan]실행 중... 도구 창에서 종료(q/esc)하면 허브로 돌아옵니다.'
        '[/cyan]'
    )
    try:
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
) -> bool:
    """Handle one menu selection; False ends the interactive loop."""
    key = choice.strip().upper()
    root = Path(calibration_root(configs.sensors))
    config_dir = configs.package_share / 'config'
    if key == 'Q':
        return False
    if key == 'R':
        return True
    if key == '':
        argv = ui.resolve_command(
            tuple(report.next_command.split()),
            calib_dir=args.calib_dir,
            sensors_config=args.sensors_config,
            calibration_config=args.calibration_config,
        )
        _run_command(
            console,
            argv,
            report.next_message,
            reader=reader,
            runner=runner,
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
        (item for item in ui.action_catalog(
            args.calib_dir,
            args.sensors_config,
            args.calibration_config,
            args.device,
            args.target,
        )
         if item.key == key),
        None,
    )
    if action is None:
        console.print(
            '[yellow]알 수 없는 입력입니다. 메뉴의 키만 사용하세요.[/yellow]'
        )
        ui.pause(console, reader=reader)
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
    camera = None
    if action.needs_camera:
        camera = ui.prompt_camera(
            console, default='left', allow_both=False, reader=reader
        )
        if camera is None:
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
        console, argv, action.output_hint, reader=reader, runner=runner
    )
    return True


def _interactive_loop(console: Console, args: argparse.Namespace) -> int:
    """Rescan, redraw, and dispatch until the operator quits."""
    while True:
        configs, report = _scan(args)
        root = Path(calibration_root(configs.sensors))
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
