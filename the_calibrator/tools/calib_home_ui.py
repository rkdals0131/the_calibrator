"""
Rich rendering, action catalog, and input helpers for calib_home.

This module stays importable without ROS or Qt so the dashboard logic can
run in the pure-Python CI job. All state comes from the storage layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Callable

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from the_calibrator.calibration.diagnostics import (
    intrinsic_std_summary,
    reprojection_stats,
)
from the_calibrator.storage.artifacts import (
    bound_artifact,
    CalibrationRun,
    discover_calibration_runs,
    intrinsic_is_current,
    load_latest_run,
)
from the_calibrator.storage.yaml_io import read_yaml


STAGE_ICON = {
    'OK': '✅',
    'STALE': '⚠️',
    'MISSING': '❌',
}

STATE_LABEL = {
    'OK': '준비됨',
    'STALE': '다시 필요',
    'MISSING': '아직 없음',
}

QUALITY_ICON = {
    'GOOD': '✅',
    'USABLE': '🟡',
    'CHECK_AGAIN': '❌',
}

GATE_PASS = '✅'
GATE_FAIL = '❌'


@dataclass(frozen=True)
class ActionSpec:
    """One launchable dashboard menu entry."""

    key: str
    label: str
    command_display: str
    argv: tuple[str, ...]
    output_hint: str
    needs_device: bool = False
    needs_target: bool = False
    needs_camera: bool = False


def action_catalog(
    calib_dir: str | None = None,
    sensors_config: str | None = None,
    calibration_config: str | None = None,
    device: str = '/dev/video2',
    target: str = 'checkerboard',
) -> tuple[ActionSpec, ...]:
    """Return the intrinsic and camera-LiDAR calibration actions."""
    launch_options = (
        ('sensors_config', sensors_config),
        ('calibration_config', calibration_config),
        ('calib_dir', calib_dir),
    )
    suffix = ''.join(
        f' {name}:={value}' for name, value in launch_options if value
    )
    return (
        ActionSpec(
            key='1',
            label='카메라 인트린직 측정',
            command_display=(
                'ros2 launch the_calibrator intrinsic_bringup.launch.py '
                f'device:={device} target:={target}{suffix}'
            ),
            argv=(
                'ros2', 'launch', 'the_calibrator',
                'intrinsic_bringup.launch.py',
            ),
            output_hint='카메라 내부 파라미터와 품질 그림을 저장합니다.',
            needs_device=True,
            needs_target=True,
        ),
        ActionSpec(
            key='2',
            label='카메라-LiDAR 익스트린직 측정',
            command_display=(
                'ros2 launch the_calibrator extrinsic.launch.py '
                f'camera:=left{suffix}'
            ),
            argv=(
                'ros2', 'launch', 'the_calibrator', 'extrinsic.launch.py',
            ),
            output_hint=(
                '이미지 점과 LiDAR 점을 대응시켜 센서 간 변환을 저장합니다.'
            ),
            needs_camera=True,
        ),
    )


def resolve_action(
    action: ActionSpec,
    device: str | None = None,
    target: str | None = None,
    calib_dir: str | None = None,
    sensors_config: str | None = None,
    calibration_config: str | None = None,
    camera: str | None = None,
) -> tuple[str, ...]:
    """Return final argv without losing the dashboard's config context."""
    argv = list(action.argv)
    if action.needs_device and device:
        argv.append(f'device:={device}')
    if action.needs_target and target:
        argv.append(f'target:={target}')
    if action.needs_camera and camera:
        argv.append(f'camera:={camera}')
    return resolve_command(
        tuple(argv),
        calib_dir=calib_dir,
        sensors_config=sensors_config,
        calibration_config=calibration_config,
    )


def resolve_command(
    argv: tuple[str, ...],
    *,
    calib_dir: str | None = None,
    sensors_config: str | None = None,
    calibration_config: str | None = None,
) -> tuple[str, ...]:
    """Attach config paths using ROS launch or console-script syntax."""
    resolved = list(argv)
    if resolved[:2] == ['ros2', 'launch']:
        for name, value in (
            ('sensors_config', sensors_config),
            ('calibration_config', calibration_config),
            ('calib_dir', calib_dir),
        ):
            if value:
                resolved.append(f'{name}:={value}')
    else:
        for name, value in (
            ('--sensors-config', sensors_config),
            ('--calibration-config', calibration_config),
        ):
            if value:
                resolved.extend([name, value])
    return tuple(resolved)


def render_dashboard(
    console: Console,
    report: Any,
    actions: tuple[ActionSpec, ...],
    *,
    calib_root: Path,
    config_dir: Path,
    clear: bool = True,
    next_command: str | None = None,
) -> None:
    """Render a Korean status-first calibration dashboard."""
    if clear:
        console.clear(home=True)
    first_problem = next(
        (stage for stage in report.stages if stage.state != 'OK'),
        None,
    )
    current = (
        f'{first_problem.name}: {first_problem.detail}'
        if first_problem is not None
        else '필요한 환경과 카메라 인트린직 결과가 준비되었습니다.'
    )
    console.print(Panel(
        f'[bold]현재 상태[/bold]\n{current}\n\n'
        f'[bold cyan]다음 행동[/bold cyan]\n{report.next_message}\n'
        '[bold]Enter[/bold]를 누르면 바로 시작합니다.',
        title='카메라·LiDAR 캘리브레이션',
        border_style='cyan',
    ))

    table = Table(box=box.SIMPLE_HEAVY)
    table.add_column('단계', style='bold')
    table.add_column('상태', justify='center')
    table.add_column('무슨 뜻인가')
    for stage in report.stages:
        icon = STAGE_ICON.get(stage.state, '❓')
        state = STATE_LABEL.get(stage.state, stage.state)
        table.add_row(stage.name, f'{icon} {state}', stage.detail)
    console.print(table)

    path_table = Table(box=box.SIMPLE, title='📂 사용 중인 위치')
    path_table.add_column('항목', style='bold')
    path_table.add_column('경로')
    path_table.add_row('결과 저장', str(calib_root))
    path_table.add_row('설정 파일', str(config_dir))
    console.print(path_table)

    action_table = Table(box=box.SIMPLE, title='🎛️ 무엇을 할까요?')
    action_table.add_column('키', style='bold cyan', justify='center')
    action_table.add_column('작업')
    action_table.add_column('설명')
    action_table.add_row('Enter', '지금 필요한 작업 시작', report.next_message)
    for action in actions:
        action_table.add_row(action.key, action.label, action.output_hint)
    action_table.add_row('V', '품질 자세히 보기', '오차·커버리지·합격 여부')
    action_table.add_row('D', '결과 그림 보기', '커버리지·잔차·왜곡 보정 그림')
    action_table.add_row('H', '도움말', '저장 위치와 조작법')
    action_table.add_row('R', '상태 새로고침', '결과 폴더를 다시 읽습니다.')
    action_table.add_row('Q', '종료', '캘리브레이션 화면을 닫습니다.')
    console.print(action_table)


def render_help(
    console: Console,
    *,
    config_dir: Path,
    calib_root: Path,
) -> None:
    """Render storage-precedence and usage help."""
    console.print(
        Panel(
            '1. 인트린직은 카메라 영상에서 보드를 여러 위치와 각도로 찍습니다.\n'
            '2. 익스트린직은 같은 물체의 이미지 점과 LiDAR 점을 같은 순서로 '
            '선택합니다.\n'
            '3. V에서 수치 품질을 보고 D에서 결과 그림을 확인합니다.\n\n'
            f'결과 저장 위치: {calib_root}\n'
            f'설정 파일 위치: {config_dir}\n'
            'runs 아래 폴더 이름은 바꿔도 됩니다. 프로그램은 각 '
            'manifest.yaml의 run_id를 읽어 결과를 찾습니다.',
            title='도움말',
            border_style='cyan',
        )
    )


def quality_summary(
    root: Path,
    calibration: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any] | None]:
    """
    Collect the latest accepted run data per camera and kind.

    Each entry is None when no accepted run exists, a mapping with an
    ``error`` key when the pointer is broken, or a mapping with ``run``
    (CalibrationRun) and ``data`` (parsed artifact YAML).
    """
    summary: dict[tuple[str, str], dict[str, Any] | None] = {}
    for camera, kind in (
        ('camera', 'intrinsic'),
        ('left', 'intrinsic'),
        ('right', 'intrinsic'),
        ('left', 'extrinsic'),
        ('right', 'extrinsic'),
    ):
        try:
            run = load_latest_run(root, camera, kind)
            artifact = bound_artifact(
                run, f'{kind}_artifact', f'{kind}_sha256'
            )
            entry: dict[str, Any] | None = {
                'run': run,
                'data': read_yaml(artifact),
            }
        except FileNotFoundError:
            entry = None
        except (KeyError, ValueError) as exc:
            entry = {'error': str(exc)}
        summary[(camera, kind)] = entry
    return summary


def _intrinsic_stats_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Build reprojection statistics rows with a legacy-run fallback."""
    stats = data.get('reprojection_error_stats')
    if not stats:
        computed = reprojection_stats(data.get('per_view_errors_px', []))
        stats = computed.as_yaml() if computed is not None else None
    rows: list[tuple[str, str]] = []
    if stats:
        rows.append((
            '재투영 오차 평균 / 중앙값 / p95',
            f'{float(stats["mean_px"]):.3f} / '
            f'{float(stats["median_px"]):.3f} / '
            f'{float(stats["p95_px"]):.3f} px',
        ))
        rows.append(('가장 나쁜 촬영 오차', f'{float(stats["max_px"]):.3f} px'))
    return rows


def _intrinsic_std_rows(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Build fx/fy/cx/cy uncertainty rows with a legacy-run fallback."""
    summary = data.get('intrinsic_std_summary')
    if not summary:
        matrix = data.get('camera_matrix', {}).get('data')
        stds = data.get('std_deviations_intrinsics', [])
        if matrix and stds:
            summary = intrinsic_std_summary(matrix, stds)
    if not summary:
        return []
    return [
        (
            name,
            f'{float(entry["value_px"]):.2f} ± '
            f'{float(entry["std_px"]):.3f} px '
            f'({float(entry["rel_pct"]):.2f}%)',
        )
        for name, entry in summary.items()
    ]


def _coverage_row(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Build the coverage filled-ratio row when the heatmap exists."""
    heatmap = data.get('corner_coverage_heatmap')
    if not heatmap or not heatmap.get('counts'):
        return []
    counts = [value for row in heatmap['counts'] for value in row]
    filled = sum(1 for value in counts if value) / max(len(counts), 1)
    return [('화면 영역 커버리지', f'{filled * 100.0:.0f}% 채움')]


def _render_intrinsic_quality(
    console: Console,
    camera: str,
    entry: dict[str, Any] | None,
) -> None:
    """Render the intrinsic quality table for one camera."""
    title = f'📷 {camera} 카메라 인트린직'
    if entry is None:
        console.print(Panel('승인된 결과가 없습니다.', title=title,
                            border_style='yellow'))
        return
    if 'error' in entry:
        console.print(Panel(str(entry['error']), title=title,
                            border_style='red'))
        return
    run: CalibrationRun = entry['run']
    data = entry['data']
    label = str(data.get('quality_label', 'UNCLASSIFIED'))
    icon = QUALITY_ICON.get(label, '❓')
    table = Table(box=box.SIMPLE_HEAVY, title=title)
    table.add_column('항목', style='bold')
    table.add_column('값')
    table.add_row('실행 ID', str(run.manifest.get('run_id', '?')))
    table.add_row('측정 날짜', str(data.get('calibration_date', '?')))
    table.add_row(
        'RMS',
        f'{float(data.get("calibration_rms_px", 0.0)):.4f} px '
        f'{icon} {label}',
    )
    table.add_row('사용한 촬영 수', str(data.get('valid_image_count', '?')))
    removed = data.get('outlier_removed_capture_indices') or []
    if removed:
        table.add_row(
            '제외한 촬영 번호',
            ', '.join(str(index) for index in removed),
        )
    for name, value in _intrinsic_stats_rows(data):
        table.add_row(name, value)
    for name, value in _intrinsic_std_rows(data):
        table.add_row(name, value)
    for name, value in _coverage_row(data):
        table.add_row(name, value)
    console.print(table)


def _extrinsic_gate_rows(
    quality: dict[str, Any],
    thresholds: dict[str, Any],
) -> list[tuple[str, str]]:
    """Build measured-vs-gate rows with pass/fail icons."""
    gates = (
        ('평균 오차', 'mean_error_px', 'max_mean_error_px', 5.0, False),
        ('p95 오차', 'p95_error_px', 'max_p95_error_px', 8.0, False),
        ('인라이어 비율', 'inlier_ratio', 'min_inlier_ratio', 0.7, True),
        (
            '카메라 앞쪽 점 비율',
            'positive_depth_ratio',
            'min_positive_depth_ratio',
            1.0,
            True,
        ),
    )
    rows = []
    for name, value_key, gate_key, default, is_minimum in gates:
        value = float(quality.get(value_key, float('nan')))
        gate = float(thresholds.get(gate_key, default))
        passed = value >= gate if is_minimum else value <= gate
        icon = GATE_PASS if passed else GATE_FAIL
        relation = '>=' if is_minimum else '<='
        rows.append((name, f'{value:.3f} ({relation} {gate:.3f}) {icon}'))
    return rows


def _render_extrinsic_quality(
    console: Console,
    camera: str,
    entry: dict[str, Any] | None,
    calibration: dict[str, Any],
    root: Path,
) -> None:
    """Render the extrinsic quality table for one camera."""
    title = f'📡 {camera} 카메라-LiDAR 익스트린직'
    if entry is None:
        console.print(Panel('승인된 결과가 없습니다.', title=title,
                            border_style='yellow'))
        return
    if 'error' in entry:
        console.print(Panel(str(entry['error']), title=title,
                            border_style='red'))
        return
    run: CalibrationRun = entry['run']
    data = entry['data']
    quality = data.get('quality', {})
    thresholds = calibration.get('extrinsic', {}).get('quality', {})
    table = Table(box=box.SIMPLE_HEAVY, title=title)
    table.add_column('항목', style='bold')
    table.add_column('값')
    table.add_row('실행 ID', str(run.manifest.get('run_id', '?')))
    table.add_row(
        '대응점 수',
        f'{data.get("correspondence_count", "?")}개 '
        f'(인라이어 {quality.get("inlier_count", "?")}개)',
    )
    for name, value in _extrinsic_gate_rows(quality, thresholds):
        table.add_row(name, value)
    try:
        fresh = intrinsic_is_current(
            root, camera, str(run.manifest.get('intrinsic_sha256', ''))
        )
    except (FileNotFoundError, KeyError, ValueError):
        fresh = False
    fresh_icon = GATE_PASS if fresh else GATE_FAIL
    table.add_row('인트린직 연결 상태', f'{fresh_icon} '
                  + ('현재 승인 결과와 일치' if fresh else '인트린직 재측정 필요'))
    console.print(table)


def render_quality_report(
    console: Console,
    summary: dict[tuple[str, str], dict[str, Any] | None],
    calibration: dict[str, Any],
    root: Path,
) -> None:
    """Render readable quality tables for available camera results."""
    console.print(Panel.fit('🎯 캘리브레이션 품질',
                            border_style='cyan'))
    rendered = False
    for camera in ('camera', 'left', 'right'):
        entry = summary.get((camera, 'intrinsic'))
        if entry is not None:
            _render_intrinsic_quality(console, camera, entry)
            rendered = True
    for camera in ('left', 'right'):
        entry = summary.get((camera, 'extrinsic'))
        if entry is not None:
            _render_extrinsic_quality(
                console, camera, entry, calibration, root
            )
            rendered = True
    if not rendered:
        console.print(Panel(
            '아직 승인된 인트린직 또는 익스트린직 결과가 없습니다.',
            border_style='yellow',
        ))


def latest_debug_images(
    root: Path,
    max_groups: int = 4,
) -> list[tuple[str, Path]]:
    """
    List debug images from the newest run per camera/kind pair.

    Rejected runs are included on purpose: the operator usually wants to
    inspect the debug images of the run that just failed.
    """
    entries: list[tuple[str, Path]] = []
    seen: set[tuple[str, str]] = set()
    runs = sorted(
        discover_calibration_runs(root),
        key=lambda run: str(run.manifest.get('run_id', '')),
        reverse=True,
    )
    for run in runs:
        debug_dir = run.directory / 'debug'
        if not debug_dir.is_dir():
            continue
        manifest = run.manifest
        camera = str(manifest.get('camera', '?'))
        kind = str(manifest.get('kind', '?'))
        status = str(manifest.get('status', '?'))
        group = (camera, kind)
        if group in seen:
            continue
        seen.add(group)
        for image in sorted(debug_dir.glob('*.png')):
            entries.append((
                f'{camera} {kind} ({status}) '
                f'{manifest.get("run_id", "?")}: {image.name}',
                image,
            ))
        if len(seen) >= max_groups:
            break
    return entries


def render_debug_image_list(
    console: Console,
    entries: list[tuple[str, Path]],
) -> None:
    """Render the numbered debug image table."""
    if not entries:
        console.print(Panel(
            '디버그 이미지가 없습니다. 캘리브레이션을 먼저 실행하세요.',
            title='📸 디버그 이미지', border_style='yellow',
        ))
        return
    table = Table(box=box.SIMPLE_HEAVY, title='📸 최신 디버그 이미지')
    table.add_column('번호', style='bold cyan', justify='right')
    table.add_column('run / 이미지')
    table.add_column('경로')
    for index, (label, path) in enumerate(entries, start=1):
        table.add_row(str(index), label, str(path))
    console.print(table)


def ascii_input(console: Console, prompt: str) -> str | None:
    """Read one ASCII-only line; None means EOF or interruption."""
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        stdin_buffer = getattr(sys.stdin, 'buffer', None)
        if stdin_buffer is not None:
            raw_bytes = stdin_buffer.readline()
            if raw_bytes == b'':
                return None
            raw = raw_bytes.decode('utf-8', errors='ignore').strip()
        else:
            raw = sys.stdin.readline()
            if raw == '':
                return None
            raw = raw.strip()
    except EOFError:
        return None
    except KeyboardInterrupt:
        console.print('\n[red]입력이 중단되었습니다.[/red]')
        return None
    if raw and not raw.isascii():
        console.print('[red]숫자/영문만 입력하세요.[/red]')
        return ''
    return raw


def confirm(
    console: Console,
    prompt: str = '실행할까요? [y/N] > ',
    reader: Callable[[Console, str], str | None] = ascii_input,
) -> bool:
    """Ask one yes/no question; anything but y/yes declines."""
    raw = reader(console, prompt)
    if raw is None:
        return False
    return raw.strip().lower() in {'y', 'yes'}


def pause(
    console: Console,
    prompt: str = 'Enter=메인으로 돌아가기 > ',
    reader: Callable[[Console, str], str | None] = ascii_input,
) -> None:
    """Block until the operator presses Enter."""
    reader(console, prompt)


def capture_devices(
    dev_root: Path = Path('/dev'),
    sys_root: Path = Path('/sys/class/video4linux'),
) -> tuple[tuple[str, str], ...]:
    """List V4L2 video-index0 nodes and their kernel-reported names."""
    entries = []
    for path in sorted(
        dev_root.glob('video*'),
        key=lambda item: (
            int(item.name[5:]) if item.name[5:].isdigit() else 10**9
        ),
    ):
        index_path = sys_root / path.name / 'index'
        if index_path.is_file():
            try:
                if index_path.read_text(encoding='utf-8').strip() != '0':
                    continue
            except OSError:
                continue
        name_path = sys_root / path.name / 'name'
        try:
            name = name_path.read_text(encoding='utf-8').strip()
        except OSError:
            name = 'V4L2 camera'
        entries.append((str(path), name))
    return tuple(entries)


def prompt_device(
    console: Console,
    default: str = '/dev/video2',
    reader: Callable[[Console, str], str | None] = ascii_input,
) -> str | None:
    """Choose a capture-capable V4L2 port without assigning vehicle side."""
    devices = list(capture_devices())
    if default and all(path != default for path, _name in devices):
        devices.append((default, 'configured default'))
    if not devices:
        console.print('[yellow]capture 가능한 /dev/videoN 장치가 없습니다.[/yellow]')
        return None
    for index, (path, name) in enumerate(devices, start=1):
        marker = ' (default)' if path == default else ''
        console.print(f'  {index}. {path}  {name}{marker}')
    raw = reader(console, f'카메라 포트 (Enter={default}, q=취소) > ')
    if raw is None:
        return None
    choice = raw.strip().lower()
    if choice == '':
        return default
    if choice == 'q':
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(devices):
        return devices[int(choice) - 1][0]
    if any(path == raw.strip() for path, _name in devices):
        return raw.strip()
    console.print('[yellow]목록의 번호 또는 장치 경로를 입력하세요.[/yellow]')
    return None


def prompt_target(
    console: Console,
    default: str = 'checkerboard',
    reader: Callable[[Console, str], str | None] = ascii_input,
) -> str | None:
    """Choose the calibration target without changing its physical config."""
    raw = reader(
        console,
        f'타깃 (1=checkerboard 2=charuco, Enter={default}, q=취소) > ',
    )
    if raw is None:
        return None
    choice = raw.strip().lower()
    if choice == '':
        return default
    if choice == 'q':
        return None
    mapping = {
        '1': 'checkerboard',
        '2': 'charuco',
        'checkerboard': 'checkerboard',
        'charuco': 'charuco',
    }
    if choice in mapping:
        return mapping[choice]
    console.print('[yellow]checkerboard 또는 charuco를 선택하세요.[/yellow]')
    return None


def prompt_camera(
    console: Console,
    default: str = 'left',
    allow_both: bool = False,
    reader: Callable[[Console, str], str | None] = ascii_input,
) -> str | None:
    """Select left/right (optionally both); None cancels."""
    options = '1=left 2=right' + (' 3=both' if allow_both else '')
    raw = reader(
        console, f'카메라 ({options}, Enter={default}, q=취소) > '
    )
    if raw is None:
        return None
    choice = raw.strip().lower()
    if choice == '':
        return default
    mapping = {'1': 'left', '2': 'right', 'left': 'left', 'right': 'right'}
    if allow_both:
        mapping.update({'3': 'both', 'both': 'both'})
    if choice in mapping:
        return mapping[choice]
    if choice != 'q':
        console.print('[yellow]알 수 없는 카메라 선택입니다.[/yellow]')
    return None
