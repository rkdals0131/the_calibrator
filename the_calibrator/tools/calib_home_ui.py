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
    intrinsic_is_current,
    load_latest_run,
)
from the_calibrator.storage.yaml_io import read_yaml


STAGE_ICON = {
    'OK': '✅',
    'STALE': '⚠️',
    'MISSING': '❌',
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
    needs_camera: bool = False
    allow_both_cameras: bool = False


def action_catalog(
    calib_dir: str | None = None,
    sensors_config: str | None = None,
    calibration_config: str | None = None,
) -> tuple[ActionSpec, ...]:
    """Return the ordered launchable menu entries."""
    launch_options = (
        ('sensors_config', sensors_config),
        ('calibration_config', calibration_config),
        ('calib_dir', calib_dir),
    )
    suffix = ''.join(
        f' {name}:={value}' for name, value in launch_options if value
    )
    focus_suffix = ''.join(
        f' {flag} {value}'
        for flag, value in (
            ('--sensors-config', sensors_config),
            ('--calibration-config', calibration_config),
        )
        if value
    )
    return (
        ActionSpec(
            key='1',
            label='Intrinsic 캘리브레이션 (OpenCV ChArUco)',
            command_display=(
                'ros2 launch the_calibrator intrinsic.launch.py '
                f'camera:=<c>{suffix}'
            ),
            argv=('ros2', 'launch', 'the_calibrator', 'intrinsic.launch.py'),
            output_hint='runs/<run_id>/intrinsic.yaml + debug/*.png',
            needs_camera=True,
        ),
        ActionSpec(
            key='2',
            label='Extrinsic 캘리브레이션 (LiDAR-카메라)',
            command_display=(
                'ros2 launch the_calibrator extrinsic.launch.py '
                f'camera:=<c>{suffix}'
            ),
            argv=('ros2', 'launch', 'the_calibrator', 'extrinsic.launch.py'),
            output_hint='runs/<run_id>/extrinsic.yaml + debug/*.png',
            needs_camera=True,
        ),
        ActionSpec(
            key='3',
            label='Stereo 캘리브레이션 (left+right 동기)',
            command_display=(
                f'ros2 launch the_calibrator stereo.launch.py{suffix}'
            ),
            argv=('ros2', 'launch', 'the_calibrator', 'stereo.launch.py'),
            output_hint='stereo 결과 YAML',
        ),
        ActionSpec(
            key='4',
            label='Projection 검증 (LiDAR 오버레이)',
            command_display=(
                'ros2 launch the_calibrator debug.launch.py '
                f'camera:=<c>{suffix}'
            ),
            argv=('ros2', 'launch', 'the_calibrator', 'debug.launch.py'),
            output_hint='ROS 토픽 /the_calibrator/projection/<side>/image',
            needs_camera=True,
            allow_both_cameras=True,
        ),
        ActionSpec(
            key='5',
            label='라이브 포커스/FOV 체크 (ROS)',
            command_display=(
                f'ros2 run the_calibrator live_focus_fov{focus_suffix}'
            ),
            argv=('ros2', 'run', 'the_calibrator', 'live_focus_fov'),
            output_hint='OpenCV 라이브 창 (좌/우 포커스 점수)',
        ),
    )


def resolve_action(
    action: ActionSpec,
    camera: str | None = None,
    calib_dir: str | None = None,
    sensors_config: str | None = None,
    calibration_config: str | None = None,
) -> tuple[str, ...]:
    """Return final argv without losing the dashboard's config context."""
    argv = list(action.argv)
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
    """Render the full-screen pipeline dashboard and menu."""
    recommended_command = next_command or report.next_command
    if clear:
        console.clear(home=True)
    console.print(
        Panel.fit(
            '🧭 the_calibrator 캘리브레이션 허브\n'
            f'📌 추천 next action: {report.next_message}\n'
            f'   $ {recommended_command}',
            border_style='cyan',
        )
    )

    table = Table(box=box.SIMPLE_HEAVY)
    table.add_column('단계', style='bold')
    table.add_column('판정', justify='center')
    table.add_column('상세')
    for stage in report.stages:
        icon = STAGE_ICON.get(stage.state, '❓')
        table.add_row(stage.name, f'{icon} {stage.state}', stage.detail)
    console.print(table)

    path_table = Table(box=box.SIMPLE, title='📂 기준 경로')
    path_table.add_column('항목', style='bold')
    path_table.add_column('경로')
    path_table.add_row('calib root', str(calib_root))
    path_table.add_row('config', str(config_dir))
    console.print(path_table)

    action_table = Table(box=box.SIMPLE, title='🎛️ 메뉴')
    action_table.add_column('키', style='bold cyan', justify='center')
    action_table.add_column('동작')
    action_table.add_column('명령/출력')
    action_table.add_row('Enter', '추천 next action 실행', recommended_command)
    for action in actions:
        action_table.add_row(action.key, action.label, action.command_display)
    action_table.add_row('V', '품질 리포트', '최신 run 통계/게이트 확인')
    action_table.add_row('D', '디버그 이미지', 'debug/*.png 목록/열기')
    action_table.add_row('H', 'Help', '경로 규칙 / 사용법 안내')
    action_table.add_row('R', 'Refresh', '상태 다시 스캔')
    action_table.add_row('Q', 'Quit', '종료')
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
            '❓ 저장 경로 우선순위: --calib-dir > THE_CALIBRATOR_DATA_DIR > '
            'sensors.yaml storage.root_dir > ~/.local/share/the_calibrator\n'
            f'- 현재 calib root: {calib_root}\n'
            f'- config: {config_dir} (sensors.yaml, calibration.yaml)\n'
            '- 모든 결과는 runs/<run_id>/ 불변 아카이브로 저장되고, accepted '
            '결과만 latest/ 포인터를 갱신합니다.\n'
            '- 캘리브레이션 직후 디버그 이미지는 runs/<run_id>/debug/ 에 '
            '생성됩니다 (D 메뉴).\n'
            '- 자세한 절차는 패키지 README.md 참고.',
            title='Help',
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
    for camera in ('left', 'right'):
        for kind in ('intrinsic', 'extrinsic'):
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
            'reprojection mean/median/p95',
            f'{float(stats["mean_px"]):.3f} / '
            f'{float(stats["median_px"]):.3f} / '
            f'{float(stats["p95_px"]):.3f} px',
        ))
        rows.append(('max view error', f'{float(stats["max_px"]):.3f} px'))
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
    return [('corner coverage', f'{filled * 100.0:.0f}% cells filled')]


def _render_intrinsic_quality(
    console: Console,
    camera: str,
    entry: dict[str, Any] | None,
) -> None:
    """Render the intrinsic quality table for one camera."""
    title = f'📷 {camera} intrinsic'
    if entry is None:
        console.print(Panel('accepted run 없음', title=title,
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
    table.add_row('run', str(run.manifest.get('run_id', '?')))
    table.add_row('date', str(data.get('calibration_date', '?')))
    table.add_row(
        'RMS',
        f'{float(data.get("calibration_rms_px", 0.0)):.4f} px '
        f'{icon} {label}',
    )
    table.add_row('views', str(data.get('valid_image_count', '?')))
    removed = data.get('outlier_removed_capture_indices') or []
    if removed:
        table.add_row(
            'outliers removed',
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
        ('mean error', 'mean_error_px', 'max_mean_error_px', 5.0, False),
        ('p95 error', 'p95_error_px', 'max_p95_error_px', 8.0, False),
        ('inlier ratio', 'inlier_ratio', 'min_inlier_ratio', 0.7, True),
        (
            'positive depth',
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
    title = f'📡 {camera} extrinsic'
    if entry is None:
        console.print(Panel('accepted run 없음', title=title,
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
    table.add_row('run', str(run.manifest.get('run_id', '?')))
    table.add_row(
        'correspondences',
        f'{data.get("correspondence_count", "?")} '
        f'(inliers {quality.get("inlier_count", "?")})',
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
    table.add_row('intrinsic 최신성', f'{fresh_icon} '
                  + ('accepted latest와 일치' if fresh else '재캘리 필요'))
    console.print(table)


def render_quality_report(
    console: Console,
    summary: dict[tuple[str, str], dict[str, Any] | None],
    calibration: dict[str, Any],
    root: Path,
) -> None:
    """Render Kalibr-style quality tables for every camera and kind."""
    console.print(Panel.fit('🎯 캘리브레이션 품질 리포트',
                            border_style='cyan'))
    for camera in ('left', 'right'):
        _render_intrinsic_quality(
            console, camera, summary.get((camera, 'intrinsic'))
        )
        _render_extrinsic_quality(
            console, camera, summary.get((camera, 'extrinsic')),
            calibration, root,
        )


def latest_debug_images(
    root: Path,
    max_groups: int = 4,
) -> list[tuple[str, Path]]:
    """
    List debug images from the newest run per camera/kind pair.

    Rejected runs are included on purpose: the operator usually wants to
    inspect the debug images of the run that just failed.
    """
    runs_root = Path(root) / 'runs'
    if not runs_root.is_dir():
        return []
    entries: list[tuple[str, Path]] = []
    seen: set[tuple[str, str]] = set()
    run_dirs = sorted(
        (path for path in runs_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for run_dir in run_dirs:
        debug_dir = run_dir / 'debug'
        if not debug_dir.is_dir():
            continue
        try:
            manifest = read_yaml(run_dir / 'manifest.yaml')
        except Exception:
            manifest = {}
        camera = str(manifest.get('camera', '?'))
        kind = str(manifest.get('kind', '?'))
        status = str(manifest.get('status', '?'))
        group = (camera, kind)
        if group in seen:
            continue
        seen.add(group)
        for image in sorted(debug_dir.glob('*.png')):
            entries.append((
                f'{camera} {kind} ({status}) {run_dir.name}: {image.name}',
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
