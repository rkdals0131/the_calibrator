"""Read-only calibration pipeline inventory and next-action decisions."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import subprocess
from typing import Any

from the_calibrator.config.loader import configured_image_topic
from the_calibrator.storage.artifacts import intrinsic_is_current, load_latest_run
from the_calibrator.storage.calibration_paths import calibration_root


OK = 'OK'
STALE = 'STALE'
MISSING = 'MISSING'

ENVIRONMENT_COMMAND = 'ros2 doctor --report'
DEFAULT_DEVICE = '/dev/video2'


@dataclass(frozen=True)
class StageStatus:
    """One dashboard row with its decision evidence."""

    name: str
    state: str
    detail: str


@dataclass(frozen=True)
class PipelineReport:
    """Complete read-only pipeline status and one deterministic next action."""

    stages: tuple[StageStatus, ...]
    next_message: str
    next_command: str


def _environment_status(_sensors: dict[str, Any]) -> StageStatus:
    """Check runtime dependencies used by the calibration tools."""
    modules = ('cv2', 'numpy', 'yaml', 'rclpy')
    missing_modules = [name for name in modules if importlib.util.find_spec(name) is None]
    failures = [f'python: {", ".join(missing_modules)}'] if missing_modules else []
    if failures:
        return StageStatus('실행 환경', MISSING, '; '.join(failures))
    return StageStatus('실행 환경', OK, '필요한 프로그램이 준비됨')


def _intrinsic_status(
    root: Path,
    camera: str,
    calibration: dict[str, Any],
    legacy_root: Path | None = None,
) -> StageStatus:
    """Classify the accepted intrinsic run for one camera."""
    try:
        run = load_latest_run(root, camera, 'intrinsic')
    except FileNotFoundError:
        legacy = sorted(root.glob(f'{camera}_intrinsic_*.yaml'))
        if legacy_root is not None:
            legacy.extend(legacy_root.glob(f'{camera}_intrinsic_*.yaml'))
        detail = (
            '기존 단일 파일은 있지만 승인된 실행 결과가 없음'
            if legacy else '승인된 결과가 아직 없음'
        )
        return StageStatus(
            f'{camera} 카메라 인트린직', STALE if legacy else MISSING, detail
        )
    except (KeyError, ValueError) as exc:
        return StageStatus(f'{camera} 카메라 인트린직', STALE, str(exc))
    quality = run.manifest.get('quality', {})
    config = calibration.get('intrinsic', {})
    usable = float(config.get('quality_labels', {}).get('usable_rms_px', 1.0))
    minimum = int(config.get('min_captures', 10))
    rms = float(quality.get('rms_px', float('inf')))
    views = int(quality.get('valid_image_count', 0))
    reasons = []
    if rms > usable:
        reasons.append(f'RMS {rms:.3f}px > {usable:.3f}px')
    if views < minimum:
        reasons.append(f'유효 촬영 {views}장 < {minimum}장')
    state = STALE if reasons else OK
    detail = (
        '; '.join(reasons)
        if reasons else f'RMS {rms:.3f}px / 유효 촬영 {views}장'
    )
    return StageStatus(f'{camera} 카메라 인트린직', state, detail)


def _extrinsic_status(
    root: Path,
    camera: str,
    calibration: dict[str, Any],
    legacy_root: Path | None = None,
) -> StageStatus:
    """Classify accepted extrinsic quality and intrinsic provenance freshness."""
    try:
        run = load_latest_run(root, camera, 'extrinsic')
    except FileNotFoundError:
        legacy = sorted(root.glob(f'{camera}_extrinsic_*.yaml'))
        if legacy_root is not None:
            legacy.extend(legacy_root.glob(f'{camera}_extrinsic_*.yaml'))
        detail = (
            '기존 단일 파일은 있지만 승인된 실행 결과가 없음'
            if legacy else '승인된 결과가 아직 없음'
        )
        return StageStatus(
            f'{camera} 카메라-LiDAR 익스트린직',
            STALE if legacy else MISSING,
            detail,
        )
    except (KeyError, ValueError) as exc:
        return StageStatus(
            f'{camera} 카메라-LiDAR 익스트린직', STALE, str(exc)
        )
    quality = run.manifest.get('quality', {})
    thresholds = calibration.get('extrinsic', {}).get('quality', {})
    mean = float(quality.get('mean_error_px', float('inf')))
    p95 = float(quality.get('p95_error_px', float('inf')))
    max_mean = float(thresholds.get('max_mean_error_px', 5.0))
    max_p95 = float(thresholds.get('max_p95_error_px', 8.0))
    reasons = []
    if mean > max_mean:
        reasons.append(f'mean {mean:.2f}px > {max_mean:.2f}px')
    if p95 > max_p95:
        reasons.append(f'p95 {p95:.2f}px > {max_p95:.2f}px')
    try:
        fresh = intrinsic_is_current(
            root, camera, str(run.manifest.get('intrinsic_sha256', ''))
        )
    except (FileNotFoundError, KeyError, ValueError):
        fresh = False
    if not fresh:
        reasons.append('연결된 인트린직이 현재 승인 결과와 다름')
    state = STALE if reasons else OK
    detail = '; '.join(reasons) if reasons else f'mean {mean:.2f}px, p95 {p95:.2f}px'
    return StageStatus(f'{camera} 카메라-LiDAR 익스트린직', state, detail)


def required_topics(sensors: dict[str, Any]) -> list[str]:
    """Return the neutral camera topic used by the current HMI workflow."""
    images = sensors.get('images', {})
    return [configured_image_topic(sensors, 'camera')[1]] if images else []


def topic_summary(sensors: dict[str, Any], timeout_sec: float = 3.0) -> str:
    """Report whether the configured image/cloud topics are on the ROS graph."""
    required = required_topics(sensors)
    if not required:
        return 'no image/cloud topics configured in sensors.yaml'
    try:
        result = subprocess.run(
            ['ros2', 'topic', 'list'],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 'unknown (ROS unavailable or timed out)'
    if result.returncode != 0:
        return 'unknown (ROS graph unavailable)'
    visible = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    missing = [topic for topic in required if topic not in visible]
    if missing:
        return f'missing topics: {", ".join(missing)}'
    return f'all {len(required)} required topics visible'


def scan_pipeline(
    sensors: dict[str, Any],
    calibration: dict[str, Any],
    *,
    check_topics: bool = True,
    device: str = DEFAULT_DEVICE,
    target: str | None = None,
) -> PipelineReport:
    """
    Scan current state without modifying files and recommend exactly one action.

    Each calibration stage carries the command that advances it, so the
    recommendation never depends on a stage's position in the row list or on a
    lookup keyed by its display name.
    """
    root = calibration_root(sensors)
    legacy_value = sensors.get('storage', {}).get('legacy_root_dir')
    legacy_root = Path(legacy_value) if legacy_value else None
    environment = _environment_status(sensors)
    _ = check_topics
    selected_target = target or str(
        calibration.get('intrinsic', {}).get(
            'default_target', 'checkerboard'
        )
    )
    intrinsic = _intrinsic_status(root, 'camera', calibration, legacy_root)
    command = (
        'ros2 launch the_calibrator intrinsic_bringup.launch.py '
        f'device:={device} target:={selected_target}'
    )
    stages = (
        environment,
        intrinsic,
    )

    if environment.state != OK:
        return PipelineReport(
            stages,
            f'실행 환경을 먼저 준비하세요: {environment.detail}',
            ENVIRONMENT_COMMAND,
        )
    if intrinsic.state != OK:
        return PipelineReport(
            stages,
            f'{intrinsic.name}을 측정하세요: {intrinsic.detail}',
            command,
        )
    return PipelineReport(
        stages,
        '카메라 인트린직 결과가 준비되었습니다. '
        'V=품질 보기, D=결과 그림, Enter=재측정',
        command,
    )
