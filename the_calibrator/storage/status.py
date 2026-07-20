"""Read-only calibration pipeline inventory and next-action decisions."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import subprocess
from typing import Any

from the_calibrator.storage.artifacts import intrinsic_is_current, load_latest_run
from the_calibrator.storage.calibration_paths import calibration_root


OK = 'OK'
STALE = 'STALE'
MISSING = 'MISSING'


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


def _environment_status(sensors: dict[str, Any]) -> StageStatus:
    """Check runtime dependencies and configured V4L2 device accessibility."""
    modules = ('cv2', 'numpy', 'yaml', 'rclpy', 'PySide6', 'open3d')
    missing_modules = [name for name in modules if importlib.util.find_spec(name) is None]
    devices = []
    for side in ('left', 'right'):
        device = str(
            sensors.get('images', {}).get('v4l2', {}).get(side, {}).get('device', '')
        )
        if device:
            path = Path(device)
            if not path.exists():
                devices.append(f'{device} missing')
            elif not os.access(path, os.R_OK | os.W_OK):
                devices.append(f'{device} permission denied')
    failures = [f'python: {", ".join(missing_modules)}'] if missing_modules else []
    failures.extend(devices)
    if failures:
        return StageStatus('environment', MISSING, '; '.join(failures))
    return StageStatus('environment', OK, 'dependencies and V4L2 devices available')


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
        detail = 'legacy flat artifact has no accepted run' if legacy else 'no accepted run'
        return StageStatus(f'intrinsic {camera}', STALE if legacy else MISSING, detail)
    except (KeyError, ValueError) as exc:
        return StageStatus(f'intrinsic {camera}', STALE, str(exc))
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
        reasons.append(f'views {views} < {minimum}')
    state = STALE if reasons else OK
    detail = '; '.join(reasons) if reasons else f'RMS {rms:.3f}px, {views} views'
    return StageStatus(f'intrinsic {camera}', state, detail)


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
        detail = 'legacy flat artifact has no accepted run' if legacy else 'no accepted run'
        return StageStatus(f'extrinsic {camera}', STALE if legacy else MISSING, detail)
    except (KeyError, ValueError) as exc:
        return StageStatus(f'extrinsic {camera}', STALE, str(exc))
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
        reasons.append('bound intrinsic is not the accepted latest intrinsic')
    state = STALE if reasons else OK
    detail = '; '.join(reasons) if reasons else f'mean {mean:.2f}px, p95 {p95:.2f}px'
    return StageStatus(f'extrinsic {camera}', state, detail)


def required_topics(sensors: dict[str, Any]) -> list[str]:
    """Return the configured topics the verification step actually needs."""
    images = sensors.get('images', {})
    transport = str(images.get('image_transport', 'raw')).lower()
    key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
    topics = [
        str(images.get(side, {}).get(key))
        for side in ('left', 'right')
        if images.get(side, {}).get(key)
    ]
    lidar_topic = sensors.get('lidar', {}).get('points_topic')
    if lidar_topic:
        topics.append(str(lidar_topic))
    return topics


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
) -> PipelineReport:
    """Scan current state without modifying files and recommend exactly one action."""
    root = calibration_root(sensors)
    legacy_value = sensors.get('storage', {}).get('legacy_root_dir')
    legacy_root = Path(legacy_value) if legacy_value else None
    stages = [_environment_status(sensors)]
    stages.extend(
        _intrinsic_status(root, side, calibration, legacy_root)
        for side in ('left', 'right')
    )
    stages.extend(
        _extrinsic_status(root, side, calibration, legacy_root)
        for side in ('left', 'right')
    )
    topic_detail = topic_summary(sensors) if check_topics else 'not checked'
    stages.append(StageStatus('verification', STALE, topic_detail))

    commands = {
        'intrinsic left': 'ros2 launch the_calibrator intrinsic.launch.py camera:=left',
        'intrinsic right': 'ros2 launch the_calibrator intrinsic.launch.py camera:=right',
        'extrinsic left': 'ros2 launch the_calibrator extrinsic.launch.py camera:=left',
        'extrinsic right': 'ros2 launch the_calibrator extrinsic.launch.py camera:=right',
        'verification': 'ros2 launch the_calibrator debug.launch.py camera:=left',
    }
    environment = stages[0]
    if environment.state != OK:
        return PipelineReport(
            tuple(stages),
            f'Fix environment: {environment.detail}',
            'v4l2-ctl --list-devices',
        )
    for stage in stages[1:5]:
        if stage.state != OK:
            return PipelineReport(
                tuple(stages),
                f'Run {stage.name}: {stage.detail}',
                commands[stage.name],
            )
    return PipelineReport(
        tuple(stages),
        'Run final visual projection verification',
        commands['verification'],
    )
