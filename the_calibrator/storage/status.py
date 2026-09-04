"""Read-only calibration pipeline inventory and next-action decisions."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import re
import subprocess
from typing import Any

from the_calibrator.config.loader import configured_image_topic
from the_calibrator.storage.artifacts import intrinsic_is_current, load_latest_run
from the_calibrator.storage.calibration_paths import calibration_root


OK = 'OK'
STALE = 'STALE'
MISSING = 'MISSING'

ENVIRONMENT_COMMAND = 'ros2 doctor --report'
RUNTIME_STAGE_NAMES = ('카메라 장치', '카메라 토픽', 'LiDAR 토픽')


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
    reasons = []
    metric = str(quality.get('metric', 'reprojection_error_px'))
    if metric == 'normalized_information_distance':
        bag_count = int(quality.get('bag_count', 0))
        quality_detail = f'targetless NID / {bag_count}개 bag'
    else:
        thresholds = calibration.get('extrinsic', {}).get('quality', {})
        mean = float(quality.get('mean_error_px', float('inf')))
        p95 = float(quality.get('p95_error_px', float('inf')))
        max_mean = float(thresholds.get('max_mean_error_px', 5.0))
        max_p95 = float(thresholds.get('max_p95_error_px', 8.0))
        if mean > max_mean:
            reasons.append(f'mean {mean:.2f}px > {max_mean:.2f}px')
        if p95 > max_p95:
            reasons.append(f'p95 {p95:.2f}px > {max_p95:.2f}px')
        quality_detail = f'mean {mean:.2f}px, p95 {p95:.2f}px'
    try:
        fresh = intrinsic_is_current(
            root, camera, str(run.manifest.get('intrinsic_sha256', ''))
        )
    except (FileNotFoundError, KeyError, ValueError):
        fresh = False
    if not fresh:
        reasons.append('연결된 인트린직이 현재 승인 결과와 다름')
    state = STALE if reasons else OK
    detail = '; '.join(reasons) if reasons else quality_detail
    return StageStatus(f'{camera} 카메라-LiDAR 익스트린직', state, detail)


def required_topics(sensors: dict[str, Any]) -> list[str]:
    """Return the external image and point-cloud topics used by extrinsics."""
    images = sensors.get('images', {})
    topics = []
    if images:
        topics.extend(
            configured_image_topic(sensors, camera)[1]
            for camera in ('left', 'right')
        )
    points_topic = sensors.get('lidar', {}).get('points_topic')
    if points_topic:
        topics.append(str(points_topic))
    return topics


def visible_topics(
    sensors: dict[str, Any],
    timeout_sec: float = 1.0,
) -> tuple[frozenset[str], str | None]:
    """Read the ROS graph once and return visible required topics or an error."""
    if not required_topics(sensors):
        return frozenset(), 'sensors.yaml에 확인할 토픽이 없음'
    try:
        result = subprocess.run(
            ['ros2', 'topic', 'list'],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except FileNotFoundError:
        return frozenset(), 'ros2 명령을 찾을 수 없음'
    except subprocess.TimeoutExpired:
        return frozenset(), 'ROS 그래프 조회 시간 초과'
    if result.returncode != 0:
        return frozenset(), 'ROS 그래프를 조회할 수 없음'
    return frozenset(
        line.strip() for line in result.stdout.splitlines() if line.strip()
    ), None


def topic_publisher_count(
    topic: str,
    timeout_sec: float = 1.5,
) -> tuple[int | None, str | None]:
    """Return the actual ROS publisher count for one external topic."""
    try:
        result = subprocess.run(
            [
                'ros2', 'topic', 'info', '--no-daemon',
                '--spin-time', '0.5', topic,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except FileNotFoundError:
        return None, 'ros2 명령을 찾을 수 없음'
    except subprocess.TimeoutExpired:
        return None, 'ROS publisher 조회 시간 초과'
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if result.returncode != 0:
        if stdout.startswith('Unknown topic ') or stderr.startswith(
            'Unknown topic '
        ):
            return 0, None
        return None, 'ROS publisher를 조회할 수 없음'
    match = re.search(
        r'^Publisher count:\s*(\d+)\s*$', stdout, re.MULTILINE
    )
    if match is None:
        return None, 'ROS publisher 수 응답을 해석할 수 없음'
    return int(match.group(1)), None


def topic_summary(sensors: dict[str, Any], timeout_sec: float = 3.0) -> str:
    """Report whether the configured image/cloud topics are on the ROS graph."""
    required = required_topics(sensors)
    if not required:
        return 'sensors.yaml에 확인할 토픽이 없음'
    visible, error = visible_topics(sensors, timeout_sec=timeout_sec)
    if error:
        return error
    missing = [topic for topic in required if topic not in visible]
    if missing:
        return f'보이지 않는 토픽: {", ".join(missing)}'
    return f'필요한 토픽 {len(required)}개가 모두 보임'


def _camera_device_status() -> StageStatus:
    """Report capture-capable V4L2 nodes without assigning vehicle sides."""
    from the_calibrator.tools.calib_home_ui import capture_devices

    devices = capture_devices()
    if not devices:
        return StageStatus('카메라 장치', MISSING, 'capture 가능한 장치가 없음')
    paths = ', '.join(path for path, _name in devices)
    return StageStatus(
        '카메라 장치', OK, f'capture 가능한 장치 {len(devices)}개: {paths}'
    )


def _topic_statuses(
    sensors: dict[str, Any],
    visible: frozenset[str],
    error: str | None,
) -> tuple[StageStatus, StageStatus]:
    """Classify left/right image topics and the LiDAR points topic."""
    if error:
        unknown = f'상태 확인 불가: {error}'
        return (
            StageStatus('카메라 토픽', STALE, unknown),
            StageStatus('LiDAR 토픽', STALE, unknown),
        )
    image_topics = {
        camera: configured_image_topic(sensors, camera)[1]
        for camera in ('left', 'right')
    }
    missing_images = [
        f'{camera}={topic}'
        for camera, topic in image_topics.items()
        if topic not in visible
    ]
    camera_status = StageStatus(
        '카메라 토픽',
        MISSING if missing_images else OK,
        (
            f'미실행: {", ".join(missing_images)} '
            '(익스트린직 시작 시 허브가 선택 장치로 실행)'
            if missing_images else 'left/right 이미지 토픽이 보임'
        ),
    )
    points_topic = str(sensors.get('lidar', {}).get('points_topic', ''))
    lidar_visible = bool(points_topic) and points_topic in visible
    lidar_status = StageStatus(
        'LiDAR 토픽',
        OK if lidar_visible else MISSING,
        (
            f'{points_topic}이 보임'
            if lidar_visible
            else 'LiDAR 드라이버를 별도 터미널에서 실행하세요'
        ),
    )
    return camera_status, lidar_status


def scan_runtime_stages(
    sensors: dict[str, Any],
    *,
    check_topics: bool = True,
    timeout_sec: float = 1.0,
) -> tuple[StageStatus, ...]:
    """Scan only device and ROS-graph state for periodic dashboard refresh."""
    if not check_topics:
        return ()
    visible, error = visible_topics(sensors, timeout_sec=timeout_sec)
    return (_camera_device_status(), *_topic_statuses(sensors, visible, error))


def refresh_runtime_stages(
    report: PipelineReport,
    sensors: dict[str, Any],
    *,
    check_topics: bool = True,
) -> PipelineReport:
    """Replace runtime rows without rereading calibration artifacts."""
    static = tuple(
        stage for stage in report.stages if stage.name not in RUNTIME_STAGE_NAMES
    )
    return PipelineReport(
        static + scan_runtime_stages(sensors, check_topics=check_topics),
        report.next_message,
        report.next_command,
    )


def scan_pipeline(
    sensors: dict[str, Any],
    calibration: dict[str, Any],
    *,
    check_topics: bool = True,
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
    selected_target = target or str(
        calibration.get('intrinsic', {}).get(
            'default_target', 'checkerboard'
        )
    )
    left_intrinsic = _intrinsic_status(root, 'left', calibration, legacy_root)
    right_intrinsic = _intrinsic_status(root, 'right', calibration, legacy_root)
    left_extrinsic = _extrinsic_status(root, 'left', calibration, legacy_root)
    right_extrinsic = _extrinsic_status(root, 'right', calibration, legacy_root)
    calibration_stages = (
        left_intrinsic,
        right_intrinsic,
        left_extrinsic,
        right_extrinsic,
    )
    stages = (
        environment,
        *calibration_stages,
        *scan_runtime_stages(sensors, check_topics=check_topics),
    )

    if environment.state != OK:
        return PipelineReport(
            stages,
            f'실행 환경을 먼저 준비하세요: {environment.detail}',
            ENVIRONMENT_COMMAND,
        )
    for camera, stage, kind in (
        ('left', left_intrinsic, 'intrinsic'),
        ('right', right_intrinsic, 'intrinsic'),
        ('left', left_extrinsic, 'extrinsic'),
        ('right', right_extrinsic, 'extrinsic'),
    ):
        if stage.state == OK:
            continue
        if kind == 'intrinsic':
            command = (
                'intrinsic_calibrator '
                f'--target {selected_target} --camera {camera}'
            )
        else:
            command = f'extrinsic_calibrator --camera {camera}'
        return PipelineReport(
            stages,
            f'{stage.name}을 측정하세요: {stage.detail}',
            command,
        )
    maintenance_command = (
        'intrinsic_calibrator '
        f'--target {selected_target} --camera left'
    )
    return PipelineReport(
        stages,
        '모든 좌/우 결과가 준비되었습니다. '
        'V=품질 보기, D=결과 그림, Enter=left 인트린직 재측정',
        maintenance_command,
    )
