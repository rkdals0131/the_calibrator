"""ROS2/OpenCV planar-target intrinsic calibration tool."""

# flake8: noqa: E402

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import time

FONT_DIR_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu',
    '/usr/share/fonts/truetype/liberation2',
    '/usr/share/fonts',
)


def _configure_qt_fonts() -> None:
    """Point OpenCV Qt at an existing font directory when one is available."""
    current = os.environ.get('QT_QPA_FONTDIR')
    if current and Path(current).exists():
        return
    for _font_path in FONT_DIR_CANDIDATES:
        if Path(_font_path).exists():
            os.environ['QT_QPA_FONTDIR'] = _font_path
            break


_configure_qt_fonts()
os.environ.setdefault('QT_LOGGING_RULES', 'qt.qpa.fonts=false')

import cv2  # noqa: E402
import numpy as np

_configure_qt_fonts()

import rclpy
from rclpy.executors import SingleThreadedExecutor

from the_calibrator.calibration.diagnostics import (
    intrinsic_debug_artifacts,
    intrinsic_std_summary,
    render_undistort_preview,
    reprojection_stats,
)
from the_calibrator.calibration.intrinsic_preview import (
    IntrinsicPreviewAnalyzer,
    IntrinsicPreviewConfig,
    IntrinsicPreviewFrame,
    IntrinsicPreviewResult,
)
from the_calibrator.calibration.intrinsic import (
    calibrate_pinhole,
    calibrate_charuco_pinhole,
    camera_info_yaml,
    corner_coverage_heatmap,
    coverage_status,
)
from the_calibrator.charuco.board import (
    config_from_mapping as charuco_config_from_mapping,
    create_board as create_charuco_board,
)
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import (
    CaptureGateResult,
    CharucoPose,
    capture_gate_config_from_mapping,
    evaluate_capture,
)
from the_calibrator.checkerboard.board import (
    config_from_mapping as checkerboard_config_from_mapping,
    create_board as create_checkerboard_board,
)
from the_calibrator.checkerboard.detector import CheckerboardDetector
from the_calibrator.config.loader import load_config_set
from the_calibrator.ros.intrinsic_image_source import IntrinsicImageNode
from the_calibrator.ros.latest_frame import LatestFrameAnalyzer, RateMeter
from the_calibrator.storage.artifacts import publish_intrinsic_run
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.yaml_io import write_yaml


SAVE_KEY_COOLDOWN_SEC = 2.0
EDIT_KEY_COOLDOWN_SEC = 0.2
CAPTURE_FLASH_SEC = 0.6


@dataclass
class CaptureSession:
    """Accepted target observations from the configured ROS image topic."""

    corners: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    poses: list[CharucoPose] = field(default_factory=list)
    image_size: tuple[int, int] | None = None


def _configure_stdout() -> None:
    """Make launch-captured console logs visible as each line is printed."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass


def _key_allowed(key: int, key_state: dict[int, float]) -> bool:
    """Return true when a key press is outside its repeat debounce window."""
    now = time.monotonic()
    cooldown = SAVE_KEY_COOLDOWN_SEC if key == ord('s') else EDIT_KEY_COOLDOWN_SEC
    if now - key_state.get(key, 0.0) < cooldown:
        return False
    key_state[key] = now
    return True


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--camera', choices=['camera', 'left', 'right'], default='camera'
    )
    parser.add_argument(
        '--target', choices=['charuco', 'checkerboard'], default='checkerboard'
    )
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--min-captures', type=int, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _coverage_config(calibration_config: dict) -> tuple:
    """Return live coverage thresholds and fixed grid dimensions."""
    intrinsic = calibration_config.get('intrinsic', {})
    coverage = intrinsic.get('coverage', {})
    return (
        (int(coverage.get('grid_cols', 8)),
         int(coverage.get('grid_rows', 6))),
        float(coverage.get('target_filled_ratio', 0.80)),
        float(coverage.get('min_tilt_span_deg', 20.0)),
    )


def _coverage_snapshot(session: CaptureSession, args, calibration_config: dict,
                       fallback_image_size: tuple[int, int]):
    """Return heatmap and progress for the current capture session."""
    image_size = session.image_size or fallback_image_size
    grid_size, target_ratio, min_tilt = _coverage_config(calibration_config)
    heatmap = corner_coverage_heatmap(
        session.corners, image_size, grid_size
    )
    status = coverage_status(
        session.corners,
        session.poses,
        image_size,
        _minimum_captures(args, calibration_config),
        target_ratio,
        min_tilt,
        grid_size,
    )
    return heatmap, status


def _minimum_captures(args, calibration_config: dict) -> int:
    """Return the CLI override or canonical intrinsic capture minimum."""
    if args.min_captures is not None:
        return int(args.min_captures)
    return int(calibration_config.get('intrinsic', {}).get('min_captures', 10))


def _draw_coverage_hud(image, heatmap: dict, status, poses: list[CharucoPose]):
    """Draw the fixed 8x6 coverage grid and pose diversity history."""
    output = image.copy()
    counts = np.asarray(heatmap['counts'], dtype=np.int32)
    rows, cols = counts.shape
    cell_size = max(12, min(24, output.shape[1] // 50))
    grid_width = cols * cell_size
    panel_width = max(grid_width, 310)
    x_start = max(8, output.shape[1] - panel_width - 12)
    y_start = 12
    maximum = max(int(counts.max()), 1)
    for row in range(rows):
        for col in range(cols):
            value = int(counts[row, col])
            strength = value / maximum
            color = (
                30,
                int(70 + 185 * strength),
                int(20 + 80 * (1.0 - strength)),
            ) if value else (45, 45, 45)
            top_left = (
                x_start + col * cell_size,
                y_start + row * cell_size,
            )
            bottom_right = (
                top_left[0] + cell_size - 2,
                top_left[1] + cell_size - 2,
            )
            cv2.rectangle(output, top_left, bottom_right, color, -1)
            cv2.rectangle(output, top_left, bottom_right, (190, 190, 190), 1)

    text_y = y_start + rows * cell_size + 22
    cv2.putText(
        output,
        f'coverage {status.filled_ratio * 100:.0f}%  '
        f'tilt span {status.tilt_span_deg:.0f} deg',
        (x_start, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f'distance span {status.distance_span_m:.2f} m',
        (x_start, text_y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    if poses:
        _draw_pose_bars(output, poses, x_start, text_y + 30, grid_width)
    return output


def _draw_pose_bars(image, poses: list[CharucoPose], x_pos: int,
                    y_pos: int, width: int) -> None:
    """Draw compact tilt and distance history bars below the coverage grid."""
    bar_width = max(3, width // max(len(poses), 1))
    distances = [pose.distance_m for pose in poses]
    max_distance = max(distances, default=1.0)
    for index, pose in enumerate(poses):
        x_start = x_pos + index * bar_width
        tilt_height = int(np.clip(pose.tilt_deg / 60.0, 0.0, 1.0) * 36)
        distance_height = int(
            np.clip(pose.distance_m / max(max_distance, 1e-6), 0.0, 1.0)
            * 36
        )
        cv2.rectangle(
            image,
            (x_start, y_pos + 40 - tilt_height),
            (x_start + max(1, bar_width // 2), y_pos + 40),
            (0, 200, 255),
            -1,
        )
        cv2.rectangle(
            image,
            (x_start + max(1, bar_width // 2), y_pos + 40 - distance_height),
            (x_start + bar_width - 1, y_pos + 40),
            (255, 180, 0),
            -1,
        )


def _overlay(image, camera: str, session: CaptureSession,
             gate: CaptureGateResult, args, calibration_config: dict,
             show_hud: bool, preview: IntrinsicPreviewResult | None,
             source_sequence: int, source_fps: float, source_age_ms: float,
             display_fps: float, preview_lag: int,
             preview_error: str | None = None):
    """Draw live rates, capture feedback, coverage, and next action."""
    output = image.copy()
    fallback_size = (image.shape[1], image.shape[0])
    heatmap, status = _coverage_snapshot(
        session, args, calibration_config, fallback_size
    )
    if show_hud:
        output = _draw_coverage_hud(output, heatmap, status, session.poses)
    cta = (
        'READY: press s to solve and save'
        if status is not None and status.ready
        else 'Move board across image and vary tilt/distance'
    )
    if preview_error:
        preview_line = f'Preview error: {preview_error}'
    elif preview is None:
        preview_line = 'Preview: waiting for first lightweight detection'
    else:
        preview_label = 'BOARD DETECTED' if preview.visible else 'BOARD NOT FOUND'
        preview_line = (
            f'Preview: {preview_label} {preview.corner_count} | '
            f'{preview.processing_ms:.1f} ms | lag {preview_lag}'
        )
    lines = [
        f'{camera} {args.target} | captures {len(session.corners)}',
        f'RX {source_fps:.1f} Hz | UI {display_fps:.1f} Hz | '
        f'age {source_age_ms:.0f} ms | frame {source_sequence}',
        preview_line,
        f'Last: {gate.reason} | blur {gate.blur_laplacian:.1f}',
        cta,
        'SPACE/C capture | U undo | H HUD',
        'S solve+save | Q/ESC quit',
    ]
    panel_height = 18 + len(lines) * 21
    panel_width = min(465, output.shape[1])
    overlay_panel = output[:panel_height, :panel_width].copy()
    shade = np.zeros_like(overlay_panel)
    output[:panel_height, :panel_width] = cv2.addWeighted(
        overlay_panel, 0.40, shade, 0.60, 0.0
    )
    for idx, line in enumerate(lines):
        color = (0, 255, 0)
        if idx == 2 and (preview is None or not preview.visible):
            color = (0, 180, 255)
        if idx == 3 and not gate.accepted:
            color = (0, 180, 255)
        cv2.putText(output, line, (10, 21 + idx * 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1,
                    lineType=cv2.LINE_AA)
    return output


def _rainbow_bgr(index: int, total: int) -> tuple[int, int, int]:
    """Return a vivid BGR color for one indexed detected corner."""
    hue = float(index) / float(max(total, 1))
    red, green, blue = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def _draw_charuco_corner_flash(image, corners, ids):
    """Draw captured target corners without extra marker boxes."""
    output = image.copy()
    if corners is None or ids is None:
        return output
    points = corners.reshape(-1, 2)
    flat_ids = ids.reshape(-1)
    for idx, ((x_pos, y_pos), corner_id) in enumerate(zip(points, flat_ids)):
        color = _rainbow_bgr(idx, len(points))
        center = (int(round(x_pos)), int(round(y_pos)))
        cv2.circle(output, center, 6, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(output, center, 8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(output, str(int(corner_id)), (center[0] + 7, center[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1,
                    lineType=cv2.LINE_AA)
    return output


def _display_frame(frame, capture_flash: dict) -> object:
    """Return the latest live image or the brief captured-frame flash."""
    if (time.monotonic() < float(capture_flash.get('until', 0.0))
            and capture_flash.get('frame') is not None):
        return _draw_charuco_corner_flash(
            capture_flash.get('frame'),
            capture_flash.get('corners'),
            capture_flash.get('ids'),
        )
    return frame.copy()


def _save(args: argparse.Namespace, sensors_config: dict, calibration_config: dict,
          board, session: CaptureSession):
    """Run target calibration and save a YAML result."""
    minimum = _minimum_captures(args, calibration_config)
    if len(session.corners) < minimum:
        raise ValueError(f'Need at least {minimum} valid captures')
    if session.image_size is None:
        raise ValueError('No valid calibration-target captures yet')
    intrinsic = calibration_config.get('intrinsic', {})
    calibrate = (
        calibrate_charuco_pinhole
        if args.target == 'charuco'
        else calibrate_pinhole
    )
    result = calibrate(
        session.corners,
        session.ids,
        board,
        session.image_size,
        intrinsic['quality_labels'],
        intrinsic.get('outlier_rejection'),
    )
    camera_name = (
        'calibration_camera'
        if args.camera == 'camera'
        else f'{args.camera}_camera'
    )
    data = camera_info_yaml(result, camera_name)
    data['calibration_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    data['target_type'] = args.target
    if args.target == 'charuco':
        data['charuco'] = calibration_config.get('charuco', {})
    else:
        checkerboard = dict(calibration_config.get('checkerboard', {}))
        checkerboard['internal_corners_x'] = int(
            checkerboard['squares_x']
        ) - 1
        checkerboard['internal_corners_y'] = int(
            checkerboard['squares_y']
        ) - 1
        data['checkerboard'] = checkerboard
    heatmap = corner_coverage_heatmap(session.corners, session.image_size)
    data['corner_coverage_heatmap'] = heatmap
    data['captured_frame_count'] = len(session.frames)
    stats = reprojection_stats(result.per_view_errors_px)
    if stats is not None:
        data['reprojection_error_stats'] = stats.as_yaml()
    std_summary = intrinsic_std_summary(
        result.camera.camera_matrix, result.std_deviations_intrinsics
    )
    if std_summary:
        data['intrinsic_std_summary'] = std_summary
    save_frames = bool(intrinsic.get('save_capture_frames', False))
    data['capture_frames_saved'] = save_frames
    extra_artifacts = {}
    if save_frames:
        for index, frame in enumerate(session.frames, start=1):
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise OSError(f'Failed to encode captured frame {index}')
            extra_artifacts[f'captures/{index:03d}.png'] = encoded.tobytes()
        data['capture_frames_directory'] = 'captures'
    extra_artifacts.update(intrinsic_debug_artifacts(
        session.corners,
        session.ids,
        board,
        result,
        heatmap,
        session.frames[-1] if session.frames else None,
        view_error_threshold_px=float(
            intrinsic.get('outlier_rejection', {}).get(
                'max_view_error_px', 1.5
            )
        ),
    ))
    data['debug_images_directory'] = 'debug'
    _heatmap, readiness = _coverage_snapshot(
        session, args, calibration_config, session.image_size
    )
    data['coverage_ready'] = readiness.ready
    accepted = result.quality_label in {'GOOD', 'USABLE'} and readiness.ready
    data['status'] = 'accepted' if accepted else 'rejected'
    run = publish_intrinsic_run(
        calibration_root(sensors_config),
        camera=args.camera,
        intrinsic_data=data,
        status=data['status'],
        extra_artifacts=extra_artifacts,
    )
    output = run.directory / 'intrinsic.yaml'
    if args.output:
        write_yaml(Path(args.output), data)
    return output, result


def _show_undistort_preview(frame, result) -> None:
    """Show the just-solved original and undistorted image side by side."""
    preview = render_undistort_preview(frame, result.camera)
    cv2.namedWindow('the_calibrator undistort preview', cv2.WINDOW_NORMAL)
    cv2.imshow('the_calibrator undistort preview', preview)


def _capture_full_resolution(
    frame,
    detector,
    board,
    gate_config,
    session: CaptureSession,
    logger,
    capture_flash: dict,
) -> CaptureGateResult:
    """Detect and evaluate exactly one operator-selected source frame."""
    captured_frame = frame.copy()
    detection = detector.detect(captured_frame)
    gate = evaluate_capture(
        captured_frame,
        detection,
        board,
        gate_config,
        session.poses,
        session.image_size,
    )
    corners = (
        None if detection.charuco_corners is None
        else detection.charuco_corners.copy()
    )
    ids = (
        None if detection.charuco_ids is None
        else detection.charuco_ids.copy()
    )
    capture_flash.update({
        'until': time.monotonic() + CAPTURE_FLASH_SEC,
        'frame': captured_frame,
        'corners': corners if gate.accepted else None,
        'ids': ids if gate.accepted else None,
    })
    if gate.accepted and gate.pose is not None:
        session.corners.append(corners)
        session.ids.append(ids)
        session.frames.append(captured_frame)
        session.poses.append(gate.pose)
        if session.image_size is None:
            session.image_size = (
                captured_frame.shape[1], captured_frame.shape[0]
            )
        logger(
            f'Captured {len(session.corners)} frames '
            f'(corners={gate.corner_count}, blur={gate.blur_laplacian:.1f}, '
            f'tilt={gate.pose.tilt_deg:.1f} deg, '
            f'distance={gate.pose.distance_m:.2f} m)'
        )
    else:
        logger(f'Capture rejected: {gate.reason}')
    return gate


def _handle_key(args: argparse.Namespace, configs, board, frame,
                capture_detector, gate_config, session: CaptureSession,
                logger, key: int, key_state: dict[int, float],
                capture_flash: dict, display_state: dict) -> bool:
    """Handle OpenCV keyboard shortcuts for intrinsic capture."""
    if key < 0:
        return False
    if not _key_allowed(key, key_state):
        return False
    if key in (ord(' '), ord('c'), 13):
        if time.monotonic() < float(capture_flash.get('until', 0.0)):
            return False
        display_state['capture_gate'] = _capture_full_resolution(
            frame,
            capture_detector,
            board,
            gate_config,
            session,
            logger,
            capture_flash,
        )
    elif key == ord('u') and session.corners:
        session.corners.pop()
        session.ids.pop()
        session.frames.pop()
        session.poses.pop()
        if not session.corners:
            session.image_size = None
        logger(f'Undo: {len(session.corners)} frames remain')
    elif key == ord('h'):
        display_state['show_hud'] = not display_state.get('show_hud', True)
    elif key == ord('s'):
        if session.image_size is None:
            logger('No valid calibration-target captures yet')
        else:
            try:
                logger('Solving intrinsic calibration...')
                path, result = _save(
                    args,
                    configs.sensors,
                    configs.calibration,
                    board,
                    session,
                )
                logger(f'Intrinsic calibration saved to {path}')
                logger(f'Debug images: {path.parent / "debug"}')
                logger(
                    f'RMS={result.rms_px:.4f}px '
                    f'quality={result.quality_label} '
                    f'views={result.valid_image_count}'
                )
                if result.removed_capture_indices:
                    removed = ', '.join(
                        str(index + 1)
                        for index in result.removed_capture_indices
                    )
                    logger(f'Outlier capture removed and re-solved: {removed}')
                _show_undistort_preview(session.frames[-1], result)
            except Exception as exc:
                logger(str(exc))
    elif key in (27, ord('q')):
        return True
    return False


def _run_ros(
    args: argparse.Namespace,
    configs,
    board,
    capture_detector,
    preview_detector,
) -> int:
    """Run intrinsic calibration from a ROS image topic."""
    rclpy.init(args=None)
    node = None
    executor = None
    spin_thread = None
    preview_worker = None
    try:
        node = IntrinsicImageNode(configs.sensors, args.camera)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin_thread = threading.Thread(
            target=executor.spin,
            name='intrinsic_ros_receiver',
        )
        spin_thread.start()
        node.get_logger().info(
            f'Subscribing to {args.camera} {node.transport} image topic: '
            f'{node.topic}'
        )
        window = f'the_calibrator {args.camera} intrinsic'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 800, 600)
        session = CaptureSession()
        gate_config = capture_gate_config_from_mapping(configs.calibration)
        key_state = {}
        capture_flash = {}
        display_config = configs.calibration.get(
            'intrinsic', {}
        ).get('display', {})
        preview_config = IntrinsicPreviewConfig.from_mapping(
            configs.calibration
        )
        display_state = {
            'show_hud': bool(display_config.get('show_coverage_hud', True)),
            'capture_gate': CaptureGateResult(
                False, 'press space for full-resolution capture'
            ),
        }
        preview_lock = threading.Lock()
        preview_state = {'result': None, 'error': None}

        def on_preview(result: IntrinsicPreviewResult) -> None:
            with preview_lock:
                preview_state['result'] = result
                preview_state['error'] = None

        def on_preview_error(exc: Exception) -> None:
            with preview_lock:
                preview_state['error'] = str(exc)

        preview_analyzer = IntrinsicPreviewAnalyzer(
            preview_detector, preview_config
        )
        preview_worker = LatestFrameAnalyzer(
            preview_analyzer,
            on_preview,
            on_preview_error,
        )
        current_frame = None
        displayed_sequence = -1
        next_preview_at = 0.0
        display_rate = RateMeter()
        display_period = 1.0 / preview_config.display_hz
        next_display_at = time.monotonic()
    except Exception:
        _shutdown_intrinsic_runtime(
            preview_worker, executor, spin_thread, node
        )
        raise
    try:
        while rclpy.ok():
            now = time.monotonic()
            newest = node.latest(displayed_sequence)
            if newest is not None:
                current_frame = newest
                displayed_sequence = newest.sequence
                preview_due = (
                    preview_config.detect_hz >= preview_config.display_hz
                    or now >= next_preview_at
                )
                if preview_due:
                    preview_worker.submit(
                        newest.sequence,
                        IntrinsicPreviewFrame(
                            image=newest.image,
                            captured_at=newest.captured_at,
                            source_fps=newest.capture_fps,
                        ),
                    )
                    next_preview_at = now + 1.0 / preview_config.detect_hz

            if current_frame is None:
                waiting = np.full((600, 800, 3), 25, dtype=np.uint8)
                message = node.error() or f'Waiting for {node.topic}'
                cv2.putText(
                    waiting,
                    message,
                    (24, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                cv2.imshow(window, waiting)
                raw_key = cv2.waitKey(1)
                key = -1 if raw_key < 0 else raw_key & 0xFF
                if key in (27, ord('q')):
                    return 0
                next_display_at = _wait_for_next_display(
                    next_display_at, display_period
                )
                continue

            with preview_lock:
                preview_result = preview_state['result']
                preview_error = preview_state['error']
            flash_active = (
                now < float(capture_flash.get('until', 0.0))
                and capture_flash.get('frame') is not None
            )
            preview_lag = (
                0 if preview_result is None
                else max(0, current_frame.sequence - preview_result.sequence)
            )
            preview_is_fresh = (
                preview_result is not None
                and preview_result.visible
                and preview_lag <= 1
            )
            if preview_is_fresh:
                live_display_frame = preview_result.image
                capture_source_frame = preview_result.source_image
                live_sequence = preview_result.sequence
                live_source_fps = preview_result.source_fps
                live_captured_at = preview_result.captured_at
            else:
                live_display_frame = current_frame.image
                capture_source_frame = current_frame.image
                live_sequence = current_frame.sequence
                live_source_fps = current_frame.capture_fps
                live_captured_at = current_frame.captured_at
            shown_preview = (
                capture_flash.get('preview')
                if flash_active else preview_result
            )
            shown_sequence = int(
                capture_flash.get('sequence', live_sequence)
                if flash_active else live_sequence
            )
            shown_source_fps = float(
                capture_flash.get('source_fps', live_source_fps)
                if flash_active else live_source_fps
            )
            shown_captured_at = float(
                capture_flash.get('captured_at', live_captured_at)
                if flash_active else live_captured_at
            )
            shown_preview_lag = int(
                capture_flash.get('preview_lag', preview_lag)
                if flash_active else preview_lag
            )
            display_frame = _display_frame(
                live_display_frame, capture_flash
            )
            measured_display_fps = display_rate.tick(now)
            cv2.imshow(window, _overlay(
                display_frame,
                args.camera,
                session,
                display_state['capture_gate'],
                args,
                configs.calibration,
                display_state['show_hud'],
                shown_preview,
                shown_sequence,
                shown_source_fps,
                max(0.0, (now - shown_captured_at) * 1000.0),
                measured_display_fps,
                shown_preview_lag,
                preview_error,
            ))
            raw_key = cv2.waitKey(1)
            key = -1 if raw_key < 0 else raw_key & 0xFF
            done = _handle_key(
                args,
                configs,
                board,
                capture_source_frame,
                capture_detector,
                gate_config,
                session,
                node.get_logger().info,
                key,
                key_state,
                capture_flash,
                display_state,
            )
            if (
                key in (ord(' '), ord('c'), 13)
                and not flash_active
                and time.monotonic()
                < float(capture_flash.get('until', 0.0))
            ):
                capture_flash.update({
                    'preview': shown_preview,
                    'preview_lag': shown_preview_lag,
                    'sequence': shown_sequence,
                    'source_fps': shown_source_fps,
                    'captured_at': shown_captured_at,
                })
            if done:
                return 0
            next_display_at = _wait_for_next_display(
                next_display_at, display_period
            )
        return 0
    finally:
        _shutdown_intrinsic_runtime(
            preview_worker, executor, spin_thread, node
        )


def _shutdown_intrinsic_runtime(
    preview_worker,
    executor,
    spin_thread,
    node,
) -> None:
    """Release only the worker, executor, node, and windows owned here."""
    if preview_worker is not None:
        preview_worker.stop(timeout=5.0)
    cv2.destroyAllWindows()
    if executor is not None:
        executor.shutdown(timeout_sec=2.0)
    if spin_thread is not None:
        spin_thread.join(timeout=2.0)
        if spin_thread.is_alive() and rclpy.ok():
            rclpy.shutdown()
            spin_thread.join(timeout=2.0)
    if executor is not None and node is not None:
        executor.remove_node(node)
    if node is not None:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def _wait_for_next_display(next_at: float, period: float) -> float:
    """Pace the UI without accumulating catch-up iterations after a pause."""
    scheduled = next_at + period
    now = time.monotonic()
    if scheduled <= now:
        return now
    time.sleep(scheduled - now)
    return scheduled


def _create_detector(target: str, board, high_accuracy: bool = True):
    """Create one detector instance owned by exactly one execution thread."""
    return (
        CheckerboardDetector(board, high_accuracy=high_accuracy)
        if target == 'checkerboard'
        else CharucoDetector(board)
    )


def main(argv: list[str] | None = None) -> int:
    """Run the live planar-target intrinsic calibration workflow."""
    _configure_stdout()
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        args.sensors_config,
        args.calibration_config,
        calib_dir=args.calib_dir,
    )
    if args.target == 'checkerboard':
        board_config = checkerboard_config_from_mapping(configs.calibration)
        board = create_checkerboard_board(board_config)
    else:
        board_config = charuco_config_from_mapping(configs.calibration)
        board = create_charuco_board(board_config)
    capture_detector = _create_detector(
        args.target, board, high_accuracy=True
    )
    preview_detector = _create_detector(
        args.target, board, high_accuracy=False
    )
    return _run_ros(
        args, configs, board, capture_detector, preview_detector
    )


if __name__ == '__main__':
    raise SystemExit(main())
