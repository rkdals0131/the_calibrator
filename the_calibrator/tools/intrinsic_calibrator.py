"""ROS2/OpenCV ChArUco intrinsic calibration tool."""

# flake8: noqa: E402

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys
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
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    camera_info_yaml,
    corner_coverage_heatmap,
    coverage_status,
)
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import (
    CaptureGateResult,
    CharucoPose,
    capture_gate_config_from_mapping,
    evaluate_capture,
)
from the_calibrator.config.loader import load_config_set
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile
from the_calibrator.storage.calibration_paths import (
    timestamped_calibration_path,
)
from the_calibrator.storage.artifacts import publish_intrinsic_run
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.yaml_io import write_yaml
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


SAVE_KEY_COOLDOWN_SEC = 2.0
EDIT_KEY_COOLDOWN_SEC = 0.2
CAPTURE_FLASH_SEC = 0.6


@dataclass
class CaptureSession:
    """Accepted intrinsic observations shared by ROS and V4L2 modes."""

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


def _console_log(message: str) -> None:
    """Print one operator-facing log line without launch buffering delays."""
    print(message, flush=True)


def _key_allowed(key: int, key_state: dict[int, float]) -> bool:
    """Return true when a key press is outside its repeat debounce window."""
    now = time.monotonic()
    cooldown = SAVE_KEY_COOLDOWN_SEC if key == ord('s') else EDIT_KEY_COOLDOWN_SEC
    if now - key_state.get(key, 0.0) < cooldown:
        return False
    key_state[key] = now
    return True


class IntrinsicImageNode(Node):
    """Store the latest image from one configured camera topic."""

    def __init__(self, sensors_config: dict, camera: str) -> None:
        """Create the ROS image subscriber."""
        super().__init__('the_calibrator_intrinsic')
        images = sensors_config.get('images', {})
        camera_config = images.get(camera, {})
        transport = str(images.get('image_transport', 'raw')).lower()
        msg_type = CompressedImage if transport == 'compressed' else Image
        topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
        self.transport = transport
        self.latest_image = None
        self.latest_meta = {}
        self.topic = camera_config.get(topic_key, f'/{camera}/image_raw')
        self.create_subscription(
            msg_type,
            self.topic,
            self._callback,
            qos_profile(camera_config.get('qos', {})),
        )

    def _callback(self, msg) -> None:
        """Decode and store the latest image."""
        decoded = (
            decode_compressed_image(msg)
            if self.transport == 'compressed'
            else decode_raw_image(msg)
        )
        self.latest_image = decoded.image_bgr
        self.latest_meta = {
            'encoding': decoded.encoding,
            'frame_id': decoded.frame_id,
            'stamp_sec': decoded.stamp_sec,
        }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--source', choices=['v4l2', 'ros'], default='v4l2')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--min-captures', type=int, default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--fps', type=float, default=None)
    parser.add_argument('--fourcc', default=None)
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--gain', type=int, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _default_output(sensors_config: dict, camera: str) -> Path:
    """Return the default intrinsic output path."""
    return timestamped_calibration_path(sensors_config, camera, 'intrinsic')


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
             show_hud: bool):
    """Draw shortcuts, capture-gate evidence, coverage, and next action."""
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
    lines = [
        f'{camera} intrinsic captures: {len(session.corners)}',
        f'Capture gate: {gate.reason}  blur={gate.blur_laplacian:.1f}',
        cta,
        'space/c: capture  u: undo  h: HUD  s: solve+save  q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        color = (0, 255, 0) if idx != 1 or gate.accepted else (0, 180, 255)
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
                    lineType=cv2.LINE_AA)
    return output


def _rainbow_bgr(index: int, total: int) -> tuple[int, int, int]:
    """Return a vivid BGR color for one indexed detected corner."""
    hue = float(index) / float(max(total, 1))
    red, green, blue = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def _draw_charuco_corner_flash(image, corners, ids):
    """Draw captured ChArUco internal chessboard corners without marker boxes."""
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


def _display_frame(frame, detector, detection, capture_flash: dict) -> object:
    """Return the normal detection overlay or the brief captured-corner flash."""
    if (time.monotonic() < float(capture_flash.get('until', 0.0))
            and capture_flash.get('frame') is not None):
        return _draw_charuco_corner_flash(
            capture_flash.get('frame'),
            capture_flash.get('corners'),
            capture_flash.get('ids'),
        )
    return detector.draw(frame, detection)


def _v4l2_overrides(args: argparse.Namespace) -> dict[str, object]:
    """Return V4L2 setting overrides from command-line args."""
    return {
        'device': args.device,
        'width': args.width,
        'height': args.height,
        'fps': args.fps,
        'fourcc': args.fourcc,
        'exposure': args.exposure,
        'gain': args.gain,
    }


def _save(args: argparse.Namespace, sensors_config: dict, calibration_config: dict,
          board, session: CaptureSession):
    """Run ChArUco calibration and save a YAML result."""
    minimum = _minimum_captures(args, calibration_config)
    if len(session.corners) < minimum:
        raise ValueError(f'Need at least {minimum} valid captures')
    if session.image_size is None:
        raise ValueError('No valid ChArUco captures yet')
    intrinsic = calibration_config.get('intrinsic', {})
    result = calibrate_charuco_pinhole(
        session.corners,
        session.ids,
        board,
        session.image_size,
        intrinsic['quality_labels'],
        intrinsic.get('outlier_rejection'),
    )
    data = camera_info_yaml(result, f'{args.camera}_camera')
    data['calibration_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    data['charuco'] = calibration_config.get('charuco', {})
    data['corner_coverage_heatmap'] = corner_coverage_heatmap(
        session.corners, session.image_size
    )
    data['captured_frame_count'] = len(session.frames)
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
    undistorted = cv2.undistort(
        frame,
        result.camera.camera_matrix,
        result.camera.distortion,
    )
    original = frame.copy()
    cv2.putText(original, 'original', (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(undistorted, 'undistorted', (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                lineType=cv2.LINE_AA)
    cv2.namedWindow('the_calibrator undistort preview', cv2.WINDOW_NORMAL)
    cv2.imshow(
        'the_calibrator undistort preview',
        np.hstack((original, undistorted)),
    )


def _handle_key(args: argparse.Namespace, configs, board, frame,
                detection, gate: CaptureGateResult, session: CaptureSession,
                logger,
                key_state: dict[int, float],
                capture_flash: dict, display_state: dict) -> bool:
    """Handle OpenCV keyboard shortcuts for intrinsic capture."""
    raw_key = cv2.waitKey(1)
    if raw_key < 0:
        return False
    key = raw_key & 0xFF
    if not _key_allowed(key, key_state):
        return False
    if key in (ord(' '), ord('c'), 13):
        if gate.accepted and gate.pose is not None:
            session.corners.append(detection.charuco_corners.copy())
            session.ids.append(detection.charuco_ids.copy())
            session.frames.append(frame.copy())
            session.poses.append(gate.pose)
            if session.image_size is None:
                session.image_size = (frame.shape[1], frame.shape[0])
            capture_flash.update({
                'until': time.monotonic() + CAPTURE_FLASH_SEC,
                'frame': frame.copy(),
                'corners': detection.charuco_corners.copy(),
                'ids': detection.charuco_ids.copy(),
            })
            logger(
                f'Captured {len(session.corners)} frames '
                f'(corners={gate.corner_count}, blur={gate.blur_laplacian:.1f}, '
                f'tilt={gate.pose.tilt_deg:.1f} deg, '
                f'distance={gate.pose.distance_m:.2f} m)'
            )
        else:
            logger(f'Capture rejected: {gate.reason}')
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
            logger('No valid ChArUco captures yet')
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


def _run_v4l2(args: argparse.Namespace, configs, board, detector) -> int:
    """Run intrinsic calibration from a direct V4L2 camera."""
    settings = settings_from_config(
        configs.sensors, args.camera, _v4l2_overrides(args)
    )
    camera = OpenCvV4L2Camera(settings)
    negotiated = camera.negotiated
    print(
        f'Opened {negotiated.device}: {negotiated.width}x{negotiated.height} '
        f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
        flush=True,
    )
    window = f'the_calibrator {args.camera} intrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    session = CaptureSession()
    gate_config = capture_gate_config_from_mapping(configs.calibration)
    key_state = {}
    capture_flash = {}
    display = configs.calibration.get('intrinsic', {}).get('display', {})
    display_state = {'show_hud': bool(display.get('show_coverage_hud', True))}
    try:
        while True:
            frame = camera.read()
            if frame is None:
                _console_log('Camera read failed')
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    return 1
                continue
            detection = detector.detect(frame)
            gate = evaluate_capture(
                frame,
                detection,
                board,
                gate_config,
                session.poses,
                session.image_size,
            )
            display = _display_frame(frame, detector, detection, capture_flash)
            cv2.imshow(window, _overlay(
                display,
                args.camera,
                session,
                gate,
                args,
                configs.calibration,
                display_state['show_hud'],
            ))
            done = _handle_key(
                args, configs, board, frame, detection, gate, session,
                _console_log, key_state, capture_flash, display_state,
            )
            if done:
                return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()


def _run_ros(args: argparse.Namespace, configs, board, detector) -> int:
    """Run intrinsic calibration from a ROS image topic."""
    rclpy.init(args=None)
    node = IntrinsicImageNode(configs.sensors, args.camera)
    node.get_logger().info(
        f'Subscribing to {args.camera} {node.transport} image topic: {node.topic}'
    )
    window = f'the_calibrator {args.camera} intrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    session = CaptureSession()
    gate_config = capture_gate_config_from_mapping(configs.calibration)
    key_state = {}
    capture_flash = {}
    display = configs.calibration.get('intrinsic', {}).get('display', {})
    display_state = {'show_hud': bool(display.get('show_coverage_hud', True))}
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            if node.latest_image is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    return 0
                continue
            frame = node.latest_image
            detection = detector.detect(frame)
            gate = evaluate_capture(
                frame,
                detection,
                board,
                gate_config,
                session.poses,
                session.image_size,
            )
            display = _display_frame(frame, detector, detection, capture_flash)
            cv2.imshow(window, _overlay(
                display,
                args.camera,
                session,
                gate,
                args,
                configs.calibration,
                display_state['show_hud'],
            ))
            done = _handle_key(
                args, configs, board, frame, detection, gate, session,
                node.get_logger().info, key_state, capture_flash, display_state,
            )
            if done:
                return 0
        return 0
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    """Run the live ChArUco intrinsic calibration workflow."""
    _configure_stdout()
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        args.sensors_config,
        args.calibration_config,
        calib_dir=args.calib_dir,
    )
    board_config = config_from_mapping(configs.calibration)
    board = create_board(board_config)
    detector = CharucoDetector(board)
    if args.source == 'ros':
        return _run_ros(args, configs, board, detector)
    return _run_v4l2(args, configs, board, detector)


if __name__ == '__main__':
    raise SystemExit(main())
