"""ROS2/OpenCV ChArUco intrinsic calibration tool."""

# flake8: noqa: E402

from __future__ import annotations

import argparse
import colorsys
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

_configure_qt_fonts()

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    camera_info_yaml,
    corner_coverage_heatmap,
)
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.config.loader import load_config_set
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile
from the_calibrator.storage.calibration_paths import timestamped_calibration_path
from the_calibrator.storage.yaml_io import write_yaml
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


SAVE_KEY_COOLDOWN_SEC = 2.0
EDIT_KEY_COOLDOWN_SEC = 0.2
CAPTURE_FLASH_SEC = 0.6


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
    parser.add_argument('--min-captures', type=int, default=10)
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


def _overlay(image, camera: str, count: int, visible: bool):
    """Draw shortcut and detection status text."""
    output = image.copy()
    lines = [
        f'{camera} intrinsic captures: {count}',
        f'ChArUco: {"visible" if visible else "not visible"}',
        'space/c: capture  u: undo  s: solve+save  q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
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
          board, all_corners: list, all_ids: list, image_size: tuple[int, int]) -> Path:
    """Run ChArUco calibration and save a YAML result."""
    if len(all_corners) < int(args.min_captures):
        raise ValueError(f'Need at least {args.min_captures} valid captures')
    result = calibrate_charuco_pinhole(all_corners, all_ids, board, image_size)
    output = Path(args.output) if args.output else _default_output(
        sensors_config, args.camera
    )
    data = camera_info_yaml(result, f'{args.camera}_camera')
    data['calibration_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    data['charuco'] = calibration_config.get('charuco', {})
    data['corner_coverage_heatmap'] = corner_coverage_heatmap(
        all_corners, image_size
    )
    write_yaml(output, data)
    return output


def _handle_key(args: argparse.Namespace, configs, board, frame,
                detection, all_corners: list, all_ids: list,
                image_size: tuple[int, int] | None, logger,
                key_state: dict[int, float],
                capture_flash: dict) -> tuple[bool, object]:
    """Handle OpenCV keyboard shortcuts for intrinsic capture."""
    raw_key = cv2.waitKey(1)
    if raw_key < 0:
        return False, image_size
    key = raw_key & 0xFF
    if not _key_allowed(key, key_state):
        return False, image_size
    if key in (ord(' '), ord('c'), 13):
        if detection.visible and detection.charuco_corners is not None:
            all_corners.append(detection.charuco_corners.copy())
            all_ids.append(detection.charuco_ids.copy())
            image_size = (frame.shape[1], frame.shape[0])
            capture_flash.update({
                'until': time.monotonic() + CAPTURE_FLASH_SEC,
                'frame': frame.copy(),
                'corners': detection.charuco_corners.copy(),
                'ids': detection.charuco_ids.copy(),
            })
            logger(f'Captured {len(all_corners)} frames')
        else:
            logger('ChArUco board is not visible')
    elif key == ord('u') and all_corners:
        all_corners.pop()
        all_ids.pop()
        logger(f'Undo: {len(all_corners)} frames remain')
    elif key == ord('s'):
        if image_size is None:
            logger('No valid ChArUco captures yet')
        else:
            try:
                logger('Solving intrinsic calibration...')
                path = _save(args, configs.sensors, configs.calibration,
                             board, all_corners, all_ids, image_size)
                logger(f'Intrinsic calibration saved to {path}')
            except Exception as exc:
                logger(str(exc))
    elif key in (27, ord('q')):
        return True, image_size
    return False, image_size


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
    all_corners = []
    all_ids = []
    image_size = None
    key_state = {}
    capture_flash = {}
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
            display = _display_frame(frame, detector, detection, capture_flash)
            cv2.imshow(window, _overlay(display, args.camera, len(all_corners),
                                        detection.visible))
            done, image_size = _handle_key(
                args, configs, board, frame, detection, all_corners, all_ids,
                image_size, _console_log, key_state, capture_flash,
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
    all_corners = []
    all_ids = []
    image_size = None
    key_state = {}
    capture_flash = {}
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
            display = _display_frame(frame, detector, detection, capture_flash)
            cv2.imshow(window, _overlay(display, args.camera, len(all_corners),
                                        detection.visible))
            done, image_size = _handle_key(
                args, configs, board, frame, detection, all_corners, all_ids,
                image_size, node.get_logger().info, key_state, capture_flash,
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
    configs = load_config_set(args.sensors_config, args.calibration_config)
    board_config = config_from_mapping(configs.calibration)
    board = create_board(board_config)
    detector = CharucoDetector(board)
    if args.source == 'ros':
        return _run_ros(args, configs, board, detector)
    return _run_v4l2(args, configs, board, detector)


if __name__ == '__main__':
    raise SystemExit(main())
