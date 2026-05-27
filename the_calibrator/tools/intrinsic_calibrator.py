"""ROS2/OpenCV ChArUco intrinsic calibration tool."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import cv2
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
from the_calibrator.storage.yaml_io import write_yaml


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
        self.create_subscription(
            msg_type,
            camera_config.get(topic_key, f'/{camera}/image_raw'),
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
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--min-captures', type=int, default=10)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _default_output(sensors_config: dict, camera: str) -> Path:
    """Return the default intrinsic output path."""
    storage = sensors_config.get('storage', {})
    root = Path(storage.get('root_dir', 'calib_data'))
    current = storage.get('current_dir_name', 'current')
    return root / str(current) / f'{camera}_intrinsic.yaml'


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


def main(argv: list[str] | None = None) -> int:
    """Run the live ChArUco intrinsic calibration workflow."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(args.sensors_config, args.calibration_config)
    board_config = config_from_mapping(configs.calibration)
    board = create_board(board_config)
    detector = CharucoDetector(board)
    rclpy.init(args=None)
    node = IntrinsicImageNode(configs.sensors, args.camera)
    window = f'the_calibrator {args.camera} intrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    all_corners = []
    all_ids = []
    image_size = None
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
            display = detector.draw(frame, detection)
            cv2.imshow(window, _overlay(display, args.camera, len(all_corners),
                                        detection.visible))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(' '), ord('c'), 13):
                if detection.visible and detection.charuco_corners is not None:
                    all_corners.append(detection.charuco_corners.copy())
                    all_ids.append(detection.charuco_ids.copy())
                    image_size = (frame.shape[1], frame.shape[0])
                    node.get_logger().info(f'Captured {len(all_corners)} frames')
                else:
                    node.get_logger().warn('ChArUco board is not visible')
            elif key == ord('u') and all_corners:
                all_corners.pop()
                all_ids.pop()
                node.get_logger().info(f'Undo: {len(all_corners)} frames remain')
            elif key == ord('s'):
                if image_size is None:
                    node.get_logger().error('No valid ChArUco captures yet')
                    continue
                try:
                    path = _save(args, configs.sensors, configs.calibration,
                                 board, all_corners, all_ids, image_size)
                    node.get_logger().info(f'Intrinsic calibration saved to {path}')
                except Exception as exc:
                    node.get_logger().error(str(exc))
            elif key in (27, ord('q')):
                return 0
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
