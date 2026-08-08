"""Calibrate the right camera pose from synchronized ROS ChArUco views."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from the_calibrator.calibration.projection import CameraModel
from the_calibrator.calibration.stereo import (
    solve_stereo_charuco,
    stereo_result_yaml,
    StereoObservation,
)
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.config.loader import configured_image_topic, load_config_set
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile
from the_calibrator.storage.artifacts import (
    bound_artifact,
    load_latest_run,
)
from the_calibrator.storage.calibration_paths import (
    calibration_root,
    timestamped_calibration_path,
)
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


@dataclass(frozen=True)
class StereoSyncSample:
    """One decoded approximate-time synchronized image pair."""

    left_image: np.ndarray
    right_image: np.ndarray
    left_stamp_sec: float
    right_stamp_sec: float
    left_frame: str = ''
    right_frame: str = ''

    @property
    def stamp_delta_sec(self) -> float:
        """Return the absolute left/right timestamp separation."""
        return abs(self.left_stamp_sec - self.right_stamp_sec)

    @property
    def token(self) -> tuple[float, float]:
        """Return a stable identity for duplicate-capture prevention."""
        return self.left_stamp_sec, self.right_stamp_sec


@dataclass(frozen=True)
class IntrinsicSelection:
    """Accepted intrinsic artifact and the provenance written to stereo YAML."""

    path: Path
    camera: CameraModel
    provenance: dict


class StereoCaptureNode(Node):
    """Decode only synchronized left/right ROS image pairs."""

    def __init__(self, sensors_config: dict) -> None:
        """Subscribe with the configured transport, QoS, queue, and slop."""
        super().__init__('the_calibrator_stereo_capture')
        images = sensors_config.get('images', {})
        transport, self.left_topic = configured_image_topic(
            sensors_config, 'left'
        )
        _right_transport, self.right_topic = configured_image_topic(
            sensors_config, 'right'
        )
        self._compressed = transport == 'compressed'
        message_type = CompressedImage if self._compressed else Image
        left_config = images.get('left', {})
        right_config = images.get('right', {})
        self.latest_sample: StereoSyncSample | None = None
        self.left_sub = message_filters.Subscriber(
            self,
            message_type,
            self.left_topic,
            qos_profile=qos_profile(left_config.get('qos', {})),
        )
        self.right_sub = message_filters.Subscriber(
            self,
            message_type,
            self.right_topic,
            qos_profile=qos_profile(right_config.get('qos', {})),
        )
        sync = sensors_config.get('sync', {})
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub],
            queue_size=int(sync.get('queue_size', 20)),
            slop=float(sync.get('slop_sec', 0.05)),
        )
        self.synchronizer.registerCallback(self._sync_callback)

    def _decode(self, message):
        if self._compressed:
            return decode_compressed_image(message)
        return decode_raw_image(message)

    def _sync_callback(self, left_message, right_message) -> None:
        """Decode and retain the newest synchronized pair."""
        left = self._decode(left_message)
        right = self._decode(right_message)
        self.latest_sample = StereoSyncSample(
            left.image_bgr,
            right.image_bgr,
            left.stamp_sec,
            right.stamp_sec,
            left.frame_id,
            right.frame_id,
        )


def _validate_sample_contract(
    sample: StereoSyncSample,
    *,
    image_size: tuple[int, int],
    left_frame: str,
    right_frame: str,
    max_delta_sec: float,
) -> None:
    """Validate synchronized image identity once before using its detections."""
    expected_shape = (image_size[1], image_size[0])
    if sample.left_image.shape[:2] != expected_shape:
        raise ValueError('Left live image size does not match accepted intrinsic')
    if sample.right_image.shape[:2] != expected_shape:
        raise ValueError('Right live image size does not match accepted intrinsic')
    if not sample.left_frame or sample.left_frame != left_frame:
        raise ValueError('Left live image frame does not match configured optical frame')
    if not sample.right_frame or sample.right_frame != right_frame:
        raise ValueError('Right live image frame does not match configured optical frame')
    if sample.stamp_delta_sec > max_delta_sec:
        raise ValueError('Stereo image timestamp delta exceeds configured sync slop')


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the stereo calibration command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--min-captures', type=int, default=10)
    parser.add_argument('--min-common-corners', type=int, default=None)
    arguments, _unknown = parser.parse_known_args(argv)
    return arguments


def _matrix_data(mapping: dict) -> np.ndarray:
    """Read one ROS camera-info style matrix."""
    rows = int(mapping.get('rows', 3))
    columns = int(mapping.get('cols', mapping.get('columns', 3)))
    return np.asarray(mapping['data'], dtype=np.float64).reshape(rows, columns)


def _camera_model(path: Path) -> CameraModel:
    """Load an accepted intrinsic artifact as a fixed camera model."""
    data = read_yaml(path)
    return CameraModel(
        width=int(data['image_width']),
        height=int(data['image_height']),
        camera_matrix=_matrix_data(data['camera_matrix']),
        distortion=_matrix_data(data['distortion_coefficients']).reshape(-1, 1),
        distortion_model=str(data.get('distortion_model', 'plumb_bob')),
    )


def _accepted_intrinsic(root: Path, camera_name: str) -> IntrinsicSelection:
    """Resolve one accepted latest intrinsic and bind its checksum provenance."""
    run = load_latest_run(root, camera_name, 'intrinsic')
    path = bound_artifact(run, 'intrinsic_artifact', 'intrinsic_sha256')
    return IntrinsicSelection(
        path=path,
        camera=_camera_model(path),
        provenance={
            'run_id': run.manifest['run_id'],
            'artifact': run.manifest['intrinsic_artifact'],
            'sha256': run.manifest['intrinsic_sha256'],
        },
    )


def _default_output(sensors_config: dict) -> Path:
    """Return a timestamped stereo extrinsic path under calibration root."""
    return timestamped_calibration_path(
        sensors_config, 'stereo', 'extrinsic'
    )


def _common_corner_count(left_detection, right_detection) -> int:
    """Return the shared ChArUco ID count for the live operator HUD."""
    if left_detection.charuco_ids is None or right_detection.charuco_ids is None:
        return 0
    left_ids = set(np.asarray(left_detection.charuco_ids).reshape(-1).tolist())
    right_ids = set(np.asarray(right_detection.charuco_ids).reshape(-1).tolist())
    return len(left_ids.intersection(right_ids))


def _display_pair(
    detector: CharucoDetector,
    sample: StereoSyncSample,
    left_detection,
    right_detection,
    capture_count: int,
    common_count: int,
) -> np.ndarray:
    """Build a compact side-by-side operator preview."""
    left = detector.draw(sample.left_image, left_detection)
    right = detector.draw(sample.right_image, right_detection)
    target_height = min(600, left.shape[0], right.shape[0])

    def resize(image: np.ndarray) -> np.ndarray:
        scale = target_height / image.shape[0]
        return cv2.resize(
            image,
            (int(round(image.shape[1] * scale)), target_height),
            interpolation=cv2.INTER_AREA,
        )

    preview = np.hstack([resize(left), resize(right)])
    lines = (
        f'captures {capture_count} | common corners {common_count}',
        f'sync delta {sample.stamp_delta_sec * 1000.0:.1f} ms',
        'space/c capture | s solve+save | q quit',
    )
    for index, line in enumerate(lines):
        cv2.putText(
            preview,
            line,
            (15, 30 + 26 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 255, 20),
            2,
            lineType=cv2.LINE_AA,
        )
    return preview


def _make_observation(
    sample: StereoSyncSample,
    left_detection,
    right_detection,
) -> StereoObservation:
    """Copy one synchronized detection pair into session-owned memory."""
    return StereoObservation(
        left_corners=np.asarray(left_detection.charuco_corners).copy(),
        left_ids=np.asarray(left_detection.charuco_ids).copy(),
        right_corners=np.asarray(right_detection.charuco_corners).copy(),
        right_ids=np.asarray(right_detection.charuco_ids).copy(),
        stamp_delta_sec=sample.stamp_delta_sec,
    )


def _run(args: argparse.Namespace, configs) -> int:
    """Run the synchronized ROS capture and interactive solve workflow."""
    root = calibration_root(configs.sensors)
    left_intrinsic = _accepted_intrinsic(root, 'left')
    right_intrinsic = _accepted_intrinsic(root, 'right')
    if (
        left_intrinsic.camera.width,
        left_intrinsic.camera.height,
    ) != (
        right_intrinsic.camera.width,
        right_intrinsic.camera.height,
    ):
        raise ValueError('Accepted left/right intrinsics use different image sizes')
    image_size = (
        left_intrinsic.camera.width,
        left_intrinsic.camera.height,
    )
    board = create_board(config_from_mapping(configs.calibration))
    detector = CharucoDetector(board)
    images = configs.sensors.get('images', {})
    left_frame = str(images.get('left', {}).get('optical_frame', '')).strip()
    right_frame = str(images.get('right', {}).get('optical_frame', '')).strip()
    max_delta_sec = float(configs.sensors.get('sync', {}).get('slop_sec', 0.05))
    configured_minimum = configs.calibration.get('intrinsic', {}).get(
        'capture_gate', {}
    ).get('min_corners', 8)
    min_common_corners = int(
        args.min_common_corners
        if args.min_common_corners is not None
        else configured_minimum
    )
    if args.min_captures < 1:
        raise ValueError('min_captures must be positive')
    if min_common_corners < 4:
        raise ValueError('min_common_corners must be at least 4')

    rclpy.init(args=None)
    node = StereoCaptureNode(configs.sensors)
    node.get_logger().info(
        f'Synchronizing {node.left_topic} and {node.right_topic}'
    )
    window = 'the_calibrator stereo'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    observations: list[StereoObservation] = []
    captured_tokens: set[tuple[float, float]] = set()
    processed_token: tuple[float, float] | None = None
    detections = None
    reported_error: str | None = None

    def quit_requested() -> bool:
        """Pump the OpenCV event loop so the window answers keys and redraws."""
        return (cv2.waitKey(1) & 0xFF) in (27, ord('q'))

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            sample = node.latest_sample
            if sample is None:
                if quit_requested():
                    return 0
                continue
            if sample.token != processed_token:
                try:
                    _validate_sample_contract(
                        sample,
                        image_size=image_size,
                        left_frame=left_frame,
                        right_frame=right_frame,
                        max_delta_sec=max_delta_sec,
                    )
                except ValueError as exc:
                    if str(exc) != reported_error:
                        node.get_logger().error(str(exc))
                        reported_error = str(exc)
                    processed_token = sample.token
                    detections = None
                    if quit_requested():
                        return 0
                    continue
                reported_error = None
                detections = (
                    detector.detect(sample.left_image),
                    detector.detect(sample.right_image),
                )
                processed_token = sample.token
            if detections is None:
                if quit_requested():
                    return 0
                continue
            left_detection, right_detection = detections
            common_count = _common_corner_count(
                left_detection, right_detection
            )
            cv2.imshow(
                window,
                _display_pair(
                    detector,
                    sample,
                    left_detection,
                    right_detection,
                    len(observations),
                    common_count,
                ),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
            if key in (ord(' '), ord('c')):
                if sample.token in captured_tokens:
                    node.get_logger().warning('This synchronized pair is already captured')
                elif common_count < min_common_corners:
                    node.get_logger().warning(
                        f'Need {min_common_corners} common corners; saw {common_count}'
                    )
                else:
                    observations.append(_make_observation(
                        sample, left_detection, right_detection
                    ))
                    captured_tokens.add(sample.token)
                    node.get_logger().info(
                        f'Captured stereo view {len(observations)} '
                        f'({common_count} common corners)'
                    )
            if key == ord('s'):
                if len(observations) < args.min_captures:
                    node.get_logger().warning(
                        f'Need {args.min_captures} captures; have {len(observations)}'
                    )
                    continue
                try:
                    result = solve_stereo_charuco(
                        observations,
                        board,
                        left_intrinsic.camera,
                        right_intrinsic.camera,
                        image_size,
                        min_common_corners,
                    )
                    data = stereo_result_yaml(
                        result,
                        source_frame=left_frame,
                        target_frame=right_frame,
                        image_size=image_size,
                        left_intrinsic=left_intrinsic.provenance,
                        right_intrinsic=right_intrinsic.provenance,
                    )
                    output = write_yaml(_default_output(configs.sensors), data)
                except Exception as exc:
                    node.get_logger().error(
                        f'Stereo solve failed; captures kept: {exc}'
                    )
                    continue
                node.get_logger().info(
                    f'Saved {output}: RMS {result.rms_px:.4f}px, '
                    f'baseline {result.baseline_m:.6f}m, '
                    f'rotation {result.rotation_angle_deg:.4f}deg'
                )
                return 0
        return 0
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    """Run stereo ChArUco calibration using accepted intrinsic artifacts."""
    arguments = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        arguments.sensors_config,
        arguments.calibration_config,
        calib_dir=arguments.calib_dir,
    )
    return _run(arguments, configs)


if __name__ == '__main__':
    raise SystemExit(main())
