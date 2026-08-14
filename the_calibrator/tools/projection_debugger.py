"""Publish camera-LiDAR projection debug images."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image, PointCloud2

from the_calibrator.calibration.projection import (
    CameraModel,
    project_camera_points,
    require_projection_frames,
    Transform,
)
from the_calibrator.config.loader import configured_image_topic, load_config_set
from the_calibrator.pointcloud.pointcloud2_decode import decode_pointcloud2
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.projection_publisher import ProjectionPublisher
from the_calibrator.ros.qos import qos_profile
from the_calibrator.storage.artifacts import (
    bound_artifact,
    CalibrationRun,
    load_latest_run,
)
from the_calibrator.storage.calibration_paths import (
    calibration_root,
    latest_calibration_path,
)
from the_calibrator.storage.yaml_io import read_yaml


INTENSITY_MIN = 1.0
INTENSITY_MAX = 400.0
DEFAULT_Y_MIN_M = -10.0
DEFAULT_Y_MAX_M = 10.0


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse projection debug command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--intrinsic', default=None)
    parser.add_argument('--extrinsic', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--allow-legacy-artifacts', action='store_true')
    parser.add_argument('--allow-stale-intrinsic', action='store_true')
    parser.add_argument('--allow-image-scaling', action='store_true')
    parser.add_argument('--output-topic', default=None)
    parser.add_argument('--min-depth-m', type=float, default=None)
    parser.add_argument(
        '--color-transformer', choices=['intensity', 'Y'], default='intensity'
    )
    parser.add_argument('--y-min-value', type=float, default=DEFAULT_Y_MIN_M)
    parser.add_argument('--y-max-value', type=float, default=DEFAULT_Y_MAX_M)
    parser.add_argument('--max-points', type=int, default=30000)
    parser.add_argument('--publish-hz', type=float, default=0.0)
    parser.add_argument('--point-radius', type=int, default=2)
    parser.add_argument('--queue-size', type=int, default=None)
    parser.add_argument('--slop-sec', type=float, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _default_calib_path(args: argparse.Namespace, sensors_config: dict,
                        suffix: str) -> Path:
    """Return the latest timestamped calibration YAML path."""
    return latest_calibration_path(sensors_config, args.camera, suffix)


def _matrix_data(mapping: dict) -> np.ndarray:
    """Read a ROS camera-info style matrix mapping."""
    rows = int(mapping.get('rows', 3))
    cols = int(mapping.get('cols', mapping.get('columns', 3)))
    return np.asarray(mapping['data'], dtype=np.float64).reshape(rows, cols)


def _load_camera_model(path: Path) -> CameraModel:
    """Load a camera model from an intrinsic calibration YAML."""
    data = read_yaml(path)
    width = int(data.get('image_width', data.get('image_size', {}).get('width', 0)))
    height = int(data.get('image_height', data.get('image_size', {}).get('height', 0)))
    matrix = _matrix_data(data['camera_matrix'])
    distortion = _matrix_data(data['distortion_coefficients']).reshape(-1, 1)
    return CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=distortion,
        distortion_model=str(data.get('distortion_model', 'plumb_bob')),
    )


def _load_transform(path: Path) -> Transform:
    """Load camera_optical_from_lidar from an extrinsic calibration YAML."""
    data = read_yaml(path)
    matrix_data = data.get('T_camera_optical_from_lidar', data.get('extrinsic_matrix'))
    if matrix_data is None:
        raise ValueError(
            f'{path} must contain T_camera_optical_from_lidar or extrinsic_matrix'
        )
    matrix = np.asarray(matrix_data, dtype=np.float64).reshape(4, 4)
    return Transform(
        rotation=matrix[:3, :3],
        translation=matrix[:3, 3],
        source_frame=str(data.get('source_frame', 'lidar')),
        target_frame=str(data.get('target_frame', 'camera_optical')),
    )


def _scale_camera_model(camera: CameraModel, width: int, height: int) -> CameraModel:
    """Scale intrinsics when the live image size differs from calibration size."""
    if camera.width == width and camera.height == height:
        return camera
    if camera.width <= 0 or camera.height <= 0:
        raise ValueError('Intrinsic YAML must contain positive image_width/image_height')
    sx = float(width) / float(camera.width)
    sy = float(height) / float(camera.height)
    matrix = camera.camera_matrix.copy()
    matrix[0, 0] *= sx
    matrix[0, 2] *= sx
    matrix[1, 1] *= sy
    matrix[1, 2] *= sy
    return CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=camera.distortion.copy(),
        distortion_model=camera.distortion_model,
    )


def _sample_indices(point_count: int, max_points: int) -> np.ndarray:
    """Return deterministic indices shared by point and intensity arrays."""
    indices = np.arange(point_count)
    if max_points <= 0 or point_count <= max_points:
        return indices
    stride = max(1, int(math.ceil(point_count / float(max_points))))
    return indices[::stride]


def _sample_points(points_xyz: np.ndarray, max_points: int) -> np.ndarray:
    """Deterministically downsample a cloud for debug projection."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    return points[_sample_indices(len(points), max_points)]


def _project_debug_points(
    points_xyz: np.ndarray,
    camera: CameraModel,
    transform: Transform,
    min_depth_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project LiDAR points onto a raw camera image using distortion.

    Results are ordered far to near so that a painter drawing them in sequence
    leaves the nearest point on top. Without this a point behind an object can
    overwrite the point in front of it and hide real misalignment.
    """
    points_cam = transform.transform_points(points_xyz)
    depth = points_cam[:, 2]
    depth_mask = depth > float(min_depth_m)
    safe = points_cam[depth_mask]
    if safe.size == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    source_indices = np.flatnonzero(depth_mask)
    uv = project_camera_points(safe, camera)
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    visible_uv = uv[inside]
    visible_depth = safe[inside, 2]
    visible_indices = source_indices[inside]
    far_to_near = np.argsort(-visible_depth, kind='stable')
    return (
        visible_uv[far_to_near],
        visible_depth[far_to_near],
        visible_indices[far_to_near],
    )


def _intensity_colors(intensity: np.ndarray) -> np.ndarray:
    """Map fixed-range Ouster intensity values to a full rainbow palette."""
    values = np.nan_to_num(
        np.asarray(intensity, dtype=np.float64),
        nan=INTENSITY_MIN,
        posinf=INTENSITY_MAX,
        neginf=INTENSITY_MIN,
    )
    normalized = np.clip(
        (values - INTENSITY_MIN) / (INTENSITY_MAX - INTENSITY_MIN),
        0.0,
        1.0,
    )
    keys = np.rint((1.0 - normalized) * 255.0).astype(np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(keys, cv2.COLORMAP_TURBO)


def _y_colors(values_y: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    """Map cloud-frame Y from red at min to violet at max."""
    values = np.nan_to_num(
        np.asarray(values_y, dtype=np.float64),
        nan=min_value,
        posinf=max_value,
        neginf=min_value,
    )
    normalized = np.clip(
        (values - min_value) / (max_value - min_value),
        0.0,
        1.0,
    )
    hsv = np.zeros((normalized.size, 1, 3), dtype=np.uint8)
    hsv[:, 0, 0] = np.rint(normalized * 135.0).astype(np.uint8)
    hsv[:, 0, 1] = 255
    hsv[:, 0, 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _draw_projected_pixels(
    image_bgr: np.ndarray,
    uv: np.ndarray,
    colors_bgr: np.ndarray,
    radius_px: int,
) -> None:
    """Draw projected pixels with vectorized image indexing."""
    if len(uv) == 0:
        return
    centers = uv.astype(np.int32)
    colors = colors_bgr.reshape(-1, 3)
    radius = max(1, int(radius_px))
    offsets = [
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]
    height, width = image_bgr.shape[:2]
    for dx, dy in offsets:
        xs = centers[:, 0] + dx
        ys = centers[:, 1] + dy
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        image_bgr[ys[valid], xs[valid]] = colors[valid]


def _draw_debug_overlay(
    image_bgr: np.ndarray,
    points_xyz: np.ndarray,
    color_values: np.ndarray,
    camera: CameraModel,
    transform: Transform,
    min_depth_m: float,
    point_radius_px: int = 2,
    color_transformer: str = 'intensity',
    y_min_value: float = DEFAULT_Y_MIN_M,
    y_max_value: float = DEFAULT_Y_MAX_M,
) -> tuple[np.ndarray, int]:
    """Draw scalar-colored LiDAR points and return the visible count."""
    overlay = image_bgr.copy()
    uv, _depth, source_indices = _project_debug_points(
        points_xyz, camera, transform, min_depth_m
    )
    if len(uv) == 0:
        return overlay, 0
    visible_values = color_values[source_indices]
    colors = (
        _intensity_colors(visible_values)
        if color_transformer == 'intensity'
        else _y_colors(visible_values, y_min_value, y_max_value)
    )
    _draw_projected_pixels(overlay, uv, colors, point_radius_px)
    return overlay, int(len(uv))


class ProjectionDebugNode(Node):
    """Subscribe to camera/cloud data and publish projection debug overlays."""

    def __init__(
        self,
        args: argparse.Namespace,
        sensors_config: dict,
        calibration_config: dict,
    ) -> None:
        """Create subscriptions and the debug-image publisher."""
        super().__init__('the_calibrator_projection_debug')
        self.args = args
        self.camera_name = str(args.camera)
        self.camera, self.transform, self.artifact_warning = (
            self._load_calibration_bundle(args, sensors_config)
        )
        projection_config = calibration_config.get('projection', {})
        self.min_depth_m = (
            float(args.min_depth_m)
            if args.min_depth_m is not None
            else float(projection_config.get('min_depth_m', 0.2))
        )
        self.max_points = int(args.max_points)
        self.point_radius_px = int(args.point_radius)
        self.color_transformer = str(args.color_transformer)
        self.y_min_value = float(args.y_min_value)
        self.y_max_value = float(args.y_max_value)
        if (
            self.color_transformer == 'Y'
            and self.y_max_value <= self.y_min_value
        ):
            raise ValueError('y_max_value must be greater than y_min_value')
        self.publish_period_sec = 0.0
        if float(args.publish_hz) > 0.0:
            self.publish_period_sec = 1.0 / float(args.publish_hz)
        self.last_publish = 0.0
        output_topic = args.output_topic or projection_config.get(
            'debug_topics', {}
        ).get(self.camera_name, f'/the_calibrator/projection/{self.camera_name}/image')
        self.publisher = ProjectionPublisher(self, output_topic)
        images = sensors_config.get('images', {})
        lidar = sensors_config.get('lidar', {})
        transport, image_topic = configured_image_topic(
            sensors_config, self.camera_name
        )
        msg_type = CompressedImage if transport == 'compressed' else Image
        image_config = images.get(self.camera_name, {})
        cloud_topic = lidar.get('points_topic', '/ouster/points')
        self.image_sub = message_filters.Subscriber(
            self, msg_type, image_topic, qos_profile=qos_profile(image_config.get('qos', {}))
        )
        self.cloud_sub = message_filters.Subscriber(
            self, PointCloud2, cloud_topic, qos_profile=qos_profile(lidar.get('qos', {}))
        )
        sync_config = sensors_config.get('sync', {})
        queue_size = (
            int(args.queue_size)
            if args.queue_size is not None
            else int(sync_config.get('queue_size', 20))
        )
        slop_sec = (
            float(args.slop_sec)
            if args.slop_sec is not None
            else float(sync_config.get('slop_sec', 0.05))
        )
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.cloud_sub],
            queue_size=queue_size,
            slop=slop_sec,
        )
        self.synchronizer.registerCallback(self._sync_callback)
        self.get_logger().info(
            f'Publishing {self.camera_name} projection debug image to {output_topic}'
        )
        self.get_logger().info(f'Image topic: {image_topic}; cloud topic: {cloud_topic}')

    def _load_calibration_bundle(
        self,
        args: argparse.Namespace,
        sensors_config: dict,
    ) -> tuple[CameraModel, Transform, str]:
        """Load the current intrinsic and existing extrinsic transform."""
        root = calibration_root(sensors_config)
        if args.extrinsic:
            extrinsic_path = Path(args.extrinsic)
            manifest_path = extrinsic_path.parent / 'manifest.yaml'
            if manifest_path.exists():
                manifest = read_yaml(manifest_path)
                run = CalibrationRun(extrinsic_path.parent, manifest_path, manifest)
                if manifest.get('status') != 'accepted' and not args.allow_stale_intrinsic:
                    raise ValueError(
                        'Explicit extrinsic run is not accepted; use '
                        '--allow-stale-intrinsic only for deliberate review'
                    )
            elif not args.allow_legacy_artifacts:
                raise ValueError(
                    'Legacy extrinsic has no immutable manifest; pass '
                    '--allow-legacy-artifacts for deliberate review'
                )
            else:
                intrinsic_path = (
                    Path(args.intrinsic) if args.intrinsic
                    else _default_calib_path(args, sensors_config, 'intrinsic')
                )
                return (
                    _load_camera_model(intrinsic_path),
                    _load_transform(extrinsic_path),
                    'LEGACY ARTIFACT OVERRIDE',
                )
        else:
            try:
                run = load_latest_run(root, args.camera, 'extrinsic')
            except FileNotFoundError:
                if not args.allow_legacy_artifacts:
                    raise ValueError(
                        'No accepted immutable extrinsic run; legacy files are '
                        'disabled by default'
                    )
                return (
                    _load_camera_model(
                        Path(args.intrinsic) if args.intrinsic else
                        _default_calib_path(args, sensors_config, 'intrinsic')
                    ),
                    _load_transform(
                        _default_calib_path(args, sensors_config, 'extrinsic')
                    ),
                    'LEGACY ARTIFACT OVERRIDE',
                )
        extrinsic_path = bound_artifact(
            run, 'extrinsic_artifact', 'extrinsic_sha256'
        )
        if args.intrinsic:
            intrinsic_path = Path(args.intrinsic)
        else:
            intrinsic_run = load_latest_run(root, args.camera, 'intrinsic')
            intrinsic_path = bound_artifact(
                intrinsic_run, 'intrinsic_artifact', 'intrinsic_sha256'
            )
        return (
            _load_camera_model(intrinsic_path),
            _load_transform(extrinsic_path),
            '',
        )

    def _decode_image(self, msg):
        if isinstance(msg, CompressedImage):
            return decode_compressed_image(msg)
        return decode_raw_image(msg)

    def _sync_callback(self, image_msg, cloud_msg) -> None:
        """Publish one debug overlay for a synchronized image/cloud pair."""
        now = time.monotonic()
        if self.publish_period_sec and now - self.last_publish < self.publish_period_sec:
            return
        self.last_publish = now
        try:
            image = self._decode_image(image_msg)
            cloud = decode_pointcloud2(cloud_msg)
            if (
                self.color_transformer == 'intensity'
                and 'intensity' not in cloud.fields
            ):
                raise ValueError('PointCloud2 must include an intensity field')
            require_projection_frames(
                self.transform,
                image_frame=image.frame_id,
                cloud_frame=cloud.frame_id,
            )
            sample_indices = _sample_indices(
                len(cloud.points_xyz), self.max_points
            )
            points = cloud.points_xyz[sample_indices]
            color_values = (
                cloud.fields['intensity'][sample_indices]
                if self.color_transformer == 'intensity'
                else cloud.points_xyz[sample_indices, 1]
            )
            live_size = (image.image_bgr.shape[1], image.image_bgr.shape[0])
            calibrated_size = (self.camera.width, self.camera.height)
            if live_size != calibrated_size and not self.args.allow_image_scaling:
                raise ValueError(
                    f'Intrinsic {calibrated_size[0]}x{calibrated_size[1]} vs '
                    f'live {live_size[0]}x{live_size[1]}; projection aborted. '
                    'Use --allow-image-scaling only when there is no crop/ROI.'
                )
            camera = (
                _scale_camera_model(self.camera, *live_size)
                if live_size != calibrated_size else self.camera
            )
            overlay, visible_count = _draw_debug_overlay(
                image.image_bgr,
                points,
                color_values,
                camera,
                self.transform,
                self.min_depth_m,
                self.point_radius_px,
                self.color_transformer,
                self.y_min_value,
                self.y_max_value,
            )
            self._draw_status(overlay, visible_count, len(points), image, cloud)
            self.publisher.publish(
                overlay,
                frame_id=image.frame_id,
                stamp=getattr(image_msg.header, 'stamp', None),
            )
        except Exception as exc:
            self.get_logger().error(f'Failed to publish projection debug image: {exc}')

    def _draw_status(self, image_bgr, visible_count: int, used_count: int,
                     image, cloud) -> None:
        """Draw compact debug text directly onto the overlay."""
        color_status = (
            f'intensity color: {INTENSITY_MIN:.0f}-{INTENSITY_MAX:.0f}'
            if self.color_transformer == 'intensity'
            else (
                f'Y color: {self.y_min_value:.2f}-{self.y_max_value:.2f}m '
                f'({cloud.frame_id})'
            )
        )
        lines = [
            f'{self.camera_name} projection debug',
            f'visible: {visible_count}/{used_count}  radius: {self.point_radius_px}px',
            f'{color_status}  (min red, max violet)',
            f'image: {image.frame_id}  cloud: {cloud.frame_id}',
        ]
        if self.artifact_warning:
            lines.append(self.artifact_warning)
        for idx, line in enumerate(lines):
            cv2.putText(
                image_bgr,
                line,
                (12, 28 + idx * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                lineType=cv2.LINE_AA,
            )


def main(argv: list[str] | None = None) -> int:
    """Run the projection debug ROS node."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        sensors_path=args.sensors_config,
        calibration_path=args.calibration_config,
        calib_dir=args.calib_dir,
    )
    rclpy.init(args=None)
    node = ProjectionDebugNode(args, configs.sensors, configs.calibration)
    try:
        rclpy.spin(node)
        return 0
    except KeyboardInterrupt:
        return 0
    except RuntimeError:
        if rclpy.ok():
            raise
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
