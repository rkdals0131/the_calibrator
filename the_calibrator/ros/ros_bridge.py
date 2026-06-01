"""ROS worker node that feeds the GUI with decoded sensor data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import message_filters
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2

from the_calibrator.pointcloud.pointcloud2_decode import decode_pointcloud2
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile


@dataclass(frozen=True)
class RosSample:
    """Decoded latest ROS sample for the GUI."""

    left: Any | None
    right: Any | None
    cloud: Any | None
    sync_status: str


class RosBridge(Node):
    """ROS 2 node containing subscribers and approximate synchronization."""

    def __init__(self, sensors_config: dict[str, Any],
                 on_sample: Callable[[RosSample], None] | None = None) -> None:
        """Create subscriptions using the documented sensors config."""
        super().__init__('the_calibrator_bridge')
        self.sensors_config = sensors_config
        self.on_sample = on_sample
        self.left_info: CameraInfo | None = None
        self.right_info: CameraInfo | None = None
        self._latest_left = None
        self._latest_right = None
        self._latest_cloud = None
        self._latest_sync = None
        images = sensors_config.get('images', {})
        lidar = sensors_config.get('lidar', {})
        transport = str(images.get('image_transport', 'raw')).lower()
        left_cfg = images.get('left', {})
        right_cfg = images.get('right', {})
        left_msg = CompressedImage if transport == 'compressed' else Image
        right_msg = CompressedImage if transport == 'compressed' else Image
        left_topic = left_cfg.get(
            'compressed_topic' if transport == 'compressed' else 'raw_topic',
            '/perception/camera/left/source/image_raw',
        )
        right_topic = right_cfg.get(
            'compressed_topic' if transport == 'compressed' else 'raw_topic',
            '/perception/camera/right/source/image_raw',
        )
        lidar_topic = lidar.get('points_topic', '/ouster/points')
        self.left_sub = message_filters.Subscriber(
            self, left_msg, left_topic, qos_profile=qos_profile(left_cfg.get('qos', {}))
        )
        self.right_sub = message_filters.Subscriber(
            self, right_msg, right_topic, qos_profile=qos_profile(right_cfg.get('qos', {}))
        )
        self.cloud_sub = message_filters.Subscriber(
            self, PointCloud2, lidar_topic, qos_profile=qos_profile(lidar.get('qos', {}))
        )
        self.create_subscription(
            left_msg,
            left_topic,
            self._left_callback,
            qos_profile(left_cfg.get('qos', {})),
        )
        self.create_subscription(
            right_msg,
            right_topic,
            self._right_callback,
            qos_profile(right_cfg.get('qos', {})),
        )
        self.create_subscription(
            PointCloud2,
            lidar_topic,
            self._cloud_callback,
            qos_profile(lidar.get('qos', {})),
        )
        sync = sensors_config.get('sync', {})
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub, self.cloud_sub],
            queue_size=int(sync.get('queue_size', 20)),
            slop=float(sync.get('slop_sec', 0.05)),
        )
        self.synchronizer.registerCallback(self._sync_callback)
        self.create_subscription(
            CameraInfo,
            left_cfg.get(
                'camera_info_topic',
                '/perception/camera/left/source/camera_info',
            ),
            lambda msg: setattr(self, 'left_info', msg),
            qos_profile(left_cfg.get('qos', {})),
        )
        self.create_subscription(
            CameraInfo,
            right_cfg.get(
                'camera_info_topic',
                '/perception/camera/right/source/camera_info',
            ),
            lambda msg: setattr(self, 'right_info', msg),
            qos_profile(right_cfg.get('qos', {})),
        )

    def _decode_image(self, msg: Any) -> Any:
        """Decode a raw or compressed image message."""
        if isinstance(msg, CompressedImage):
            return decode_compressed_image(msg)
        return decode_raw_image(msg)

    def _left_callback(self, msg: Any) -> None:
        """Handle a live left image without waiting for LiDAR synchronization."""
        self._latest_left = self._decode_image(msg)
        self._emit_latest('LIVE')

    def _right_callback(self, msg: Any) -> None:
        """Handle a live right image without waiting for LiDAR synchronization."""
        self._latest_right = self._decode_image(msg)
        self._emit_latest('LIVE')

    def _cloud_callback(self, msg: PointCloud2) -> None:
        """Handle a live cloud summary without waiting for image synchronization."""
        self._latest_cloud = decode_pointcloud2(msg)
        self._emit_latest('LIVE')

    def _sync_callback(self, left_msg: Any, right_msg: Any, cloud_msg: Any) -> None:
        """Handle synchronized left/right/cloud messages."""
        left = self._decode_image(left_msg)
        right = self._decode_image(right_msg)
        cloud = decode_pointcloud2(cloud_msg)
        self._latest_left = left
        self._latest_right = right
        self._latest_cloud = cloud
        self._latest_sync = RosSample(left, right, cloud, 'SYNCED')
        self._emit_latest('SYNCED')

    def _emit_latest(self, sync_status: str) -> None:
        """Emit the most recent decoded data to optional observers."""
        if self.on_sample is not None:
            self.on_sample(RosSample(self._latest_left, self._latest_right,
                                     self._latest_cloud, sync_status))

    def latest_sample(self) -> RosSample:
        """Return the most recent decoded data."""
        return RosSample(self._latest_left, self._latest_right,
                         self._latest_cloud, 'WAITING')

    def latest_synced_sample(self) -> RosSample | None:
        """Return the latest approximate-time synchronized triple, if any."""
        return self._latest_sync


def init_ros_if_needed() -> None:
    """Initialize rclpy if it is not already initialized."""
    if not rclpy.ok():
        rclpy.init(args=None)
