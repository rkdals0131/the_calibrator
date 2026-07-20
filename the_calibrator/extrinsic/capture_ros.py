"""ROS image preview and synchronized image/cloud capture."""

from __future__ import annotations

from dataclasses import dataclass
import time

import message_filters
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image, PointCloud2

from the_calibrator.pointcloud.pointcloud2_decode import decode_pointcloud2
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile


@dataclass(frozen=True)
class RawSyncSample:
    """Selected camera and cloud messages decoded only on operator capture."""

    image_msg: object
    cloud_msg: PointCloud2


@dataclass(frozen=True)
class DecodedSync:
    """Decoded selected-camera/cloud pair."""

    image: object
    cloud: object


class ExtrinsicCaptureNode(Node):
    """Lightweight live preview subscription for the selected camera."""

    def __init__(self, sensors_config: dict, camera: str) -> None:
        """Subscribe to the selected camera image stream."""
        super().__init__('the_calibrator_extrinsic_capture')
        self.camera = camera
        self.latest_image = None
        images = sensors_config.get('images', {})
        transport = str(images.get('image_transport', 'raw')).lower()
        msg_type = CompressedImage if transport == 'compressed' else Image
        topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
        selected_cfg = images.get(camera, {})
        selected_topic = selected_cfg.get(
            topic_key,
            f'/perception/camera/{camera}/source/image_raw',
        )
        self.create_subscription(
            msg_type,
            selected_topic,
            self._live_image_callback,
            qos_profile(selected_cfg.get('qos', {})),
        )

    def _decode_image(self, msg):
        if isinstance(msg, CompressedImage):
            return decode_compressed_image(msg)
        return decode_raw_image(msg)

    def _live_image_callback(self, msg) -> None:
        """Decode only the selected camera for preview."""
        self.latest_image = self._decode_image(msg)


class OneShotSyncNode(Node):
    """Synchronize the selected camera with LiDAR for one capture."""

    def __init__(self, sensors_config: dict, camera: str) -> None:
        """Subscribe to the selected image and cloud until one pair arrives."""
        super().__init__('the_calibrator_extrinsic_sync')
        self.latest_sync: RawSyncSample | None = None
        images = sensors_config.get('images', {})
        lidar = sensors_config.get('lidar', {})
        transport = str(images.get('image_transport', 'raw')).lower()
        msg_type = CompressedImage if transport == 'compressed' else Image
        topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
        image_cfg = images.get(camera, {})
        image_topic = image_cfg.get(
            topic_key, f'/perception/camera/{camera}/source/image_raw'
        )
        lidar_topic = lidar.get('points_topic', '/ouster/points')
        self.image_sub = message_filters.Subscriber(
            self,
            msg_type,
            image_topic,
            qos_profile=qos_profile(image_cfg.get('qos', {})),
        )
        self.cloud_sub = message_filters.Subscriber(
            self,
            PointCloud2,
            lidar_topic,
            qos_profile=qos_profile(lidar.get('qos', {})),
        )
        sync = sensors_config.get('sync', {})
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.image_sub, self.cloud_sub],
            queue_size=int(sync.get('queue_size', 20)),
            slop=float(sync.get('slop_sec', 0.05)),
        )
        self.synchronizer.registerCallback(self._sync_callback)

    def _sync_callback(self, image_msg, cloud_msg) -> None:
        """Store synchronized raw messages without decoding the cloud."""
        self.latest_sync = RawSyncSample(image_msg, cloud_msg)

    def decoded_sync(self):
        """Decode the synchronized sample after it has been captured."""
        if self.latest_sync is None:
            return None
        return DecodedSync(
            _decode_image_message(self.latest_sync.image_msg),
            decode_pointcloud2(self.latest_sync.cloud_msg),
        )


def _decode_image_message(msg):
    if isinstance(msg, CompressedImage):
        return decode_compressed_image(msg)
    return decode_raw_image(msg)


def wait_for_synced_sample(
    sensors_config: dict,
    camera: str,
    timeout_sec: float,
):
    """Wait for one selected-camera/cloud pair and decode it once."""
    node = OneShotSyncNode(sensors_config, camera)
    try:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.latest_sync is not None:
                return node.decoded_sync()
        return None
    finally:
        node.destroy_node()
