"""LiDAR-side ROS capture used with a direct V4L2 camera."""

from __future__ import annotations

from collections import deque

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

from the_calibrator.pointcloud.pointcloud2_decode import (
    decode_pointcloud2,
    DecodedCloud,
)
from the_calibrator.ros.qos import qos_profile


class LatestCloudNode(Node):
    """Store recent LiDAR clouds for V4L2 camera capture mode."""

    def __init__(self, sensors_config: dict, accumulation_frames: int = 1) -> None:
        """Subscribe to the configured point cloud topic."""
        super().__init__('the_calibrator_extrinsic_cloud')
        lidar = sensors_config.get('lidar', {})
        self.cloud_messages = deque(maxlen=max(1, int(accumulation_frames)))
        self.create_subscription(
            PointCloud2,
            lidar.get('points_topic', '/ouster/points'),
            self._cloud_callback,
            qos_profile(lidar.get('qos', {})),
        )

    def _cloud_callback(self, msg: PointCloud2) -> None:
        """Store the latest raw point cloud message."""
        self.cloud_messages.append(msg)

    def decoded_cloud(self):
        """Decode and combine recent clouds only when the operator captures."""
        if not self.cloud_messages:
            return None
        clouds = [decode_pointcloud2(message) for message in self.cloud_messages]
        latest = clouds[-1]
        if any(cloud.frame_id != latest.frame_id for cloud in clouds):
            raise ValueError('Accumulated point clouds use different frame_ids')
        common_fields = set(latest.fields)
        for cloud in clouds[:-1]:
            common_fields.intersection_update(cloud.fields)
        return DecodedCloud(
            points_xyz=np.concatenate([cloud.points_xyz for cloud in clouds]),
            fields={
                name: np.concatenate([cloud.fields[name] for cloud in clouds])
                for name in common_fields
            },
            frame_id=latest.frame_id,
            stamp_sec=latest.stamp_sec,
        )


def v4l2_overrides(args) -> dict[str, object]:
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
