"""Publish projection verification images."""

from __future__ import annotations

from typing import Any

from cv_bridge import CvBridge
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class ProjectionPublisher:
    """ROS 2 image publisher for projection debug overlays."""

    def __init__(self, node: Any, topic: str) -> None:
        """Create a publisher on the supplied node."""
        self._bridge = CvBridge()
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._publisher = node.create_publisher(Image, topic, qos)

    def publish(self, image_bgr: Any, frame_id: str = '', stamp: Any = None) -> None:
        """Publish a BGR OpenCV image."""
        msg = self._bridge.cv2_to_imgmsg(image_bgr, encoding='bgr8')
        msg.header.frame_id = frame_id
        if stamp is not None:
            msg.header.stamp = stamp
        self._publisher.publish(msg)
