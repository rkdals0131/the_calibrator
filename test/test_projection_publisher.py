"""Tests for projection overlay ROS image publishing."""

import time

import numpy as np
import pytest

try:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from the_calibrator.ros.projection_publisher import ProjectionPublisher
except Exception as exc:  # pragma: no cover - exercised only without ROS env
    pytestmark = pytest.mark.skip(f'ROS publisher dependencies unavailable: {exc}')


def test_projection_publisher_emits_bgr_image_topic():
    """Projection publisher emits a sensor_msgs Image on the debug topic."""
    if not rclpy.ok():
        rclpy.init(args=None)
        should_shutdown = True
    else:
        should_shutdown = False
    node = Node('the_calibrator_projection_pub_test')
    received = []
    publisher = ProjectionPublisher(node, '/the_calibrator/test_projection')
    node.create_subscription(
        Image,
        '/the_calibrator/test_projection',
        received.append,
        qos_profile_sensor_data,
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        image = np.zeros((5, 6, 3), dtype=np.uint8)
        deadline = time.time() + 3.0
        while time.time() < deadline and not received:
            publisher.publish(image, frame_id='left_cam')
            executor.spin_once(timeout_sec=0.05)
        assert received
        assert received[-1].encoding == 'bgr8'
        assert received[-1].height == 5
        assert received[-1].width == 6
        assert received[-1].header.frame_id == 'left_cam'
    finally:
        executor.remove_node(node)
        node.destroy_node()
        if should_shutdown and rclpy.ok():
            rclpy.shutdown()
