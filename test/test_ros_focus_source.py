"""ROS adapter tests for the live focus image source."""

import time

import cv2
import numpy as np
import pytest

try:
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage, Image

    from the_calibrator.ros.focus_image_source import RosFocusImageNode
except Exception as exc:  # pragma: no cover - exercised only without ROS env
    pytestmark = pytest.mark.skip(f'ROS focus dependencies unavailable: {exc}')


@pytest.mark.parametrize('transport', ['raw', 'compressed'])
def test_ros_focus_node_retains_newest_frame_and_header_metadata(transport):
    """Raw and compressed inputs preserve newest-frame identity and shape."""
    owns_ros_context = not rclpy.ok()
    if owns_ros_context:
        rclpy.init(args=None)
    config = {
        'images': {
            'image_transport': transport,
            'left': {
                'raw_topic': '/focus/left/raw',
                'compressed_topic': '/focus/left/compressed',
            },
            'right': {
                'raw_topic': '/focus/right/raw',
                'compressed_topic': '/focus/right/compressed',
            },
        }
    }
    node = RosFocusImageNode(config)
    publisher_node = Node(f'the_calibrator_focus_{transport}_publisher')
    topic = f'/focus/left/{transport}'
    message_type = CompressedImage if transport == 'compressed' else Image
    publisher = publisher_node.create_publisher(message_type, topic, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(publisher_node)
    try:
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        image[:, :, 1] = 200
        if transport == 'raw':
            message = CvBridge().cv2_to_imgmsg(image, encoding='bgr8')
        else:
            ok, encoded = cv2.imencode('.png', image)
            assert ok
            message = CompressedImage()
            message.format = 'png'
            message.data = encoded.tobytes()
        message.header.frame_id = 'left_cam_optical_frame'
        message.header.stamp.sec = 42

        deadline = time.time() + 3.0
        first = None
        while time.time() < deadline and first is None:
            publisher.publish(message)
            executor.spin_once(timeout_sec=0.05)
            first = node.latest('left')
        assert first is not None
        assert node.latest('left', first.sequence) is None

        deadline = time.time() + 3.0
        newest = None
        while time.time() < deadline and newest is None:
            publisher.publish(message)
            executor.spin_once(timeout_sec=0.05)
            newest = node.latest('left', first.sequence)
        assert newest is not None
        assert newest.sequence == first.sequence + 1
        assert newest.image.shape == (6, 8, 3)
        assert newest.source.topic == f'/focus/left/{transport}'
        assert newest.source.transport == transport
        assert (newest.source.width, newest.source.height) == (8, 6)
        assert newest.source.frame_id == 'left_cam_optical_frame'
        assert newest.source.stamp_sec == 42.0
    finally:
        executor.remove_node(node)
        executor.remove_node(publisher_node)
        node.destroy_node()
        publisher_node.destroy_node()
        if owns_ros_context and rclpy.ok():
            rclpy.shutdown()
