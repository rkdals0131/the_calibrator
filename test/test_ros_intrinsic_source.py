"""ROS adapter tests for the intrinsic newest-frame source."""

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

    from the_calibrator.ros.intrinsic_image_source import IntrinsicImageNode
except Exception as exc:  # pragma: no cover - exercised only without ROS env
    pytestmark = pytest.mark.skip(f'ROS intrinsic dependencies unavailable: {exc}')


@pytest.mark.parametrize('transport', ['raw', 'compressed'])
def test_intrinsic_source_retains_newest_frame_and_header(transport):
    """Raw and compressed input preserve latest identity and metadata."""
    owns_ros_context = not rclpy.ok()
    if owns_ros_context:
        rclpy.init(args=None)
    topic = f'/intrinsic/source/{transport}'
    config = {
        'images': {
            'image_transport': transport,
            'camera': {
                'raw_topic': '/intrinsic/source/raw',
                'compressed_topic': '/intrinsic/source/compressed',
            },
        },
    }
    node = IntrinsicImageNode(config, 'camera')
    publisher_node = Node(f'intrinsic_{transport}_publisher')
    message_type = CompressedImage if transport == 'compressed' else Image
    publisher = publisher_node.create_publisher(message_type, topic, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(publisher_node)
    try:
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        image[:, :, 2] = 210
        if transport == 'raw':
            message = CvBridge().cv2_to_imgmsg(image, encoding='bgr8')
        else:
            ok, encoded = cv2.imencode('.png', image)
            assert ok
            message = CompressedImage()
            message.format = 'png'
            message.data = encoded.tobytes()
        message.header.frame_id = 'calibration_camera_optical_frame'
        message.header.stamp.sec = 24

        deadline = time.time() + 3.0
        first = None
        while time.time() < deadline and first is None:
            publisher.publish(message)
            executor.spin_once(timeout_sec=0.05)
            first = node.latest()
        assert first is not None
        assert node.latest(first.sequence) is None

        deadline = time.time() + 3.0
        newest = None
        while time.time() < deadline and newest is None:
            publisher.publish(message)
            executor.spin_once(timeout_sec=0.05)
            newest = node.latest(first.sequence)
        assert newest is not None
        assert newest.sequence == first.sequence + 1
        assert newest.image.shape == (6, 8, 3)
        assert newest.source.topic == topic
        assert newest.source.transport == transport
        assert (newest.source.width, newest.source.height) == (8, 6)
        assert newest.source.frame_id == 'calibration_camera_optical_frame'
        assert newest.source.stamp_sec == 24.0
    finally:
        executor.remove_node(node)
        executor.remove_node(publisher_node)
        node.destroy_node()
        publisher_node.destroy_node()
        if owns_ros_context and rclpy.ok():
            rclpy.shutdown()
