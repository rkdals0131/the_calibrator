"""Integration-style test for the ROS bridge subscriptions."""

import struct
import time

import numpy as np
import pytest

try:
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage, Image, PointCloud2, PointField

    from the_calibrator.ros.ros_bridge import RosBridge
except Exception as exc:  # pragma: no cover - exercised only without ROS env
    pytestmark = pytest.mark.skip(f'ROS bridge dependencies unavailable: {exc}')


def _sensors_config(transport='raw'):
    """Return a test config using the documented default topics."""
    return {
        'images': {
            'image_transport': transport,
            'left': {
                'raw_topic': '/left/image_raw',
                'compressed_topic': '/left/image_raw/compressed',
                'camera_info_topic': '/left/camera_info',
                'qos': {'reliability': 'reliable', 'depth': 10},
            },
            'right': {
                'raw_topic': '/right/image_raw',
                'compressed_topic': '/right/image_raw/compressed',
                'camera_info_topic': '/right/camera_info',
                'qos': {'reliability': 'reliable', 'depth': 10},
            },
        },
        'lidar': {
            'points_topic': '/ouster/points',
            'qos': {'reliability': 'best_effort', 'depth': 10},
        },
        'sync': {'queue_size': 10, 'slop_sec': 0.1},
    }


def _topic_config(left_topic, right_topic, cloud_topic):
    """Return a raw transport config with custom test topics."""
    config = _sensors_config()
    config['images']['left']['raw_topic'] = left_topic
    config['images']['right']['raw_topic'] = right_topic
    config['lidar']['points_topic'] = cloud_topic
    return config


def _cloud_msg():
    """Create a small PointCloud2 message with x/y/z fields."""
    msg = PointCloud2()
    msg.header.frame_id = 'os_lidar'
    msg.header.stamp.sec = 20
    msg.height = 1
    msg.width = 1
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    msg.row_step = 12
    msg.data = struct.pack('<fff', 1.0, 2.0, 3.0)
    return msg


def _compressed_msg(image):
    """Create a compressed PNG image message."""
    import cv2

    ok, encoded = cv2.imencode('.png', image)
    assert ok
    msg = CompressedImage()
    msg.format = 'png'
    msg.header.stamp.sec = 20
    msg.data = encoded.tobytes()
    return msg


def test_ros_bridge_receives_default_raw_topics():
    """Bridge receives synchronized default raw image and cloud topics."""
    if not rclpy.ok():
        rclpy.init(args=None)
        should_shutdown = True
    else:
        should_shutdown = False
    samples = []
    bridge = RosBridge(_sensors_config(), on_sample=samples.append)
    pub_node = Node('the_calibrator_test_publisher')
    left_pub = pub_node.create_publisher(Image, '/left/image_raw', 10)
    right_pub = pub_node.create_publisher(Image, '/right/image_raw', 10)
    cloud_pub = pub_node.create_publisher(PointCloud2, '/ouster/points', 10)
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(pub_node)
    try:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        msg = CvBridge().cv2_to_imgmsg(image, encoding='rgb8')
        msg.header.stamp.sec = 20
        deadline = time.time() + 3.0
        synced = None
        while time.time() < deadline and synced is None:
            left_pub.publish(msg)
            right_pub.publish(msg)
            cloud_pub.publish(_cloud_msg())
            executor.spin_once(timeout_sec=0.05)
            synced = bridge.latest_synced_sample()
        assert synced is not None
        assert synced.left.image_bgr.shape == (4, 4, 3)
        assert synced.right.image_bgr.shape == (4, 4, 3)
        assert synced.cloud.frame_id == 'os_lidar'
        assert synced.cloud.points_xyz.tolist() == [[1.0, 2.0, 3.0]]
    finally:
        executor.remove_node(bridge)
        executor.remove_node(pub_node)
        bridge.destroy_node()
        pub_node.destroy_node()
        if should_shutdown and rclpy.ok():
            rclpy.shutdown()


def test_ros_bridge_receives_default_compressed_topics():
    """Bridge receives synchronized compressed image and cloud topics."""
    if not rclpy.ok():
        rclpy.init(args=None)
        should_shutdown = True
    else:
        should_shutdown = False
    samples = []
    bridge = RosBridge(_sensors_config('compressed'), on_sample=samples.append)
    pub_node = Node('the_calibrator_compressed_test_publisher')
    left_pub = pub_node.create_publisher(
        CompressedImage, '/left/image_raw/compressed', 10
    )
    right_pub = pub_node.create_publisher(
        CompressedImage, '/right/image_raw/compressed', 10
    )
    cloud_pub = pub_node.create_publisher(PointCloud2, '/ouster/points', 10)
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(pub_node)
    try:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[:, :] = [0, 255, 0]
        msg = _compressed_msg(image)
        deadline = time.time() + 3.0
        synced = None
        while time.time() < deadline and synced is None:
            left_pub.publish(msg)
            right_pub.publish(msg)
            cloud_pub.publish(_cloud_msg())
            executor.spin_once(timeout_sec=0.05)
            synced = bridge.latest_synced_sample()
        assert synced is not None
        assert synced.left.encoding == 'compressed'
        assert synced.right.encoding == 'compressed'
        assert synced.cloud.points_xyz.tolist() == [[1.0, 2.0, 3.0]]
    finally:
        executor.remove_node(bridge)
        executor.remove_node(pub_node)
        bridge.destroy_node()
        pub_node.destroy_node()
        if should_shutdown and rclpy.ok():
            rclpy.shutdown()


def test_ros_bridge_updates_live_images_without_cloud_sync():
    """Live image callbacks update latest frames before a cloud sync arrives."""
    if not rclpy.ok():
        rclpy.init(args=None)
        should_shutdown = True
    else:
        should_shutdown = False
    config = _topic_config('/test_live/left', '/test_live/right', '/test_live/cloud')
    bridge = RosBridge(config)
    pub_node = Node('the_calibrator_live_only_test_publisher')
    left_pub = pub_node.create_publisher(Image, '/test_live/left', 10)
    right_pub = pub_node.create_publisher(Image, '/test_live/right', 10)
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(pub_node)
    try:
        bridge_msg = CvBridge()
        first = np.full((4, 4, 3), [255, 0, 0], dtype=np.uint8)
        second = np.full((4, 4, 3), [0, 255, 0], dtype=np.uint8)
        first_msg = bridge_msg.cv2_to_imgmsg(first, encoding='rgb8')
        second_msg = bridge_msg.cv2_to_imgmsg(second, encoding='rgb8')
        deadline = time.time() + 3.0
        while time.time() < deadline and bridge.latest_sample().left is None:
            left_pub.publish(first_msg)
            right_pub.publish(first_msg)
            executor.spin_once(timeout_sec=0.05)
        assert bridge.latest_sample().left is not None
        deadline = time.time() + 3.0
        while time.time() < deadline:
            left_pub.publish(second_msg)
            right_pub.publish(second_msg)
            executor.spin_once(timeout_sec=0.05)
            latest = bridge.latest_sample()
            if (
                latest.left is not None
                and latest.right is not None
                and latest.left.image_bgr[0, 0].tolist() == [0, 255, 0]
                and latest.right.image_bgr[0, 0].tolist() == [0, 255, 0]
            ):
                break
        latest = bridge.latest_sample()
        assert latest.left.image_bgr[0, 0].tolist() == [0, 255, 0]
        assert latest.right.image_bgr[0, 0].tolist() == [0, 255, 0]
        assert latest.cloud is None
        assert bridge.latest_synced_sample() is None
    finally:
        executor.remove_node(bridge)
        executor.remove_node(pub_node)
        bridge.destroy_node()
        pub_node.destroy_node()
        if should_shutdown and rclpy.ok():
            rclpy.shutdown()
