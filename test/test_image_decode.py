"""Tests for raw and compressed ROS image decoding."""

import cv2
from cv_bridge import CvBridge
import numpy as np
from sensor_msgs.msg import CompressedImage

from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
    normalize_to_bgr,
)


def test_normalize_rgb8_to_bgr_swaps_channels():
    """RGB input is converted into OpenCV BGR order."""
    rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)
    bgr = normalize_to_bgr(rgb, 'rgb8')
    assert bgr.tolist() == [[[30, 20, 10]]]


def test_decode_raw_image_preserves_metadata_and_bgr_order():
    """Raw Image messages decode to BGR with frame and stamp metadata."""
    bridge = CvBridge()
    rgb = np.full((2, 2, 3), [255, 0, 0], dtype=np.uint8)
    msg = bridge.cv2_to_imgmsg(rgb, encoding='rgb8')
    msg.header.frame_id = 'left_cam'
    msg.header.stamp.sec = 4
    msg.header.stamp.nanosec = 500_000_000
    decoded = decode_raw_image(msg)
    assert decoded.image_bgr[0, 0].tolist() == [0, 0, 255]
    assert decoded.encoding == 'rgb8'
    assert decoded.frame_id == 'left_cam'
    assert decoded.stamp_sec == 4.5


def test_decode_compressed_image_returns_bgr():
    """Compressed image messages decode through OpenCV as BGR images."""
    source = np.zeros((8, 8, 3), dtype=np.uint8)
    source[:, :] = [0, 255, 0]
    ok, encoded = cv2.imencode('.png', source)
    assert ok
    msg = CompressedImage()
    msg.format = 'png'
    msg.data = encoded.tobytes()
    msg.header.frame_id = 'right_cam'
    decoded = decode_compressed_image(msg)
    assert decoded.image_bgr.shape == source.shape
    assert decoded.image_bgr[0, 0].tolist() == [0, 255, 0]
    assert decoded.encoding == 'compressed'
    assert decoded.frame_id == 'right_cam'
