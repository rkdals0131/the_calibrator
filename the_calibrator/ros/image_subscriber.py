"""Image message decoding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
from cv_bridge import CvBridge
import numpy as np

from the_calibrator.pointcloud.pointcloud2_decode import stamp_to_sec


@dataclass(frozen=True)
class DecodedImage:
    """Decoded image and metadata."""

    image_bgr: np.ndarray
    encoding: str
    frame_id: str
    stamp_sec: float


_BRIDGE = CvBridge()


def normalize_to_bgr(image: np.ndarray, encoding: str) -> np.ndarray:
    """Normalize raw ROS image encodings to OpenCV BGR uint8."""
    enc = str(encoding).lower()
    if enc == 'bgr8':
        return image.copy()
    if enc == 'rgb8':
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if enc == 'mono8':
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    converted = _BRIDGE.cv2_to_imgmsg(image, encoding=encoding)
    return _BRIDGE.imgmsg_to_cv2(converted, desired_encoding='bgr8')


def decode_raw_image(msg: Any) -> DecodedImage:
    """Decode sensor_msgs/msg/Image to BGR."""
    raw = _BRIDGE.imgmsg_to_cv2(msg, desired_encoding='passthrough')
    bgr = normalize_to_bgr(raw, msg.encoding)
    return DecodedImage(
        image_bgr=bgr,
        encoding=str(msg.encoding),
        frame_id=str(getattr(msg.header, 'frame_id', '')),
        stamp_sec=stamp_to_sec(getattr(msg.header, 'stamp', None)),
    )


def decode_compressed_image(msg: Any) -> DecodedImage:
    """Decode sensor_msgs/msg/CompressedImage to BGR."""
    buffer = np.frombuffer(msg.data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Failed to decode compressed image')
    return DecodedImage(
        image_bgr=image,
        encoding='compressed',
        frame_id=str(getattr(msg.header, 'frame_id', '')),
        stamp_sec=stamp_to_sec(getattr(msg.header, 'stamp', None)),
    )
