"""Newest-frame ROS image source for intrinsic calibration."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from the_calibrator.config.loader import configured_image_topic
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.latest_frame import CapturedFrame, RateMeter
from the_calibrator.ros.qos import qos_profile


@dataclass(frozen=True)
class IntrinsicImageSource:
    """ROS source and header metadata attached to a received image."""

    topic: str
    transport: str
    width: int
    height: int
    encoding: str
    frame_id: str
    stamp_sec: float


class IntrinsicImageNode(Node):
    """Decode camera messages and retain only the newest complete frame."""

    def __init__(self, sensors_config: dict, camera: str) -> None:
        """Subscribe to one configured camera with a depth-one queue."""
        super().__init__('the_calibrator_intrinsic')
        images = sensors_config.get('images', {})
        camera_config = images.get(camera, {})
        self.transport, self.topic = configured_image_topic(
            sensors_config, camera
        )
        message_type = (
            CompressedImage if self.transport == 'compressed' else Image
        )
        self._lock = threading.Lock()
        self._sequence = 0
        self._rate = RateMeter()
        self._latest: CapturedFrame | None = None
        self._error: str | None = None
        latest_qos = dict(camera_config.get('qos', {}))
        latest_qos.update({'history': 'keep_last', 'depth': 1})
        self.create_subscription(
            message_type,
            self.topic,
            self._receive,
            qos_profile(latest_qos),
        )

    def _receive(self, msg) -> None:
        """Decode one external message and atomically publish it as latest."""
        try:
            decoded = (
                decode_compressed_image(msg)
                if self.transport == 'compressed'
                else decode_raw_image(msg)
            )
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
            return

        now = time.monotonic()
        height, width = decoded.image_bgr.shape[:2]
        with self._lock:
            self._sequence += 1
            self._latest = CapturedFrame(
                sequence=self._sequence,
                image=decoded.image_bgr,
                captured_at=now,
                capture_fps=self._rate.tick(now),
                source=IntrinsicImageSource(
                    topic=self.topic,
                    transport=self.transport,
                    width=width,
                    height=height,
                    encoding=decoded.encoding,
                    frame_id=decoded.frame_id,
                    stamp_sec=decoded.stamp_sec,
                ),
            )
            self._error = None

    def latest(self, after_sequence: int = -1) -> CapturedFrame | None:
        """Return the latest frame when it is newer than the caller's copy."""
        with self._lock:
            if self._latest is None or self._latest.sequence <= after_sequence:
                return None
            return self._latest

    def error(self) -> str | None:
        """Return the latest image decode error, if any."""
        with self._lock:
            return self._error
