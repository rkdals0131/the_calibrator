"""Newest-frame ROS image source for the live focus tool."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image

from the_calibrator.config.loader import configured_image_topic
from the_calibrator.focus.pipeline import CapturedFrame, RateMeter
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile


@dataclass(frozen=True)
class RosImageSource:
    """ROS source and header metadata for one received image."""

    topic: str
    transport: str
    width: int
    height: int
    encoding: str
    frame_id: str
    stamp_sec: float


class RosFocusImageNode(Node):
    """Retain only the newest decoded image from each configured ROS topic."""

    def __init__(self, sensors_config: dict) -> None:
        """Subscribe to the configured left and right image streams."""
        super().__init__('the_calibrator_live_focus')
        images = sensors_config.get('images', {})
        self.transport = str(images.get('image_transport', 'raw'))
        self._lock = threading.Lock()
        self._latest: dict[str, CapturedFrame] = {}
        self._sequences = {'left': 0, 'right': 0}
        self._rates = {'left': RateMeter(), 'right': RateMeter()}
        self._errors: dict[str, str | None] = {'left': None, 'right': None}
        self.topics: dict[str, str] = {}
        message_type = CompressedImage if self.transport == 'compressed' else Image
        for side in ('left', 'right'):
            image_config = images.get(side, {})
            _transport, topic = configured_image_topic(sensors_config, side)
            self.topics[side] = str(topic)
            focus_qos = dict(image_config.get('qos', {}))
            focus_qos.update({'history': 'keep_last', 'depth': 1})
            self.create_subscription(
                message_type,
                topic,
                lambda msg, side=side: self._receive(side, msg),
                qos_profile(focus_qos),
            )

    def _receive(self, side: str, msg) -> None:
        """Decode one external ROS message and atomically publish it as latest."""
        try:
            decoded = (
                decode_compressed_image(msg)
                if self.transport == 'compressed'
                else decode_raw_image(msg)
            )
        except Exception as exc:
            with self._lock:
                self._errors[side] = str(exc)
            return
        now = time.monotonic()
        height, width = decoded.image_bgr.shape[:2]
        with self._lock:
            sequence = self._sequences[side] + 1
            self._sequences[side] = sequence
            self._latest[side] = CapturedFrame(
                sequence=sequence,
                image=decoded.image_bgr,
                captured_at=now,
                capture_fps=self._rates[side].tick(now),
                source=RosImageSource(
                    topic=self.topics[side],
                    transport=self.transport,
                    width=width,
                    height=height,
                    encoding=decoded.encoding,
                    frame_id=decoded.frame_id,
                    stamp_sec=decoded.stamp_sec,
                ),
            )
            self._errors[side] = None

    def latest(self, side: str, after_sequence: int = -1) -> CapturedFrame | None:
        """Return the newest side frame if the caller has not displayed it."""
        with self._lock:
            frame = self._latest.get(side)
            if frame is None or frame.sequence <= after_sequence:
                return None
            return frame

    def error(self, side: str) -> str | None:
        """Return the latest decode error for one side."""
        with self._lock:
            return self._errors[side]
