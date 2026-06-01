"""OpenCV/V4L2 capture helpers."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2


@dataclass(frozen=True)
class CaptureSettings:
    """Requested camera settings."""

    device: str
    width: int = 1600
    height: int = 1200
    fps: float = 60.0
    fourcc: str = 'MJPG'


@dataclass(frozen=True)
class NegotiatedSettings:
    """Camera settings reported by OpenCV after negotiation."""

    device: str
    width: int
    height: int
    fps: float
    fourcc: str


class OpenCvV4L2Camera:
    """Small wrapper around cv2.VideoCapture with explicit V4L2 settings."""

    def __init__(self, settings: CaptureSettings) -> None:
        """Open the requested capture device."""
        self.settings = settings
        self.capture = cv2.VideoCapture(_device_arg(settings.device), cv2.CAP_V4L2)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f'Failed to open V4L2 camera {settings.device}')
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if settings.fourcc:
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*settings.fourcc))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(settings.width))
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(settings.height))
        self.capture.set(cv2.CAP_PROP_FPS, float(settings.fps))
        self.negotiated = NegotiatedSettings(
            device=settings.device,
            width=int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH) or settings.width),
            height=int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or settings.height),
            fps=float(self.capture.get(cv2.CAP_PROP_FPS) or settings.fps),
            fourcc=_fourcc_to_string(int(self.capture.get(cv2.CAP_PROP_FOURCC))),
        )

    def read(self):
        """Return the latest frame or None when capture fails."""
        ok, frame = self.capture.read()
        if not ok:
            return None
        return frame

    def release(self) -> None:
        """Release the capture handle."""
        self.capture.release()


def settings_from_config(config: dict[str, Any], side: str,
                         overrides: dict[str, Any] | None = None) -> CaptureSettings:
    """Read V4L2 settings for a side from sensors.yaml."""
    images = config.get('images', {})
    v4l2 = images.get('v4l2', {})
    side_config = dict(v4l2.get(side, {}))
    if overrides:
        side_config.update({k: v for k, v in overrides.items() if v is not None})
    return CaptureSettings(
        device=str(side_config.get('device', f'/dev/video{0 if side == "left" else 1}')),
        width=int(side_config.get(
            'width', images.get('resolution', {}).get('width', 1600)
        )),
        height=int(side_config.get(
            'height', images.get('resolution', {}).get('height', 1200)
        )),
        fps=float(side_config.get('fps', 60)),
        fourcc=str(side_config.get('fourcc', 'MJPG')),
    )


def _device_arg(device: str) -> int | str:
    """Use integer OpenCV device IDs for /dev/videoN paths."""
    match = re.fullmatch(r'/dev/video(\d+)', str(device))
    if match:
        return int(match.group(1))
    return device


def _fourcc_to_string(value: int) -> str:
    """Decode an integer FOURCC reported by OpenCV."""
    chars = [chr((int(value) >> 8 * idx) & 0xFF) for idx in range(4)]
    text = ''.join(chars).strip('\x00')
    return text or 'unknown'
