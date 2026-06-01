"""OpenCV/V4L2 capture helpers."""

from __future__ import annotations

from dataclasses import dataclass
import re
import subprocess
import sys
from typing import Any

import cv2


@dataclass(frozen=True)
class CaptureSettings:
    """Requested camera settings."""

    device: str
    width: int = 1600
    height: int = 1200
    fps: float = 20.0
    fourcc: str = 'MJPG'
    auto_exposure: bool = False
    exposure: int | None = 156
    gain: int | None = 0
    power_line_frequency: int | None = 2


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
        _apply_v4l2_controls(settings)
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
        fps=float(side_config.get('fps', 20)),
        fourcc=str(side_config.get('fourcc', 'MJPG')),
        auto_exposure=bool(side_config.get('auto_exposure', False)),
        exposure=_optional_int(side_config.get('exposure', 156)),
        gain=_optional_int(side_config.get('gain', 0)),
        power_line_frequency=_optional_int(
            side_config.get('power_line_frequency', 2)
        ),
    )


def _device_arg(device: str) -> int | str:
    """Use integer OpenCV device IDs for /dev/videoN paths."""
    match = re.fullmatch(r'/dev/video(\d+)', str(device))
    if match:
        return int(match.group(1))
    return device


def _apply_v4l2_controls(settings: CaptureSettings) -> None:
    """Apply exposure-related controls through v4l2-ctl when available."""
    _set_v4l2_control(
        settings.device,
        'auto_exposure',
        3 if settings.auto_exposure else 1,
    )
    if not settings.auto_exposure and settings.exposure is not None:
        _set_v4l2_control(settings.device, 'exposure_time_absolute', settings.exposure)
    if settings.gain is not None:
        _set_v4l2_control(settings.device, 'gain', settings.gain)
    if settings.power_line_frequency is not None:
        _set_v4l2_control(
            settings.device,
            'power_line_frequency',
            settings.power_line_frequency,
        )


def _set_v4l2_control(device: str, control: str, value: int) -> None:
    """Best-effort wrapper for setting one V4L2 control."""
    try:
        result = subprocess.run(
            ['v4l2-ctl', '-d', str(device), '-c', f'{control}={int(value)}'],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print('v4l2-ctl not found; skipping camera controls', file=sys.stderr)
        return
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        print(
            f'Failed to set {control}={value} on {device}: {message}',
            file=sys.stderr,
        )


def _optional_int(value: Any) -> int | None:
    """Convert optional YAML/CLI control values to int."""
    if value is None or value == '':
        return None
    return int(value)


def _fourcc_to_string(value: int) -> str:
    """Decode an integer FOURCC reported by OpenCV."""
    chars = [chr((int(value) >> 8 * idx) & 0xFF) for idx in range(4)]
    text = ''.join(chars).strip('\x00')
    return text or 'unknown'
