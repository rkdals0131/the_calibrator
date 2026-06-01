"""Small typed accessors for documented config values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImageSize:
    """Configured camera image size."""

    width: int
    height: int


def image_size(sensors: dict[str, Any]) -> ImageSize:
    """Extract the fixed vehicle image size from sensors config."""
    resolution = sensors.get('images', {}).get('resolution', {})
    return ImageSize(width=int(resolution.get('width', 1600)),
                     height=int(resolution.get('height', 1200)))


def storage_root(sensors: dict[str, Any]) -> str:
    """Return the configured calibration data root directory."""
    return str(sensors.get('storage', {}).get('root_dir', 'calib_data'))
