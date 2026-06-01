"""Calibration result path helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def calibration_root(sensors_config: dict[str, Any]) -> Path:
    """Return the configured calibration data directory."""
    storage = sensors_config.get('storage', {})
    return Path(storage.get('root_dir', 'calib_data'))


def timestamp_token() -> str:
    """Return a filename-safe timestamp token."""
    return datetime.now().strftime('%Y%m%d_%H%M%S%f')


def timestamped_calibration_path(
    sensors_config: dict[str, Any],
    camera: str,
    kind: str,
) -> Path:
    """Return a timestamped calibration YAML path."""
    return calibration_root(sensors_config) / f'{camera}_{kind}_{timestamp_token()}.yaml'


def latest_calibration_path(
    sensors_config: dict[str, Any],
    camera: str,
    kind: str,
) -> Path:
    """Return the newest timestamped calibration YAML path."""
    root = calibration_root(sensors_config)
    matches = sorted(root.glob(f'{camera}_{kind}_*.yaml'))
    if not matches:
        raise FileNotFoundError(
            f'No {camera} {kind} YAML found under {root}; pass an explicit path'
        )
    return matches[-1]


def latest_correspondence_path(sensors_config: dict[str, Any], camera: str) -> Path:
    """Return the camera-specific latest correspondence YAML path."""
    return calibration_root(sensors_config) / f'{camera}_correspondences.yaml'
