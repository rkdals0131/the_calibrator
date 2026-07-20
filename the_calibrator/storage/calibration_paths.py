"""Calibration result path helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from the_calibrator.storage.artifacts import bound_artifact, load_latest_run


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
    pointer = root / 'latest' / f'{camera}_{kind}.yaml'
    if pointer.exists():
        run = load_latest_run(root, camera, kind)
        return bound_artifact(run, f'{kind}_artifact', f'{kind}_sha256')
    matches = sorted(root.glob(f'{camera}_{kind}_*.yaml'))
    if not matches:
        legacy_root = sensors_config.get('storage', {}).get('legacy_root_dir')
        if legacy_root:
            matches = sorted(Path(legacy_root).glob(f'{camera}_{kind}_*.yaml'))
    if not matches:
        raise FileNotFoundError(
            f'No {camera} {kind} YAML found under {root}; pass an explicit path'
        )
    return matches[-1]


def latest_correspondence_path(sensors_config: dict[str, Any], camera: str) -> Path:
    """Return the camera-specific latest correspondence YAML path."""
    return calibration_root(sensors_config) / f'{camera}_correspondences.yaml'
