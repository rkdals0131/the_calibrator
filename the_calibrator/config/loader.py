"""Load and validate the three YAML config files used by the GUI."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml


PACKAGE_NAME = 'the_calibrator'


@dataclass(frozen=True)
class ConfigSet:
    """Container for the three user-editable config files."""

    sensors: dict[str, Any]
    calibration: dict[str, Any]
    vehicle_view: dict[str, Any]
    package_share: Path
    package_root: Path


def _package_root_dir() -> Path:
    """Return the source package root that owns config and calib_data."""
    return Path(__file__).resolve().parents[2]


def _package_share_dir() -> Path:
    """Return the installed package share directory or the source package path."""
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory(PACKAGE_NAME))
    except Exception:
        return Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping from disk."""
    with path.open('r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return data


def _resolve_storage_root(
    sensors: dict[str, Any],
    package_root: Path,
    calib_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve calibration data outside installed package code by default."""
    storage = sensors.setdefault('storage', {})
    configured = calib_dir or os.environ.get('THE_CALIBRATOR_DATA_DIR')
    if configured is None:
        configured = storage.get('root_dir')
    if configured:
        root = Path(configured).expanduser()
        if not root.is_absolute():
            raise ValueError(
                'storage.root_dir must be absolute; use --calib-dir or '
                'THE_CALIBRATOR_DATA_DIR'
            )
    else:
        xdg_data = Path(
            os.environ.get('XDG_DATA_HOME', Path.home() / '.local' / 'share')
        ).expanduser()
        root = xdg_data / PACKAGE_NAME
    storage['root_dir'] = str(root)
    storage['legacy_root_dir'] = str(package_root / 'calib_data')
    return sensors


def load_config_set(
    sensors_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    vehicle_view_path: str | Path | None = None,
    calib_dir: str | Path | None = None,
) -> ConfigSet:
    """Load the sensors, calibration, and vehicle-view config files."""
    share = _package_share_dir()
    package_root = _package_root_dir()
    config_dir = share / 'config'
    sensors_file = Path(sensors_path) if sensors_path else config_dir / 'sensors.yaml'
    calibration_file = (
        Path(calibration_path) if calibration_path else config_dir / 'calibration.yaml'
    )
    vehicle_view_file = (
        Path(vehicle_view_path) if vehicle_view_path else config_dir / 'vehicle_view.yaml'
    )
    sensors = _resolve_storage_root(
        _load_yaml(sensors_file), package_root, calib_dir=calib_dir
    )
    return ConfigSet(
        sensors=sensors,
        calibration=_load_yaml(calibration_file),
        vehicle_view=_load_yaml(vehicle_view_file),
        package_share=share,
        package_root=package_root,
    )


def require_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a nested mapping or raise a clear config error."""
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'Config key {key!r} must be a mapping')
    return value
