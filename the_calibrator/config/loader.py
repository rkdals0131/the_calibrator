"""Load and validate the YAML config files used by the calibration tools."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import yaml


PACKAGE_NAME = 'the_calibrator'


@dataclass(frozen=True)
class ConfigSet:
    """Container for the user-editable config files."""

    sensors: dict[str, Any]
    calibration: dict[str, Any]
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


def _canonicalize_image_transport(sensors: dict[str, Any]) -> None:
    """Validate and normalize the external image transport setting once."""
    images = sensors.setdefault('images', {})
    if not isinstance(images, dict):
        raise ValueError("Config key 'images' must be a mapping")
    transport = str(images.get('image_transport', 'raw')).lower()
    if transport not in {'raw', 'compressed'}:
        raise ValueError('images.image_transport must be raw or compressed')
    images['image_transport'] = transport


def configured_image_topic(
    sensors: dict[str, Any],
    camera: str,
) -> tuple[str, str]:
    """Return the canonical transport and configured topic for one camera."""
    images = sensors.get('images', {})
    transport = str(images.get('image_transport', 'raw'))
    topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
    base_topic = f'/perception/camera/{camera}/source/image_raw'
    default_topic = (
        f'{base_topic}/compressed' if transport == 'compressed' else base_topic
    )
    camera_config = images.get(camera, {})
    return transport, str(camera_config.get(topic_key, default_topic))


def load_config_set(
    sensors_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    calib_dir: str | Path | None = None,
) -> ConfigSet:
    """Load the sensors and calibration config files."""
    share = _package_share_dir()
    package_root = _package_root_dir()
    config_dir = share / 'config'
    sensors_file = Path(sensors_path) if sensors_path else config_dir / 'sensors.yaml'
    calibration_file = (
        Path(calibration_path) if calibration_path else config_dir / 'calibration.yaml'
    )
    sensors = _load_yaml(sensors_file)
    _canonicalize_image_transport(sensors)
    sensors = _resolve_storage_root(sensors, package_root, calib_dir=calib_dir)
    return ConfigSet(
        sensors=sensors,
        calibration=_load_yaml(calibration_file),
        package_share=share,
        package_root=package_root,
    )


def require_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a nested mapping or raise a clear config error."""
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f'Config key {key!r} must be a mapping')
    return value
