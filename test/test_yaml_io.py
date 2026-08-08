"""Tests for YAML storage helpers."""

import numpy as np
import pytest

from the_calibrator.config.loader import (
    _package_root_dir,
    configured_image_topic,
    load_config_set,
)
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def test_yaml_io_round_trips_numpy_values(tmp_path):
    """Numpy arrays and scalars are written as normal YAML data."""
    output = tmp_path / 'data.yaml'
    write_yaml(output, {'array': np.array([1.0, 2.0]), 'scalar': np.float64(3.5)})
    data = read_yaml(output)
    assert data == {'array': [1.0, 2.0], 'scalar': 3.5}


def test_relative_storage_root_resolves_from_package(tmp_path):
    """The configured calib_data path is anchored to the source package."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    write_yaml(sensors, {'storage': {'root_dir': 'calib_data'}})
    write_yaml(calibration, {})

    configs = load_config_set(sensors, calibration)
    expected = _package_root_dir() / 'calib_data'
    assert configs.sensors['storage']['root_dir'] == str(expected)


def test_empty_storage_root_defaults_to_package_calib_data(tmp_path):
    """An omitted output root uses the package's existing calib_data directory."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    write_yaml(sensors, {'storage': {'root_dir': None}})
    write_yaml(calibration, {})

    configs = load_config_set(sensors, calibration)
    assert configs.sensors['storage']['root_dir'] == str(
        _package_root_dir() / 'calib_data'
    )


def test_calib_dir_override_must_remain_absolute(tmp_path):
    """An explicit CLI override is never interpreted relative to the CWD."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    write_yaml(sensors, {'storage': {'root_dir': 'calib_data'}})
    write_yaml(calibration, {})

    with pytest.raises(ValueError, match='must be absolute'):
        load_config_set(sensors, calibration, calib_dir='other_calib')


def test_calib_dir_override_is_used_outside_package(tmp_path):
    """The explicit calibration directory is the output trust boundary."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    write_yaml(sensors, {'storage': {'root_dir': None}})
    write_yaml(calibration, {})
    output = tmp_path / 'artifacts'
    configs = load_config_set(sensors, calibration, calib_dir=output)
    assert configs.sensors['storage']['root_dir'] == str(output)
    assert configs.sensors['storage']['legacy_root_dir'] == str(
        _package_root_dir() / 'calib_data'
    )


def test_config_load_rejects_unknown_image_transport(tmp_path):
    """External image transport is validated once before tool construction."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    write_yaml(sensors, {'images': {'image_transport': 'gstreamer'}})
    write_yaml(calibration, {})

    with pytest.raises(ValueError, match='must be raw or compressed'):
        load_config_set(sensors, calibration)


def test_compressed_topic_fallback_keeps_message_type_and_name_aligned():
    """A missing compressed override uses the canonical compressed suffix."""
    sensors = {'images': {'image_transport': 'compressed', 'left': {}}}
    assert configured_image_topic(sensors, 'left') == (
        'compressed',
        '/perception/camera/left/source/image_raw/compressed',
    )


def test_atomic_yaml_failure_preserves_existing_file(tmp_path, monkeypatch):
    """A failed atomic replace leaves the previously published YAML untouched."""
    import the_calibrator.storage.yaml_io as yaml_io

    output = tmp_path / 'data.yaml'
    write_yaml(output, {'value': 'old'})

    def fail_replace(_source, _destination):
        raise OSError('injected replace failure')

    monkeypatch.setattr(yaml_io.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='injected'):
        write_yaml(output, {'value': 'new'})
    assert read_yaml(output) == {'value': 'old'}
    assert list(tmp_path.glob('*.tmp')) == []
