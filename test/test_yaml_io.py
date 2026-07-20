"""Tests for YAML storage helpers."""

import numpy as np
import pytest

from the_calibrator.config.loader import _package_root_dir, load_config_set
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def test_yaml_io_round_trips_numpy_values(tmp_path):
    """Numpy arrays and scalars are written as normal YAML data."""
    output = tmp_path / 'data.yaml'
    write_yaml(output, {'array': np.array([1.0, 2.0]), 'scalar': np.float64(3.5)})
    data = read_yaml(output)
    assert data == {'array': [1.0, 2.0], 'scalar': 3.5}


def test_explicit_storage_root_must_be_absolute(tmp_path):
    """Relative output roots cannot accidentally resolve inside installed code."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    vehicle_view = tmp_path / 'vehicle_view.yaml'
    write_yaml(sensors, {'storage': {'root_dir': 'calib_data'}})
    write_yaml(calibration, {})
    write_yaml(vehicle_view, {})

    with pytest.raises(ValueError, match='must be absolute'):
        load_config_set(sensors, calibration, vehicle_view)


def test_calib_dir_override_is_used_outside_package(tmp_path):
    """The explicit calibration directory is the output trust boundary."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    vehicle_view = tmp_path / 'vehicle_view.yaml'
    write_yaml(sensors, {'storage': {'root_dir': None}})
    write_yaml(calibration, {})
    write_yaml(vehicle_view, {})
    output = tmp_path / 'artifacts'
    configs = load_config_set(
        sensors, calibration, vehicle_view, calib_dir=output
    )
    assert configs.sensors['storage']['root_dir'] == str(output)
    assert configs.sensors['storage']['legacy_root_dir'] == str(
        _package_root_dir() / 'calib_data'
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
