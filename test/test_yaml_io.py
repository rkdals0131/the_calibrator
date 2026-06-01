"""Tests for YAML storage helpers."""

import numpy as np

from the_calibrator.config.loader import _package_root_dir, load_config_set
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def test_yaml_io_round_trips_numpy_values(tmp_path):
    """Numpy arrays and scalars are written as normal YAML data."""
    output = tmp_path / 'data.yaml'
    write_yaml(output, {'array': np.array([1.0, 2.0]), 'scalar': np.float64(3.5)})
    data = read_yaml(output)
    assert data == {'array': [1.0, 2.0], 'scalar': 3.5}


def test_relative_storage_root_resolves_under_package_root(tmp_path):
    """Config storage paths are stable regardless of the launch cwd."""
    sensors = tmp_path / 'sensors.yaml'
    calibration = tmp_path / 'calibration.yaml'
    vehicle_view = tmp_path / 'vehicle_view.yaml'
    write_yaml(sensors, {'storage': {'root_dir': 'calib_data'}})
    write_yaml(calibration, {})
    write_yaml(vehicle_view, {})

    configs = load_config_set(sensors, calibration, vehicle_view)

    assert configs.sensors['storage']['root_dir'] == str(
        _package_root_dir() / 'calib_data'
    )
