"""Tests for YAML storage helpers."""

import numpy as np

from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def test_yaml_io_round_trips_numpy_values(tmp_path):
    """Numpy arrays and scalars are written as normal YAML data."""
    output = tmp_path / 'data.yaml'
    write_yaml(output, {'array': np.array([1.0, 2.0]), 'scalar': np.float64(3.5)})
    data = read_yaml(output)
    assert data == {'array': [1.0, 2.0], 'scalar': 3.5}
