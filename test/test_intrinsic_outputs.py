"""Tests for intrinsic calibration output helpers."""

import numpy as np

from the_calibrator.calibration.fisheye_candidate import (
    report_to_dict,
    unavailable_report,
)
from the_calibrator.calibration.intrinsic import corner_coverage_heatmap


def test_corner_coverage_heatmap_counts_grid_cells():
    """Coverage heatmap counts observed corners by image-space grid cell."""
    corners = [np.array([[[10.0, 10.0]], [[790.0, 590.0]], [[400.0, 300.0]]])]
    heatmap = corner_coverage_heatmap(corners, (800, 600), (4, 3))
    assert heatmap['counts'][0][0] == 1
    assert heatmap['counts'][2][3] == 1
    assert sum(sum(row) for row in heatmap['counts']) == 3


def test_fisheye_report_serializes_to_yaml_safe_mapping():
    """Fisheye reports serialize to plain YAML-safe values."""
    report = unavailable_report('not enough data')
    assert report_to_dict(report) == {
        'available': False,
        'rms_px': None,
        'note': 'not enough data',
    }
