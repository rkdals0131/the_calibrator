"""Tests for separated command-line calibration tools."""

import numpy as np

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    correspondence_to_dict,
)
from the_calibrator.calibration.intrinsic import camera_info_yaml, IntrinsicResult
from the_calibrator.calibration.projection import CameraModel, project_points, Transform
from the_calibrator.storage.yaml_io import read_yaml, write_yaml
from the_calibrator.tools import extrinsic_calibrator
from the_calibrator.tools.extrinsic_calibrator import _append_correspondences


def test_extrinsic_cli_solves_from_current_session_defaults(tmp_path):
    """Extrinsic CLI reads default current-session YAMLs and writes a transform."""
    current = tmp_path / 'current'
    camera = CameraModel.from_values(800, 600, 500.0, 500.0, 400.0, 300.0)
    intrinsic = IntrinsicResult(camera, 0.1, 12, (800, 600))
    write_yaml(current / 'left_intrinsic.yaml',
               camera_info_yaml(intrinsic, 'left_camera'))
    points = np.array([
        [-0.5, -0.3, 3.0],
        [0.5, -0.3, 3.2],
        [-0.5, 0.3, 3.4],
        [0.5, 0.3, 3.6],
        [0.0, 0.0, 4.0],
        [0.2, -0.4, 4.2],
        [-0.2, 0.4, 4.4],
    ])
    uv, mask = project_points(points, camera, Transform.identity())
    assert mask.all()
    correspondences = [
        Correspondence(idx + 1, tuple(image_uv), tuple(point_xyz))
        for idx, (image_uv, point_xyz) in enumerate(zip(uv, points))
    ]
    write_yaml(current / 'left_correspondences.yaml', {
        'correspondences': [
            correspondence_to_dict(item) for item in correspondences
        ],
    })
    sensors = tmp_path / 'sensors.yaml'
    write_yaml(sensors, {
        'storage': {
            'root_dir': str(tmp_path),
            'current_dir_name': 'current',
        },
    })
    output = current / 'left_extrinsic.yaml'
    assert extrinsic_calibrator.main([
        '--camera', 'left',
        '--sensors-config', str(sensors),
        '--output', str(output),
        '--solve-only',
    ]) == 0
    data = read_yaml(output)
    matrix = np.asarray(data['T_camera_optical_from_lidar'])
    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-5)


def test_tool_modules_import():
    """All console script modules import without executing their workflows."""
    modules = [
        'the_calibrator.tools.fov_simulator',
        'the_calibrator.tools.intrinsic_calibrator',
        'the_calibrator.tools.live_focus_fov',
    ]
    for module in modules:
        __import__(module)


def test_extrinsic_append_preserves_existing_correspondence_yaml(tmp_path):
    """Integrated extrinsic capture appends new pairs under one YAML."""
    path = tmp_path / 'left_correspondences.yaml'
    write_yaml(path, {
        'camera': 'left',
        'captures': [],
        'correspondences': [
            correspondence_to_dict(Correspondence(
                1, (10.0, 20.0), (1.0, 2.0, 3.0)
            )),
        ],
    })
    added = _append_correspondences(
        path,
        'left',
        {'id': 7, 'sync_stamp_sec': 12.5},
        tmp_path / 'left.png',
        tmp_path / 'cloud.pcd',
        [(30.0, 40.0), (50.0, 60.0)],
        [(4.0, 5.0, 6.0), (7.0, 8.0, 9.0)],
    )
    data = read_yaml(path)
    assert added == 2
    assert [row['id'] for row in data['correspondences']] == [1, 2, 3]
    assert data['captures'][0]['sample_id'] == 7
    assert data['correspondences'][1]['sample_id'] == 7
