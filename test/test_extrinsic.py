"""Tests for manual correspondence extrinsic solving."""

import numpy as np

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel, project_points, Transform


def test_solve_camera_from_lidar_recovers_identity_transform():
    """Solver recovers identity when LiDAR points are already camera-frame points."""
    camera = CameraModel.from_values(800, 600, 500.0, 500.0, 400.0, 300.0)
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
    pairs = [
        Correspondence(idx, tuple(image_uv), tuple(point_xyz))
        for idx, (image_uv, point_xyz) in enumerate(zip(uv, points))
    ]
    transform = solve_camera_from_lidar(
        pairs,
        camera,
        source_frame='os_lidar',
        target_frame='left_cam_optical_frame',
    )
    np.testing.assert_allclose(transform.rotation, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(transform.translation, np.zeros(3), atol=1e-5)
    assert transform.source_frame == 'os_lidar'
    assert transform.target_frame == 'left_cam_optical_frame'
