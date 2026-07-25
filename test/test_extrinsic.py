"""Tests for manual correspondence extrinsic solving."""

import numpy as np

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel, project_points, Transform
from the_calibrator.extrinsic.artifact_writer import static_transform_command


def test_static_transform_command_publishes_target_from_source():
    """
    The tf2 command must name the target frame as parent.

    ``static_transform_publisher x y z qx qy qz qw parent child`` publishes the
    pose of ``child`` in ``parent``. A solved T_camera_from_lidar therefore has
    to be published with the camera optical frame as parent; the source/target
    order would publish the inverse and mirror the sensor offset.
    """
    # Camera optical origin sits 1 m along +x of the LiDAR frame, axes aligned,
    # so p_camera = p_lidar - [1, 0, 0].
    transform = Transform(
        rotation=np.eye(3),
        translation=np.array([-1.0, 0.0, 0.0]),
        source_frame='os_lidar',
        target_frame='left_cam_optical_frame',
    )
    parts = static_transform_command(transform).split()
    assert parts[-2:] == ['left_cam_optical_frame', 'os_lidar']
    # The published translation is the LiDAR origin expressed in the camera
    # frame, which is -1 m along the camera x axis.
    assert [float(value) for value in parts[-9:-6]] == [-1.0, 0.0, 0.0]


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
