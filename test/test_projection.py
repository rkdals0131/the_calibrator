"""Tests for projection math."""

import numpy as np

from the_calibrator.calibration.projection import (
    CameraModel,
    project_camera_points,
    project_points,
    reprojection_errors,
    require_projection_frames,
    Transform,
)


def test_project_points_filters_depth_and_image_bounds():
    """Projection keeps only points in front of the camera and inside image."""
    camera = CameraModel.from_values(800, 600, 400.0, 400.0, 400.0, 300.0)
    points = np.array([
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 2.0],
        [10.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ])
    uv, mask = project_points(points, camera, Transform.identity())
    assert uv.shape == (2, 2)
    np.testing.assert_allclose(uv[0], [400.0, 300.0])
    np.testing.assert_allclose(uv[1], [600.0, 300.0])
    assert mask.tolist() == [True, True, False, False]


def test_reprojection_errors_are_zero_for_matching_pairs():
    """A matching 3D/2D pair has zero reprojection error."""
    camera = CameraModel.from_values(800, 600, 400.0, 400.0, 400.0, 300.0)
    lidar = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    image = np.array([[400.0, 300.0], [600.0, 300.0]])
    errors = reprojection_errors(image, lidar, camera, Transform.identity())
    np.testing.assert_allclose(errors, [0.0, 0.0])


def test_projection_and_reprojection_share_nonzero_distortion_model():
    """Projection and residuals agree when radial distortion is nonzero."""
    camera = CameraModel.from_values(
        800, 600, 400.0, 410.0, 400.0, 300.0,
        distortion=[-0.35, 0.12, 0.001, -0.002, 0.0],
    )
    points = np.array([[0.8, 0.4, 2.0], [-0.7, 0.3, 2.5]])
    expected = project_camera_points(points, camera)
    uv, mask = project_points(points, camera, Transform.identity())
    assert mask.all()
    np.testing.assert_allclose(uv, expected)
    np.testing.assert_allclose(
        reprojection_errors(expected, points, camera, Transform.identity()),
        np.zeros(len(points)),
        atol=1e-12,
    )


def test_transform_rejects_point_cloud_frame_mismatch():
    """A transform cannot be silently applied to another cloud frame."""
    transform = Transform(np.eye(3), np.zeros(3), 'os_lidar', 'camera_optical')
    transform.require_source_frame('os_lidar')
    with np.testing.assert_raises(ValueError):
        transform.require_source_frame('os_sensor')


def test_projection_boundary_rejects_image_target_frame_mismatch():
    """The runtime consumer checks both sides of the transform contract."""
    transform = Transform(
        np.eye(3), np.zeros(3), 'os_lidar', 'left_cam_optical_frame'
    )
    require_projection_frames(
        transform,
        image_frame='left_cam_optical_frame',
        cloud_frame='os_lidar',
    )
    with np.testing.assert_raises(ValueError):
        require_projection_frames(
            transform,
            image_frame='left_camera_link',
            cloud_frame='os_lidar',
        )
