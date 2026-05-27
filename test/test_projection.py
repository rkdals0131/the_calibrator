"""Tests for projection math."""

import numpy as np

from the_calibrator.calibration.projection import (
    CameraModel,
    project_points,
    reprojection_errors,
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
