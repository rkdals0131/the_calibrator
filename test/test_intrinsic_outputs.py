"""Tests for intrinsic calibration output helpers."""

import cv2
import numpy as np

from the_calibrator.calibration.fisheye_candidate import (
    report_to_dict,
    unavailable_report,
)
from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    corner_coverage_heatmap,
)
from the_calibrator.charuco.board import CharucoBoardConfig, create_board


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


def test_charuco_calibration_runs_with_installed_opencv_api():
    """Calibration works even without calibrateCameraCharuco."""
    board = create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))
    object_points = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    camera_matrix = np.array(
        [[700.0, 0.0, 400.0], [0.0, 700.0, 300.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion = np.zeros((5, 1), dtype=np.float64)
    all_corners = []
    all_ids = []
    poses = [
        ([0.05, 0.02, 0.00], [-0.12, -0.09, 1.0]),
        ([0.02, -0.06, 0.08], [-0.05, -0.07, 1.1]),
        ([-0.04, 0.05, -0.08], [-0.10, -0.03, 0.95]),
        ([0.07, -0.02, 0.04], [-0.02, -0.10, 1.05]),
        ([-0.03, -0.04, 0.06], [-0.15, -0.05, 1.15]),
    ]
    for rvec, tvec in poses:
        projected, _jacobian = cv2.projectPoints(
            object_points,
            np.asarray(rvec, dtype=np.float64),
            np.asarray(tvec, dtype=np.float64),
            camera_matrix,
            distortion,
        )
        all_corners.append(projected.astype(np.float32))
        all_ids.append(ids.copy())

    result = calibrate_charuco_pinhole(all_corners, all_ids, board, (800, 600))

    assert np.isfinite(result.rms_px)
    assert result.rms_px < 1e-3
    assert result.valid_image_count == len(poses)
    assert result.camera.camera_matrix.shape == (3, 3)
