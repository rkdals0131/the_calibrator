"""Tests for fixed-intrinsic ChArUco stereo calibration."""

import cv2
import numpy as np
import pytest

from the_calibrator.calibration.projection import CameraModel
from the_calibrator.calibration.stereo import (
    solve_stereo_charuco,
    stereo_result_yaml,
    StereoObservation,
)
from the_calibrator.charuco.board import (
    board_corners,
    CharucoBoardConfig,
    create_board,
)
from the_calibrator.storage.artifacts import publish_intrinsic_run
from the_calibrator.tools.stereo_calibrator import (
    _accepted_intrinsic,
    _default_output,
    _validate_sample_contract,
    StereoSyncSample,
)


def _camera() -> CameraModel:
    return CameraModel.from_values(
        800,
        600,
        700.0,
        705.0,
        400.0,
        300.0,
        [-0.03, 0.01, 0.0005, -0.0003, 0.0],
    )


def _board():
    return create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))


def test_stereo_live_sample_requires_bound_size_frames_and_sync():
    """Live stereo capture cannot drift from its accepted intrinsic contract."""
    sample = StereoSyncSample(
        np.zeros((600, 800, 3), dtype=np.uint8),
        np.zeros((600, 800, 3), dtype=np.uint8),
        10.0,
        10.01,
        'left_cam_optical_frame',
        'right_cam_optical_frame',
    )
    _validate_sample_contract(
        sample,
        image_size=(800, 600),
        left_frame='left_cam_optical_frame',
        right_frame='right_cam_optical_frame',
        max_delta_sec=0.05,
    )
    with pytest.raises(ValueError, match='Right live image frame'):
        _validate_sample_contract(
            sample,
            image_size=(800, 600),
            left_frame='left_cam_optical_frame',
            right_frame='wrong_frame',
            max_delta_sec=0.05,
        )


def _synthetic_observations(board, left_camera, right_camera):
    object_points = np.asarray(board_corners(board), dtype=np.float64)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    true_rotation, _jacobian = cv2.Rodrigues(
        np.asarray([0.004, -0.018, 0.006], dtype=np.float64)
    )
    true_translation = np.asarray([-0.082, 0.001, 0.002], dtype=np.float64)
    observations = []
    for index in range(10):
        board_rvec = np.asarray([
            -0.08 + 0.018 * index,
            0.05 * ((index % 3) - 1),
            -0.04 + 0.01 * index,
        ])
        board_rotation, _jacobian = cv2.Rodrigues(board_rvec)
        board_translation = np.asarray([
            -0.13 + 0.025 * (index % 4),
            -0.08 + 0.02 * (index % 3),
            0.9 + 0.06 * index,
        ])
        right_board_rotation = true_rotation @ board_rotation
        right_board_translation = (
            true_rotation @ board_translation + true_translation
        )
        right_board_rvec, _jacobian = cv2.Rodrigues(right_board_rotation)
        left_corners, _jacobian = cv2.projectPoints(
            object_points,
            board_rvec,
            board_translation,
            left_camera.camera_matrix,
            left_camera.distortion,
        )
        right_corners, _jacobian = cv2.projectPoints(
            object_points,
            right_board_rvec,
            right_board_translation,
            right_camera.camera_matrix,
            right_camera.distortion,
        )
        if index % 2:
            right_corners = right_corners[::-1]
            right_ids = ids[::-1]
        else:
            right_ids = ids
        observations.append(StereoObservation(
            left_corners.astype(np.float32),
            ids.copy(),
            right_corners.astype(np.float32),
            right_ids.copy(),
            0.003 + index * 0.0001,
        ))
    return observations, true_rotation, true_translation


def test_stereo_solver_recovers_right_from_left_with_fixed_intrinsics():
    """Common ChArUco IDs preserve identity and recover the relative pose."""
    board = _board()
    left_camera = _camera()
    right_camera = _camera()
    left_matrix_before = left_camera.camera_matrix.copy()
    observations, true_rotation, true_translation = _synthetic_observations(
        board, left_camera, right_camera
    )

    result = solve_stereo_charuco(
        observations,
        board,
        left_camera,
        right_camera,
        (800, 600),
        min_common_corners=8,
    )

    np.testing.assert_allclose(
        result.rotation_right_from_left, true_rotation, atol=2e-5
    )
    np.testing.assert_allclose(
        result.translation_right_from_left_m, true_translation, atol=2e-5
    )
    np.testing.assert_array_equal(left_camera.camera_matrix, left_matrix_before)
    assert result.rms_px < 1e-4
    assert result.capture_count == 10
    assert result.common_corner_counts == (20,) * 10
    assert result.max_sync_stamp_delta_sec == pytest.approx(0.0039)
    assert result.baseline_m == pytest.approx(
        np.linalg.norm(true_translation), abs=2e-5
    )


def test_stereo_solver_rejects_capture_intrinsic_resolution_mismatch():
    """The solve boundary rejects a capture size incompatible with intrinsics."""
    board = _board()
    camera = _camera()
    observations, _rotation, _translation = _synthetic_observations(
        board, camera, camera
    )
    with pytest.raises(ValueError, match='Left intrinsic image size'):
        solve_stereo_charuco(
            observations, board, camera, camera, (1280, 720)
        )


def test_stereo_yaml_names_transform_direction_and_baseline():
    """The file contract exposes T_right_from_left without frame ambiguity."""
    board = _board()
    camera = _camera()
    observations, _rotation, _translation = _synthetic_observations(
        board, camera, camera
    )
    result = solve_stereo_charuco(
        observations, board, camera, camera, (800, 600)
    )
    data = stereo_result_yaml(
        result,
        source_frame='left_cam_optical_frame',
        target_frame='right_cam_optical_frame',
        image_size=(800, 600),
        left_intrinsic={'run_id': 'left-run', 'sha256': 'left-sha'},
        right_intrinsic={'run_id': 'right-run', 'sha256': 'right-sha'},
    )
    matrix = np.asarray(data['T_right_from_left'])
    assert matrix.shape == (4, 4)
    assert data['transform_direction'] == 'right_from_left'
    assert data['source_frame'] == 'left_cam_optical_frame'
    assert data['target_frame'] == 'right_cam_optical_frame'
    assert data['baseline_m'] == pytest.approx(result.baseline_m)
    assert data['left_intrinsic']['run_id'] == 'left-run'


def _intrinsic_data(camera_name: str) -> dict:
    camera = _camera()
    return {
        'image_width': camera.width,
        'image_height': camera.height,
        'camera_name': camera_name,
        'camera_matrix': {
            'rows': 3,
            'cols': 3,
            'data': camera.camera_matrix.reshape(-1).tolist(),
        },
        'distortion_model': camera.distortion_model,
        'distortion_coefficients': {
            'rows': 1,
            'cols': 5,
            'data': camera.distortion.reshape(-1).tolist(),
        },
        'calibration_rms_px': 0.3,
        'valid_image_count': 12,
        'quality_label': 'GOOD',
    }


def test_stereo_tool_binds_accepted_intrinsic_and_root_output(tmp_path):
    """Accepted latest pointer identity flows into the stereo input selection."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic_data('left_camera'),
        status='accepted',
        run_id='accepted-left',
    )
    selection = _accepted_intrinsic(tmp_path, 'left')
    assert selection.path == run.directory / 'intrinsic.yaml'
    assert selection.provenance['run_id'] == 'accepted-left'
    assert selection.provenance['sha256'] == run.manifest['intrinsic_sha256']
    output = _default_output({'storage': {'root_dir': str(tmp_path)}})
    assert output.parent == tmp_path
    assert output.name.startswith('stereo_extrinsic_')
    assert output.suffix == '.yaml'
