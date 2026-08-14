"""Tests for Kalibr-style diagnostics statistics and debug images."""

import cv2
import numpy as np

from the_calibrator.calibration.diagnostics import (
    correspondence_residual_heatmap,
    extrinsic_debug_artifacts,
    intrinsic_debug_artifacts,
    intrinsic_std_summary,
    per_view_residuals,
    render_coverage_heatmap_image,
    render_error_chart,
    render_residual_scatter,
    render_undistort_preview,
    reprojection_stats,
)
from the_calibrator.calibration.extrinsic import Correspondence
from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    corner_coverage_heatmap,
)
from the_calibrator.calibration.projection import CameraModel
from the_calibrator.charuco.board import (
    board_corners,
    CharucoBoardConfig,
    create_board,
)
from the_calibrator.storage.artifacts import (
    bound_artifact,
    publish_extrinsic_run,
    publish_intrinsic_run,
)


def _board():
    """Create the small synthetic ChArUco board used across these tests."""
    return create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))


def _synthetic_views(board, pose_count=5):
    """Project the full board through a known pinhole camera per pose."""
    object_points = np.asarray(board_corners(board), dtype=np.float32)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    camera = CameraModel.from_values(800, 600, 700.0, 700.0, 400.0, 300.0)
    poses = [
        ([0.05, 0.02, 0.00], [-0.12, -0.09, 1.0]),
        ([0.02, -0.06, 0.08], [-0.05, -0.07, 1.1]),
        ([-0.04, 0.05, -0.08], [-0.10, -0.03, 0.95]),
        ([0.07, -0.02, 0.04], [-0.02, -0.10, 1.05]),
        ([-0.03, -0.04, 0.06], [-0.15, -0.05, 1.15]),
    ][:pose_count]
    all_corners = []
    all_ids = []
    for rvec, tvec in poses:
        projected, _jacobian = cv2.projectPoints(
            object_points,
            np.asarray(rvec, dtype=np.float64),
            np.asarray(tvec, dtype=np.float64),
            camera.camera_matrix,
            camera.distortion,
        )
        all_corners.append(projected.astype(np.float32))
        all_ids.append(ids.copy())
    return all_corners, all_ids, camera


def test_reprojection_stats_ignores_non_finite_slots():
    """Removed-outlier NaN slots do not poison the aggregate statistics."""
    stats = reprojection_stats([0.2, float('nan'), 0.4, 0.6])
    assert stats is not None
    assert stats.view_count == 3
    assert abs(stats.mean_px - 0.4) < 1e-12
    assert abs(stats.median_px - 0.4) < 1e-12
    assert abs(stats.max_px - 0.6) < 1e-12
    assert stats.median_px <= stats.p95_px <= stats.max_px
    serialized = stats.as_yaml()
    assert serialized['view_count'] == 3
    assert isinstance(serialized['mean_px'], float)


def test_reprojection_stats_without_finite_errors_is_none():
    """Legacy non-extended calibrations produce no statistics block."""
    assert reprojection_stats([]) is None
    assert reprojection_stats([float('nan')]) is None


def test_intrinsic_std_summary_reports_relative_uncertainty():
    """The summary maps OpenCV std ordering onto fx/fy/cx/cy with percents."""
    matrix = np.array(
        [[700.0, 0.0, 400.0], [0.0, 650.0, 300.0], [0.0, 0.0, 1.0]]
    )
    summary = intrinsic_std_summary(matrix, [7.0, 6.5, 4.0, 3.0, 0.01])
    assert summary['fx']['value_px'] == 700.0
    assert summary['fx']['std_px'] == 7.0
    assert abs(summary['fx']['rel_pct'] - 1.0) < 1e-12
    assert abs(summary['fy']['rel_pct'] - 1.0) < 1e-12
    assert summary['cy']['std_px'] == 3.0
    assert intrinsic_std_summary(matrix, []) == {}


def test_per_view_residuals_near_zero_for_perfect_projections():
    """Noise-free synthetic views reproject with negligible residuals."""
    board = _board()
    all_corners, all_ids, camera = _synthetic_views(board)
    residuals, view_indices = per_view_residuals(
        all_corners, all_ids, board, camera
    )
    assert residuals.shape[1] == 2
    assert len(residuals) == len(view_indices)
    assert len(residuals) > 0
    assert float(np.abs(residuals).max()) < 1e-2
    assert set(np.unique(view_indices)) == set(range(len(all_corners)))


def test_render_functions_return_requested_bgr_sizes():
    """Each renderer returns a uint8 BGR canvas of the requested size."""
    scatter = render_residual_scatter(
        np.array([[0.1, -0.2], [0.0, 0.3]]),
        np.array([0, 1]),
        0.25,
        size=(320, 300),
    )
    assert scatter.shape == (300, 320, 3)
    assert scatter.dtype == np.uint8
    chart = render_error_chart(
        [0.2, float('nan'), 1.9],
        flagged_indices=(1,),
        threshold_px=1.5,
        size=(400, 200),
    )
    assert chart.shape == (200, 400, 3)
    heatmap = corner_coverage_heatmap(
        [np.array([[[10.0, 10.0]], [[790.0, 590.0]]])], (800, 600)
    )
    coverage = render_coverage_heatmap_image(heatmap, size=(320, 240))
    assert coverage.shape == (240, 320, 3)
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    camera = CameraModel.from_values(80, 60, 70.0, 70.0, 40.0, 30.0)
    preview = render_undistort_preview(frame, camera)
    assert preview.shape == (60, 160, 3)


def test_intrinsic_debug_artifacts_decode_as_png():
    """The intrinsic debug set is complete and PNG-decodable."""
    board = _board()
    all_corners, all_ids, _camera = _synthetic_views(board)
    result = calibrate_charuco_pinhole(
        all_corners,
        all_ids,
        board,
        (800, 600),
        {'good_rms_px': 0.5, 'usable_rms_px': 1.0},
    )
    heatmap = corner_coverage_heatmap(all_corners, (800, 600))
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    artifacts = intrinsic_debug_artifacts(
        all_corners, all_ids, board, result, heatmap, frame
    )
    assert set(artifacts) == {
        'debug/coverage_heatmap.png',
        'debug/per_view_errors.png',
        'debug/residual_scatter.png',
        'debug/undistort_preview.png',
    }
    for payload in artifacts.values():
        decoded = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert decoded is not None
        assert decoded.ndim == 3


def test_extrinsic_debug_artifacts_flags_ransac_outliers():
    """The extrinsic chart is emitted whenever residuals exist."""
    quality = {
        'residuals_px': [1.0, 2.0, 9.5, 1.4],
        'inlier_indices': [0, 1, 3],
        'p95_error_px': 8.0,
    }
    artifacts = extrinsic_debug_artifacts(quality)
    assert set(artifacts) == {'debug/residual_chart.png'}
    decoded = cv2.imdecode(
        np.frombuffer(
            artifacts['debug/residual_chart.png'], dtype=np.uint8
        ),
        cv2.IMREAD_COLOR,
    )
    assert decoded is not None
    assert extrinsic_debug_artifacts({'residuals_px': []}) == {}


def test_extrinsic_heatmap_marks_coverage_residuals_and_unverified_cells():
    """Image cells report direct correspondence support and residual summary."""
    correspondences = [
        Correspondence(1, (10.0, 10.0), (0.0, 0.0, 1.0)),
        Correspondence(2, (20.0, 20.0), (0.0, 0.0, 1.0)),
        Correspondence(3, (80.0, 80.0), (0.0, 0.0, 1.0)),
    ]
    heatmap = correspondence_residual_heatmap(
        correspondences, [1.0, 3.0, 8.0], (100, 100), (2, 2)
    )
    assert heatmap['counts'] == [[2, 0], [0, 1]]
    assert heatmap['mean_residual_px'] == [[2.0, None], [None, 8.0]]

    artifacts = extrinsic_debug_artifacts(
        {
            'residuals_px': [1.0, 3.0, 8.0],
            'inlier_indices': [0, 1],
            'p95_error_px': 8.0,
        },
        correspondences,
        (100, 100),
    )
    assert set(artifacts) == {
        'debug/residual_chart.png',
        'debug/correspondence_coverage_residual_heatmap.png',
    }
    for payload in artifacts.values():
        decoded = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert decoded is not None


def test_publish_intrinsic_run_writes_debug_images(tmp_path):
    """Debug artifacts land inside the immutable run with checksums."""
    board = _board()
    all_corners, all_ids, _camera = _synthetic_views(board)
    result = calibrate_charuco_pinhole(
        all_corners,
        all_ids,
        board,
        (800, 600),
        {'good_rms_px': 0.5, 'usable_rms_px': 1.0},
    )
    heatmap = corner_coverage_heatmap(all_corners, (800, 600))
    artifacts = intrinsic_debug_artifacts(
        all_corners, all_ids, board, result, heatmap
    )
    run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data={
            'image_width': 800,
            'image_height': 600,
            'calibration_rms_px': result.rms_px,
            'valid_image_count': result.valid_image_count,
            'quality_label': result.quality_label,
        },
        status='accepted',
        extra_artifacts=artifacts,
    )
    debug_dir = run.directory / 'debug'
    written = sorted(path.name for path in debug_dir.glob('*.png'))
    assert written == [
        'coverage_heatmap.png',
        'per_view_errors.png',
        'residual_scatter.png',
    ]
    for name in artifacts:
        assert name in run.manifest['capture_artifacts']


def test_publish_extrinsic_run_accepts_extra_artifacts(tmp_path):
    """The extrinsic publisher persists optional debug artifacts."""
    intrinsic_run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data={
            'image_width': 800,
            'image_height': 600,
            'calibration_rms_px': 0.3,
            'valid_image_count': 12,
            'quality_label': 'GOOD',
        },
        status='accepted',
    )
    intrinsic_path = bound_artifact(
        intrinsic_run, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    quality = {
        'residuals_px': [1.0, 2.0, 3.0],
        'inlier_indices': [0, 1, 2],
        'mean_error_px': 2.0,
        'p95_error_px': 3.0,
    }
    run = publish_extrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_path=intrinsic_path,
        correspondences_data={'points': [[0, 0, 1, 1, 1]]},
        extrinsic_data={
            'source_frame': 'os_lidar',
            'target_frame': 'left_cam_optical_frame',
            'image_size': [800, 600],
            'correspondence_count': 3,
            'quality': quality,
        },
        status='accepted',
        extra_artifacts=extrinsic_debug_artifacts(quality),
    )
    chart = run.directory / 'debug' / 'residual_chart.png'
    assert chart.is_file()
    assert 'debug/residual_chart.png' in run.manifest['debug_artifacts']
