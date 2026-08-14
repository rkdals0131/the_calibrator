"""Tests for intrinsic calibration output helpers."""

import cv2
import numpy as np

from the_calibrator.calibration.distortion_diagnostics import (
    analyze_full_frame_distortion,
    directional_corner_coverage,
)
from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    calibrate_intrinsic_candidates,
    calibrate_pinhole,
    camera_info_yaml,
    corner_coverage_heatmap,
    coverage_status,
    quality_label_for_rms,
)
from the_calibrator.calibration.intrinsic_preview import (
    IntrinsicPreviewAnalyzer,
    IntrinsicPreviewConfig,
)
from the_calibrator.calibration.projection import CameraModel
from the_calibrator.charuco.board import (
    board_corners,
    CharucoBoardConfig,
    config_from_mapping,
    create_board,
)
from the_calibrator.charuco.detector import CharucoDetection
from the_calibrator.charuco.quality import (
    CaptureGateConfig,
    evaluate_capture,
)
from the_calibrator.checkerboard.board import (
    CheckerboardConfig,
    config_from_mapping as checkerboard_config_from_mapping,
    create_board as create_checkerboard,
)
from the_calibrator.checkerboard.detector import CheckerboardDetector


def test_checkerboard_square_counts_map_to_metric_internal_corners():
    """A 9x10-square, 70 mm board means 8x9 metric internal corners."""
    config = checkerboard_config_from_mapping({
        'checkerboard': {
            'squares_x': 9,
            'squares_y': 10,
            'square_length_m': 0.07,
        },
    })
    board = create_checkerboard(config)
    corners = board_corners(board)
    assert config.pattern_size == (8, 9)
    assert corners.shape == (72, 3)
    np.testing.assert_allclose(corners.min(axis=0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(corners.max(axis=0), [0.49, 0.56, 0.0])


def test_checkerboard_detector_finds_all_internal_corners():
    """The configured detector recognizes a clean 9x10-square target."""
    config = CheckerboardConfig(9, 10, 0.07)
    detector = CheckerboardDetector(
        create_checkerboard(config), high_accuracy=False
    )
    square_px = 60
    border_px = square_px
    gray = np.full(
        (
            config.squares_y * square_px + 2 * border_px,
            config.squares_x * square_px + 2 * border_px,
        ),
        255,
        dtype=np.uint8,
    )
    for row in range(config.squares_y):
        for col in range(config.squares_x):
            if (row + col) % 2 == 0:
                x0 = border_px + col * square_px
                y0 = border_px + row * square_px
                gray[y0:y0 + square_px, x0:x0 + square_px] = 0
    detection = detector.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    assert detection.visible
    assert detection.charuco_corners.shape == (72, 1, 2)
    assert detection.charuco_ids.tolist() == [
        [index] for index in range(72)
    ]
    gate = evaluate_capture(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        detection,
        detector.board,
        CaptureGateConfig(
            min_corners=8,
            blur_laplacian_min=1.0,
            corner_patch_radius_px=8,
            min_center_shift_ratio=0.05,
            min_scale_change_ratio=0.08,
            min_tilt_change_deg=5.0,
        ),
        [],
        None,
    )
    assert gate.accepted
    assert gate.pose is not None


def test_intrinsic_preview_detects_on_sequence_bound_overlay():
    """Preview maps lightweight corners without changing the source frame."""
    config = CheckerboardConfig(9, 10, 0.07)
    detector = CheckerboardDetector(
        create_checkerboard(config), high_accuracy=False
    )
    square_px = 60
    border_px = square_px
    gray = np.full(
        (
            config.squares_y * square_px + 2 * border_px,
            config.squares_x * square_px + 2 * border_px,
        ),
        255,
        dtype=np.uint8,
    )
    for row in range(config.squares_y):
        for col in range(config.squares_x):
            if (row + col) % 2 == 0:
                x0 = border_px + col * square_px
                y0 = border_px + row * square_px
                gray[y0:y0 + square_px, x0:x0 + square_px] = 0
    source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    source_before = source.copy()
    analyzer = IntrinsicPreviewAnalyzer(
        detector,
        IntrinsicPreviewConfig(scale=0.5),
    )

    result = analyzer.analyze(source, sequence=37)

    assert result.sequence == 37
    assert result.analysis_size == (source.shape[1] // 2, source.shape[0] // 2)
    assert result.visible
    assert result.corner_count == 72
    assert result.processing_ms > 0.0
    assert result.image.shape == source.shape
    assert result.source_image is source
    assert np.any(result.image != source)
    np.testing.assert_array_equal(source, source_before)


def test_plain_checkerboard_calibration_recovers_pinhole_model():
    """Plain checkerboard observations use the generic extended solver."""
    board = create_checkerboard(CheckerboardConfig(9, 10, 0.07))
    object_points = board_corners(board)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    camera_matrix = np.array(
        [[900.0, 0.0, 800.0], [0.0, 905.0, 600.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion = np.zeros((5, 1), dtype=np.float64)
    all_corners = []
    all_ids = []
    poses = [
        ([0.05, 0.02, 0.00], [-0.25, -0.25, 1.7]),
        ([0.02, -0.06, 0.08], [-0.15, -0.20, 1.9]),
        ([-0.04, 0.05, -0.08], [-0.30, -0.15, 1.6]),
        ([0.07, -0.02, 0.04], [-0.10, -0.30, 1.8]),
        ([-0.03, -0.04, 0.06], [-0.35, -0.10, 2.0]),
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

    result = calibrate_pinhole(
        all_corners,
        all_ids,
        board,
        (1600, 1200),
        {'good_rms_px': 0.5, 'usable_rms_px': 1.0},
    )

    assert result.valid_image_count == len(poses)
    assert result.rms_px < 1e-3
    np.testing.assert_allclose(
        result.camera.camera_matrix,
        camera_matrix,
        atol=0.1,
    )
    assert len(result.per_view_errors_px) == len(poses)
    assert len(result.std_deviations_intrinsics) > 0


def test_corner_coverage_heatmap_counts_grid_cells():
    """Coverage heatmap counts observed corners by image-space grid cell."""
    corners = [np.array([[[10.0, 10.0]], [[790.0, 590.0]], [[400.0, 300.0]]])]
    heatmap = corner_coverage_heatmap(corners, (800, 600), (4, 3))
    assert heatmap['counts'][0][0] == 1
    assert heatmap['counts'][2][3] == 1
    assert sum(sum(row) for row in heatmap['counts']) == 3


def test_full_frame_gate_reproduces_the_observed_left_corner_fold():
    """The accepted low-RMS left coefficients fail at the measured radius."""
    camera = CameraModel.from_values(
        800,
        600,
        714.784120666442,
        714.8888197156448,
        411.7848921429244,
        276.68170672600735,
        [
            -0.512951662227696,
            0.33220590251333976,
            0.0006926853993291166,
            -3.1419304099086345e-05,
            -0.1349273082374491,
        ],
    )

    analysis = analyze_full_frame_distortion(
        camera, angular_samples=360, radial_samples=2048
    )

    assert not analysis.valid
    assert np.isclose(analysis.first_radial_turn_radius, 1.069357, atol=1e-5)
    assert np.isclose(
        analysis.first_radial_turn_pixel_radius, 493.87, atol=0.1
    )


def test_physical_gate_rejects_radial_reentry_just_outside_the_frame():
    """A branch that turns outside an edge can still curl back into the image."""
    camera = CameraModel.from_values(
        800,
        600,
        716.7603885329596,
        716.876739282376,
        409.7178135317902,
        279.3280625549689,
        [
            -0.5034750046767196,
            0.28792470090068834,
            0.0007972047844036592,
            -0.00022320872783696132,
            -0.07980981707971127,
        ],
    )

    analysis = analyze_full_frame_distortion(camera)

    assert not analysis.valid
    assert analysis.first_radial_turn_radius is not None
    assert 'reverses' in analysis.reason


def test_directional_coverage_requires_repeated_outer_views():
    """Many corners in one shot cannot satisfy repeated sector support."""
    width, height = 800, 600
    center = np.array([(width - 1) * 0.5, (height - 1) * 0.5])
    observations = []
    for repeat in range(2):
        for index in range(8):
            angle = index * np.pi / 4.0
            direction = np.array([np.cos(angle), np.sin(angle)])
            limits = []
            for axis, maximum in ((0, width - 1), (1, height - 1)):
                if direction[axis] > 0:
                    limits.append(
                        (maximum - center[axis]) / direction[axis]
                    )
                elif direction[axis] < 0:
                    limits.append(-center[axis] / direction[axis])
            point = center + 0.92 * min(limits) * direction
            observations.append(point.reshape(1, 1, 2))
    coverage = directional_corner_coverage(
        observations,
        (width, height),
        required_radius_ratio=0.90,
        min_distinct_views=2,
    )
    assert coverage.ready
    assert coverage.distinct_views == (2,) * 8


def test_valid_free_k3_can_win_on_outer_field_accuracy():
    """A physical free-k3 model wins when held-out outer data supports it."""
    board = create_checkerboard(CheckerboardConfig(9, 10, 0.07))
    object_points = board_corners(board)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    matrix = np.array(
        [[715.0, 0.0, 400.0], [0.0, 715.0, 300.0], [0.0, 0.0, 1.0]]
    )
    distortion = np.array([-0.22, 0.07, 0.001, -0.001, 0.015])
    centers = (
        (400, 300), (160, 180), (640, 180), (160, 420),
        (640, 420), (400, 170), (400, 430), (160, 300),
        (640, 300), (300, 230), (500, 230), (300, 370),
        (500, 370), (400, 300), (400, 300), (400, 300),
    )
    all_corners = []
    all_ids = []
    board_center = np.array([
        object_points[:, 0].mean(), object_points[:, 1].mean(), 0.0
    ])
    for index, (u_center, v_center) in enumerate(centers):
        depth = 1.2 + 0.08 * (index % 3)
        translation = np.array([
            (u_center - 400.0) / 715.0 * depth - board_center[0],
            (v_center - 300.0) / 715.0 * depth - board_center[1],
            depth,
        ])
        rotation = np.array([
            0.05 * (index % 3 - 1),
            0.06 * ((index // 3) % 3 - 1),
            0.02 * (index - 7),
        ])
        projected, _jacobian = cv2.projectPoints(
            object_points, rotation, translation, matrix, distortion
        )
        all_corners.append(projected.astype(np.float32))
        all_ids.append(ids.copy())
    selection = calibrate_intrinsic_candidates(
        all_corners,
        all_ids,
        board,
        (800, 600),
        {
            'quality_labels': {
                'good_rms_px': 0.5,
                'usable_rms_px': 1.0,
            },
            'model_selection': {
                'held_out_folds': 4,
                'outer_radius_ratio': 0.75,
                'max_held_out_p95_px': 2.0,
                'max_outer_p95_px': 2.5,
                'max_mapping_spread_p95_px': 5.0,
                'prefer_simpler_within_one_standard_error': True,
            },
            'physical_validity': {
                'min_jacobian_determinant': 1.0e-6,
            },
        },
    )
    assert selection.accepted
    assert selection.selected.name == 'k3_free'
    assert all(candidate.physical.valid for candidate in selection.candidates)


def test_charuco_calibration_runs_with_installed_opencv_api():
    """Calibration works even without calibrateCameraCharuco."""
    board = create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))
    object_points = np.asarray(board_corners(board), dtype=np.float32)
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

    result = calibrate_charuco_pinhole(
        all_corners,
        all_ids,
        board,
        (800, 600),
        {'good_rms_px': 0.5, 'usable_rms_px': 1.0},
    )

    assert np.isfinite(result.rms_px)
    assert result.rms_px < 1e-3
    assert result.valid_image_count == len(poses)
    assert result.camera.camera_matrix.shape == (3, 3)
    assert len(result.per_view_errors_px) == len(poses)
    assert len(result.std_deviations_intrinsics) > 0
    data = camera_info_yaml(result, 'test_camera')
    assert data['per_view_errors_px'] == list(result.per_view_errors_px)
    assert data['std_deviations_intrinsics']


def test_board_mapping_requires_all_consumed_keys():
    """A partial board config fails instead of silently changing board identity."""
    incomplete = {
        'charuco': {
            'squares_x': 11,
            'squares_y': 7,
            'square_length_m': 0.06,
            'marker_length_m': 0.045,
        },
    }
    try:
        config_from_mapping(incomplete)
    except ValueError as exc:
        assert 'dictionary' in str(exc)
    else:
        raise AssertionError('partial ChArUco config was accepted')


def test_quality_label_uses_configured_thresholds():
    """RMS labels follow calibration config rather than module constants."""
    labels = {'good_rms_px': 0.2, 'usable_rms_px': 0.4}
    assert quality_label_for_rms(0.15, labels) == 'GOOD'
    assert quality_label_for_rms(0.30, labels) == 'USABLE'
    assert quality_label_for_rms(0.50, labels) == 'CHECK_AGAIN'


def test_capture_gate_rejects_duplicate_pose_and_resolution_change():
    """The shared capture gate enforces pose novelty and fixed resolution."""
    board = create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))
    object_points = np.asarray(board_corners(board), dtype=np.float32)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    camera_matrix = np.array(
        [[700.0, 0.0, 400.0], [0.0, 700.0, 300.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    corners, _jacobian = cv2.projectPoints(
        object_points,
        np.asarray([0.1, 0.05, 0.02]),
        np.asarray([-0.1, -0.08, 1.0]),
        camera_matrix,
        np.zeros((5, 1)),
    )
    detection = CharucoDetection([], None, corners.astype(np.float32), ids)
    image = np.random.default_rng(4).integers(
        0, 256, size=(600, 800, 3), dtype=np.uint8
    )
    gate_config = CaptureGateConfig(
        min_corners=8,
        blur_laplacian_min=1.0,
        corner_patch_radius_px=8,
        min_center_shift_ratio=0.05,
        min_scale_change_ratio=0.08,
        min_tilt_change_deg=5.0,
    )
    first = evaluate_capture(image, detection, board, gate_config, [], None)
    assert first.accepted
    duplicate = evaluate_capture(
        image, detection, board, gate_config, [first.pose], (800, 600)
    )
    assert not duplicate.accepted
    assert 'similar' in duplicate.reason
    resized = evaluate_capture(
        image[:500], detection, board, gate_config, [], (800, 600)
    )
    assert not resized.accepted
    assert 'resolution changed' in resized.reason


def test_coverage_status_requires_cells_tilt_and_capture_count():
    """Coverage CTA is ready only after every configured diversity goal."""
    from the_calibrator.charuco.quality import CharucoPose

    corners = [
        np.array([[[10.0, 10.0]], [[90.0, 10.0]]]),
        np.array([[[10.0, 90.0]], [[90.0, 90.0]]]),
    ]
    poses = [
        CharucoPose(0.2, 0.2, 0.1, 5.0, 1.0),
        CharucoPose(0.8, 0.8, 0.1, 30.0, 1.4),
    ]
    status = coverage_status(
        corners,
        poses,
        (100, 100),
        min_captures=2,
        target_filled_ratio=1.0,
        min_tilt_span_deg=20.0,
        grid_size=(2, 2),
    )
    assert status.ready
    assert status.filled_ratio == 1.0


def test_calibration_removes_one_high_error_view_and_resolves():
    """One obvious per-view residual outlier is excluded before final output."""
    board = create_board(CharucoBoardConfig(
        squares_x=6,
        squares_y=5,
        square_length_m=0.04,
        marker_length_m=0.03,
        dictionary='DICT_5X5_50',
    ))
    object_points = np.asarray(board_corners(board), dtype=np.float32)
    ids = np.arange(len(object_points), dtype=np.int32).reshape(-1, 1)
    matrix = np.array(
        [[700.0, 0.0, 400.0], [0.0, 700.0, 300.0], [0.0, 0.0, 1.0]]
    )
    corners = []
    all_ids = []
    rng = np.random.default_rng(3)
    for index in range(9):
        rvec = np.array([
            0.03 * (index % 3 - 1),
            0.04 * (index // 3 - 1),
            0.03 * (index - 4),
        ])
        tvec = np.array([
            -0.12 + 0.03 * (index % 3),
            -0.08 + 0.03 * (index // 3),
            0.9 + 0.05 * index,
        ])
        projected, _jacobian = cv2.projectPoints(
            object_points, rvec, tvec, matrix, np.zeros((5, 1))
        )
        if index == 8:
            projected += rng.normal(0.0, 8.0, projected.shape)
        corners.append(projected.astype(np.float32))
        all_ids.append(ids.copy())

    result = calibrate_charuco_pinhole(
        corners,
        all_ids,
        board,
        (800, 600),
        {'good_rms_px': 0.5, 'usable_rms_px': 1.0},
        {
            'enabled': True,
            'max_view_error_px': 1.5,
            'sigma_threshold': 2.5,
            'min_remaining_views': 8,
        },
    )

    assert result.removed_capture_indices == (8,)
    assert result.valid_image_count == 8
    assert result.rms_px < 1e-3
    assert result.per_view_errors_px[8] > 5.0

    selection = calibrate_intrinsic_candidates(
        corners,
        all_ids,
        board,
        (800, 600),
        {
            'quality_labels': {
                'good_rms_px': 0.5,
                'usable_rms_px': 1.0,
            },
            'outlier_rejection': {
                'enabled': True,
                'max_view_error_px': 1.5,
                'sigma_threshold': 2.5,
                'min_remaining_views': 8,
            },
            'model_selection': {
                'held_out_folds': 4,
                'max_held_out_p95_px': 2.0,
                'max_outer_p95_px': 2.5,
                'max_mapping_spread_p95_px': 20.0,
            },
            'physical_validity': {
                'min_jacobian_determinant': 1.0e-6,
            },
        },
    )
    assert all(
        candidate.result.removed_capture_indices == (8,)
        for candidate in selection.candidates
    )
