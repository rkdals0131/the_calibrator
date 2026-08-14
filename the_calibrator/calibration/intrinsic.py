"""Planar-target intrinsic calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from the_calibrator.calibration.distortion_diagnostics import (
    analyze_full_frame_distortion,
    boundary_normalized_points,
    directional_corner_coverage,
    distort_normalized,
    DistortionPhysicalAnalysis,
    normalized_to_pixels,
    SectorCoverage,
)
from the_calibrator.calibration.projection import CameraModel
from the_calibrator.charuco.board import board_corners
from the_calibrator.charuco.quality import CharucoPose


@dataclass(frozen=True)
class IntrinsicResult:
    """Primary pinhole/plumb-bob intrinsic calibration result."""

    camera: CameraModel
    rms_px: float
    valid_image_count: int
    image_size: tuple[int, int]
    quality_label: str = 'UNCLASSIFIED'
    per_view_errors_px: tuple[float, ...] = ()
    std_deviations_intrinsics: tuple[float, ...] = ()
    removed_capture_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class HeldOutMetrics:
    """View-wise held-out error and fold-to-fold mapping stability."""

    mean_px: float
    median_px: float
    p95_px: float
    max_px: float
    outer_p95_px: float
    standard_error_px: float
    mapping_spread_p95_px: float
    fold_mean_errors_px: tuple[float, ...]
    corner_count: int
    outer_corner_count: int

    def as_yaml(self) -> dict[str, object]:
        """Return a YAML-safe held-out report."""
        return {
            'mean_px': self.mean_px,
            'median_px': self.median_px,
            'p95_px': self.p95_px,
            'max_px': self.max_px,
            'outer_p95_px': self.outer_p95_px,
            'standard_error_px': self.standard_error_px,
            'mapping_spread_p95_px': self.mapping_spread_p95_px,
            'fold_mean_errors_px': list(self.fold_mean_errors_px),
            'corner_count': self.corner_count,
            'outer_corner_count': self.outer_corner_count,
        }


@dataclass(frozen=True)
class IntrinsicCandidate:
    """One calibrated coefficient set with generalization and physical gates."""

    name: str
    result: IntrinsicResult
    physical: DistortionPhysicalAnalysis
    held_out: HeldOutMetrics | None
    eligible: bool
    rejection_reasons: tuple[str, ...]

    def as_yaml(self) -> dict[str, object]:
        """Return the candidate comparison fields stored with one run."""
        return {
            'name': self.name,
            'training_rms_px': self.result.rms_px,
            'camera_matrix': self.result.camera.camera_matrix.tolist(),
            'distortion_coefficients': (
                self.result.camera.distortion.reshape(-1).tolist()
            ),
            'physical_validity': self.physical.as_yaml(),
            'held_out': (
                self.held_out.as_yaml() if self.held_out is not None else None
            ),
            'eligible': self.eligible,
            'rejection_reasons': list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class IntrinsicModelSelection:
    """Selected provisional/final model and both evaluated candidates."""

    selected: IntrinsicCandidate
    candidates: tuple[IntrinsicCandidate, ...]
    accepted: bool
    reason: str

    def as_yaml(self) -> dict[str, object]:
        """Return a YAML-safe model-selection report."""
        return {
            'selected_model': self.selected.name,
            'accepted': self.accepted,
            'reason': self.reason,
            'candidates': {
                candidate.name: candidate.as_yaml()
                for candidate in self.candidates
            },
        }


@dataclass(frozen=True)
class CoverageStatus:
    """Live capture diversity status shown in the intrinsic HUD."""

    filled_ratio: float
    tilt_span_deg: float
    distance_span_m: float
    capture_count: int
    ready: bool
    sector_coverage: SectorCoverage | None = None
    required_tilt_span_deg: float = 0.0


@dataclass(frozen=True)
class _CalibrationPass:
    """Raw outputs from one OpenCV calibration call."""

    rms_px: float
    matrix: np.ndarray
    distortion: np.ndarray
    std_intrinsics: tuple[float, ...]
    per_view_errors: tuple[float, ...]
    input_indices: tuple[int, ...]


def camera_info_yaml(result: IntrinsicResult, camera_name: str) -> dict[str, object]:
    """Return a camera_info-compatible YAML mapping."""
    camera = result.camera
    return {
        'image_width': int(camera.width),
        'image_height': int(camera.height),
        'camera_name': camera_name,
        'camera_matrix': {
            'rows': 3,
            'cols': 3,
            'data': camera.camera_matrix.reshape(-1).astype(float).tolist(),
        },
        'distortion_model': camera.distortion_model,
        'distortion_coefficients': {
            'rows': 1,
            'cols': int(camera.distortion.size),
            'data': camera.distortion.reshape(-1).astype(float).tolist(),
        },
        'rectification_matrix': {
            'rows': 3,
            'cols': 3,
            'data': np.eye(3).reshape(-1).astype(float).tolist(),
        },
        'projection_matrix': {
            'rows': 3,
            'cols': 4,
            'data': np.column_stack((camera.camera_matrix, [0.0, 0.0, 0.0]))
            .reshape(-1)
            .astype(float)
            .tolist(),
        },
        'calibration_rms_px': float(result.rms_px),
        'valid_image_count': int(result.valid_image_count),
        'quality_label': result.quality_label,
        'per_view_errors_px': [
            float(value) for value in result.per_view_errors_px
        ],
        'std_deviations_intrinsics': [
            float(value) for value in result.std_deviations_intrinsics
        ],
        'outlier_removed_capture_indices': [
            int(value) + 1 for value in result.removed_capture_indices
        ],
        'capture_index_base': 1,
    }


def quality_label_for_rms(
    rms_px: float,
    quality_labels: dict[str, Any],
) -> str:
    """Classify RMS using the configured thresholds."""
    good = float(quality_labels['good_rms_px'])
    usable = float(quality_labels['usable_rms_px'])
    if good < 0.0 or usable <= good:
        raise ValueError(
            'intrinsic quality labels require 0 <= good_rms_px < '
            'usable_rms_px'
        )
    if rms_px < good:
        return 'GOOD'
    if rms_px < usable:
        return 'USABLE'
    return 'CHECK_AGAIN'


def corner_coverage_heatmap(
    all_charuco_corners: list[np.ndarray],
    image_size: tuple[int, int],
    grid_size: tuple[int, int] = (8, 6),
) -> dict[str, object]:
    """Count observed ChArUco corners in an image-space grid."""
    width, height = image_size
    cols, rows = grid_size
    heatmap = np.zeros((rows, cols), dtype=int)
    for corners in all_charuco_corners:
        points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        for u_pos, v_pos in points:
            col = int(np.clip(u_pos / max(width, 1) * cols, 0, cols - 1))
            row = int(np.clip(v_pos / max(height, 1) * rows, 0, rows - 1))
            heatmap[row, col] += 1
    return {
        'grid_cols': cols,
        'grid_rows': rows,
        'image_width': width,
        'image_height': height,
        'counts': heatmap.tolist(),
    }


def coverage_status(
    all_charuco_corners: list[np.ndarray],
    poses: list[CharucoPose],
    image_size: tuple[int, int],
    min_captures: int,
    target_filled_ratio: float,
    min_tilt_span_deg: float,
    grid_size: tuple[int, int] = (8, 6),
    required_radius_ratio: float | None = None,
    min_distinct_views_per_sector: int = 1,
) -> CoverageStatus:
    """Summarize whether captured observations meet live diversity goals."""
    heatmap = corner_coverage_heatmap(
        all_charuco_corners, image_size, grid_size
    )
    counts = np.asarray(heatmap['counts'], dtype=np.int32)
    filled_ratio = float(np.count_nonzero(counts) / max(counts.size, 1))
    tilts = [pose.tilt_deg for pose in poses]
    distances = [pose.distance_m for pose in poses]
    tilt_span = float(max(tilts) - min(tilts)) if len(tilts) > 1 else 0.0
    distance_span = (
        float(max(distances) - min(distances))
        if len(distances) > 1
        else 0.0
    )
    sector_coverage = None
    if required_radius_ratio is not None:
        sector_coverage = directional_corner_coverage(
            all_charuco_corners,
            image_size,
            required_radius_ratio=required_radius_ratio,
            min_distinct_views=min_distinct_views_per_sector,
        )
    ready = (
        len(all_charuco_corners) >= min_captures
        and filled_ratio >= target_filled_ratio
        and tilt_span >= min_tilt_span_deg
        and (sector_coverage is None or sector_coverage.ready)
    )
    return CoverageStatus(
        filled_ratio=filled_ratio,
        tilt_span_deg=tilt_span,
        distance_span_m=distance_span,
        capture_count=len(all_charuco_corners),
        ready=ready,
        sector_coverage=sector_coverage,
        required_tilt_span_deg=float(min_tilt_span_deg),
    )


def calibrate_charuco_pinhole(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    quality_labels: dict[str, Any],
    outlier_rejection: dict[str, Any] | None = None,
    *,
    calibration_flags: int = 0,
) -> IntrinsicResult:
    """Run ChArUco calibration with the richest available OpenCV API."""
    return calibrate_pinhole(
        all_charuco_corners,
        all_charuco_ids,
        board,
        image_size,
        quality_labels,
        outlier_rejection,
        prefer_charuco_api=True,
        calibration_flags=calibration_flags,
    )


def calibrate_pinhole(
    all_corners: list[np.ndarray],
    all_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    quality_labels: dict[str, Any],
    outlier_rejection: dict[str, Any] | None = None,
    *,
    prefer_charuco_api: bool = False,
    calibration_flags: int = 0,
) -> IntrinsicResult:
    """Calibrate a planar target and iteratively remove clear view outliers."""
    if not all_corners:
        raise ValueError('No calibration-target observations captured')
    first = _calibrate_once(
        all_corners,
        all_ids,
        board,
        image_size,
        prefer_charuco_api=prefer_charuco_api,
        calibration_flags=calibration_flags,
    )
    final = first
    removed = []
    removed_errors: dict[int, float] = {}
    settings = outlier_rejection or {}
    minimum = int(settings.get('min_remaining_views', 6))
    while settings.get('enabled', True) and final.per_view_errors:
        removable = _outlier_input_index(final, settings)
        if removable is None or len(final.input_indices) - 1 < minimum:
            break
        removed_errors[removable] = dict(zip(
            final.input_indices, final.per_view_errors
        ))[removable]
        removed.append(removable)
        kept = [
            index for index in range(len(all_corners))
            if index not in removed
        ]
        final = _calibrate_once(
            [all_corners[index] for index in kept],
            [all_ids[index] for index in kept],
            board,
            image_size,
            input_indices=kept,
            prefer_charuco_api=prefer_charuco_api,
            calibration_flags=calibration_flags,
        )

    aligned_errors = []
    if final.per_view_errors:
        aligned_errors = [float('nan')] * len(all_corners)
        for index, error in zip(final.input_indices, final.per_view_errors):
            aligned_errors[index] = error
        for index, error in removed_errors.items():
            aligned_errors[index] = error

    camera = CameraModel(
        width=image_size[0],
        height=image_size[1],
        camera_matrix=final.matrix,
        distortion=final.distortion,
    )
    return IntrinsicResult(
        camera=camera,
        rms_px=final.rms_px,
        valid_image_count=len(final.input_indices),
        image_size=image_size,
        quality_label=quality_label_for_rms(final.rms_px, quality_labels),
        per_view_errors_px=tuple(aligned_errors),
        std_deviations_intrinsics=final.std_intrinsics,
        removed_capture_indices=tuple(removed),
    )


def calibrate_intrinsic_candidates(
    all_corners: list[np.ndarray],
    all_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    intrinsic_config: dict[str, Any],
    *,
    prefer_charuco_api: bool = False,
) -> IntrinsicModelSelection:
    """Compare k3-fixed/free models using physical and held-out evidence."""
    if len(all_corners) < 4:
        raise ValueError('Need at least 4 views to compare intrinsic models')
    quality_labels = intrinsic_config['quality_labels']
    model_config = intrinsic_config.get('model_selection', {})
    physical_config = intrinsic_config.get('physical_validity', {})
    minimum_det = float(
        physical_config.get('min_jacobian_determinant', 1.0e-6)
    )
    outlier_config = intrinsic_config.get('outlier_rejection', {})
    baseline = calibrate_pinhole(
        all_corners,
        all_ids,
        board,
        image_size,
        quality_labels,
        outlier_config,
        prefer_charuco_api=prefer_charuco_api,
        calibration_flags=int(cv2.CALIB_FIX_K3),
    )
    removed = baseline.removed_capture_indices
    kept_indices = [
        index for index in range(len(all_corners)) if index not in removed
    ]
    kept_corners = [all_corners[index] for index in kept_indices]
    kept_ids = [all_ids[index] for index in kept_indices]
    candidates = []
    for name, flags in (
        ('k3_fixed', int(cv2.CALIB_FIX_K3)),
        ('k3_free', 0),
    ):
        filtered_result = calibrate_pinhole(
            kept_corners,
            kept_ids,
            board,
            image_size,
            quality_labels,
            {'enabled': False},
            prefer_charuco_api=prefer_charuco_api,
            calibration_flags=flags,
        )
        result = _restore_source_view_indices(
            filtered_result,
            kept_indices,
            len(all_corners),
            removed,
            baseline.per_view_errors_px,
        )
        physical = analyze_full_frame_distortion(
            result.camera,
            min_det_j=minimum_det,
        )
        held_out = _view_wise_held_out_metrics(
            kept_corners,
            kept_ids,
            board,
            image_size,
            result.camera,
            flags,
            prefer_charuco_api=prefer_charuco_api,
            fold_count=int(model_config.get('held_out_folds', 5)),
            outer_radius_ratio=float(
                model_config.get('outer_radius_ratio', 0.75)
            ),
        )
        reasons = _candidate_rejection_reasons(
            result, physical, held_out, model_config
        )
        candidates.append(IntrinsicCandidate(
            name=name,
            result=result,
            physical=physical,
            held_out=held_out,
            eligible=not reasons,
            rejection_reasons=tuple(reasons),
        ))
    fixed, free = candidates
    selected, reason = _select_candidate(fixed, free, model_config)
    return IntrinsicModelSelection(
        selected=selected,
        candidates=tuple(candidates),
        accepted=selected.eligible,
        reason=reason,
    )


def _restore_source_view_indices(
    result: IntrinsicResult,
    kept_indices: list[int],
    source_count: int,
    removed_indices: tuple[int, ...],
    baseline_errors: tuple[float, ...],
) -> IntrinsicResult:
    """Map filtered solve errors and removal IDs back to captured view indices."""
    aligned_errors = [float('nan')] * source_count
    for source_index, error in zip(kept_indices, result.per_view_errors_px):
        aligned_errors[source_index] = float(error)
    for source_index in removed_indices:
        aligned_errors[source_index] = float(baseline_errors[source_index])
    return IntrinsicResult(
        camera=result.camera,
        rms_px=result.rms_px,
        valid_image_count=result.valid_image_count,
        image_size=result.image_size,
        quality_label=result.quality_label,
        per_view_errors_px=tuple(aligned_errors),
        std_deviations_intrinsics=result.std_deviations_intrinsics,
        removed_capture_indices=removed_indices,
    )


def _candidate_rejection_reasons(
    result: IntrinsicResult,
    physical: DistortionPhysicalAnalysis,
    held_out: HeldOutMetrics | None,
    settings: dict[str, Any],
) -> list[str]:
    """Return only the actual model-quality gates this candidate fails."""
    reasons = []
    if not physical.valid:
        reasons.append(physical.reason)
    if result.quality_label == 'CHECK_AGAIN':
        reasons.append('training RMS exceeds the usable threshold')
    if held_out is None:
        reasons.append('view-wise held-out evaluation is unavailable')
        return reasons
    if held_out.p95_px > float(
        settings.get('max_held_out_p95_px', 2.0)
    ):
        reasons.append('held-out p95 exceeds the configured threshold')
    if held_out.outer_p95_px > float(
        settings.get('max_outer_p95_px', 2.5)
    ):
        reasons.append('held-out outer-band p95 exceeds the threshold')
    if held_out.mapping_spread_p95_px > float(
        settings.get('max_mapping_spread_p95_px', 5.0)
    ):
        reasons.append('CV camera mapping is unstable')
    return reasons


def _select_candidate(
    fixed: IntrinsicCandidate,
    free: IntrinsicCandidate,
    settings: dict[str, Any],
) -> tuple[IntrinsicCandidate, str]:
    """Select the simpler model unless free k3 has meaningful evidence."""
    if fixed.eligible and not free.eligible:
        return fixed, 'k3-free failed one or more model gates'
    if free.eligible and not fixed.eligible:
        return free, 'k3-fixed failed one or more model gates'
    if fixed.eligible and free.eligible:
        fixed_metrics = fixed.held_out
        free_metrics = free.held_out
        assert fixed_metrics is not None and free_metrics is not None
        prefer_simpler = bool(
            settings.get('prefer_simpler_within_one_standard_error', True)
        )
        margin = free_metrics.standard_error_px if prefer_simpler else 0.0
        free_is_better = (
            fixed_metrics.mean_px > free_metrics.mean_px + margin
            and free_metrics.outer_p95_px <= fixed_metrics.outer_p95_px
        )
        if free_is_better:
            return free, 'k3-free improves held-out error beyond uncertainty'
        return fixed, 'k3-fixed is within one standard error of the best model'
    selected = min((fixed, free), key=lambda item: item.result.rms_px)
    return selected, 'no candidate passes all model gates'


def _view_wise_held_out_metrics(
    all_corners: list[np.ndarray],
    all_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    final_camera: CameraModel,
    calibration_flags: int,
    *,
    prefer_charuco_api: bool,
    fold_count: int,
    outer_radius_ratio: float,
) -> HeldOutMetrics | None:
    """Calibrate on views and estimate only board pose for held-out views."""
    view_count = len(all_corners)
    folds = min(max(2, int(fold_count)), view_count)
    if view_count - math.ceil(view_count / folds) < 3:
        return None
    all_errors = []
    outer_errors = []
    fold_means = []
    fold_cameras = []
    for fold in range(folds):
        held_indices = [
            index for index in range(view_count) if index % folds == fold
        ]
        train_indices = [
            index for index in range(view_count) if index % folds != fold
        ]
        if not held_indices or len(train_indices) < 3:
            continue
        try:
            trained = _calibrate_once(
                [all_corners[index] for index in train_indices],
                [all_ids[index] for index in train_indices],
                board,
                image_size,
                input_indices=train_indices,
                prefer_charuco_api=prefer_charuco_api,
                calibration_flags=calibration_flags,
            )
        except cv2.error:
            return None
        fold_camera = CameraModel(
            width=image_size[0],
            height=image_size[1],
            camera_matrix=trained.matrix,
            distortion=trained.distortion,
        )
        fold_cameras.append(fold_camera)
        current_fold_errors = []
        for index in held_indices:
            view = _view_points(
                all_corners[index], all_ids[index], board
            )
            if view is None:
                continue
            object_points, image_points = view
            success, rotation, translation = cv2.solvePnP(
                object_points,
                image_points,
                fold_camera.camera_matrix,
                fold_camera.distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                continue
            projected, _jacobian = cv2.projectPoints(
                object_points,
                rotation,
                translation,
                fold_camera.camera_matrix,
                fold_camera.distortion,
            )
            residuals = np.linalg.norm(
                image_points.reshape(-1, 2) - projected.reshape(-1, 2),
                axis=1,
            )
            ratios, _sectors = boundary_normalized_points(
                image_points, image_size
            )
            all_errors.extend(float(value) for value in residuals)
            current_fold_errors.extend(float(value) for value in residuals)
            outer_errors.extend(
                float(value)
                for value in residuals[ratios >= outer_radius_ratio]
            )
        if current_fold_errors:
            fold_means.append(float(np.mean(current_fold_errors)))
    if not all_errors or len(fold_means) < 2:
        return None
    errors = np.asarray(all_errors, dtype=np.float64)
    outer = np.asarray(outer_errors, dtype=np.float64)
    means = np.asarray(fold_means, dtype=np.float64)
    standard_error = float(np.std(means, ddof=1) / math.sqrt(len(means)))
    mapping_spread = _mapping_spread_p95(final_camera, fold_cameras)
    return HeldOutMetrics(
        mean_px=float(np.mean(errors)),
        median_px=float(np.median(errors)),
        p95_px=float(np.percentile(errors, 95)),
        max_px=float(np.max(errors)),
        outer_p95_px=(
            float(np.percentile(outer, 95)) if len(outer) else float('inf')
        ),
        standard_error_px=standard_error,
        mapping_spread_p95_px=mapping_spread,
        fold_mean_errors_px=tuple(float(value) for value in means),
        corner_count=int(len(errors)),
        outer_corner_count=int(len(outer)),
    )


def _view_points(
    corners: np.ndarray,
    ids: np.ndarray,
    board: object,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return valid object/image points for one captured board view."""
    board_points = np.asarray(board_corners(board), dtype=np.float32)
    flat_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
    image = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    valid = (flat_ids >= 0) & (flat_ids < len(board_points))
    if int(valid.sum()) < 4:
        return None
    valid_ids = flat_ids[valid]
    if _charuco_ids_collinear(board, valid_ids):
        return None
    return (
        board_points[valid_ids].reshape(-1, 1, 3),
        image[valid].reshape(-1, 1, 2),
    )


def _mapping_spread_p95(
    reference: CameraModel,
    fold_cameras: list[CameraModel],
) -> float:
    """Measure CV instability in the actual pixel mapping, not coefficients."""
    if len(fold_cameras) < 2:
        return float('inf')
    matrix = np.asarray(reference.camera_matrix, dtype=np.float64)
    x_pixels = np.linspace(0.0, reference.width - 1.0, 16)
    y_pixels = np.linspace(0.0, reference.height - 1.0, 12)
    u_grid, v_grid = np.meshgrid(x_pixels, y_pixels)
    normalized = np.column_stack((
        (u_grid.reshape(-1) - matrix[0, 2]) / matrix[0, 0],
        (v_grid.reshape(-1) - matrix[1, 2]) / matrix[1, 1],
    ))
    mappings = []
    for camera in fold_cameras:
        distorted = distort_normalized(normalized, camera.distortion)
        mappings.append(normalized_to_pixels(distorted, camera))
    stack = np.stack(mappings, axis=0)
    deviations = np.linalg.norm(
        stack - np.mean(stack, axis=0, keepdims=True), axis=2
    )
    return float(np.percentile(deviations, 95))


def _outlier_input_index(
    result: _CalibrationPass,
    settings: dict[str, Any],
) -> int | None:
    """Return the original index of one clear high-error view."""
    errors = np.asarray(result.per_view_errors, dtype=np.float64)
    if not len(errors) or not np.all(np.isfinite(errors)):
        return None
    median = float(np.median(errors))
    mad = float(np.median(np.abs(errors - median)))
    robust_sigma = 1.4826 * mad
    sigma_threshold = float(settings.get('sigma_threshold', 2.5))
    absolute_threshold = float(settings.get('max_view_error_px', 1.5))
    threshold = max(absolute_threshold, median + sigma_threshold * robust_sigma)
    worst_position = int(np.argmax(errors))
    if float(errors[worst_position]) <= threshold:
        return None
    return result.input_indices[worst_position]


def _calibrate_once(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    input_indices: list[int] | None = None,
    *,
    prefer_charuco_api: bool = False,
    calibration_flags: int = 0,
) -> _CalibrationPass:
    """Run the richest calibration API supported by the installed OpenCV."""
    source_indices = list(range(len(all_charuco_corners)))
    if input_indices is not None:
        source_indices = list(input_indices)
    extended = (
        getattr(cv2.aruco, 'calibrateCameraCharucoExtended', None)
        if prefer_charuco_api
        else None
    )
    if extended is not None:
        outputs = extended(
            charucoCorners=all_charuco_corners,
            charucoIds=all_charuco_ids,
            board=board,
            imageSize=image_size,
            cameraMatrix=None,
            distCoeffs=None,
            flags=int(calibration_flags),
        )
        return _extended_pass(outputs, source_indices)

    object_points, image_points, valid_positions = _charuco_views(
        all_charuco_corners, all_charuco_ids, board
    )
    valid_indices = [source_indices[position] for position in valid_positions]
    if hasattr(cv2, 'calibrateCameraExtended'):
        outputs = cv2.calibrateCameraExtended(
            object_points,
            image_points,
            image_size,
            None,
            None,
            flags=int(calibration_flags),
        )
        return _extended_pass(outputs, valid_indices)

    aruco_calibrate = (
        getattr(cv2.aruco, 'calibrateCameraCharuco', None)
        if prefer_charuco_api
        else None
    )
    if aruco_calibrate is not None and len(valid_positions) == len(source_indices):
        rms, matrix, distortion, _rvecs, _tvecs = aruco_calibrate(
            charucoCorners=all_charuco_corners,
            charucoIds=all_charuco_ids,
            board=board,
            imageSize=image_size,
            cameraMatrix=None,
            distCoeffs=None,
            flags=int(calibration_flags),
        )
    else:
        rms, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
            flags=int(calibration_flags),
        )
    return _CalibrationPass(
        rms_px=float(rms),
        matrix=matrix,
        distortion=distortion,
        std_intrinsics=(),
        per_view_errors=(),
        input_indices=tuple(valid_indices),
    )


def _extended_pass(outputs: tuple, input_indices: list[int]) -> _CalibrationPass:
    """Convert OpenCV extended calibration outputs to the local contract."""
    rms, matrix, distortion = outputs[:3]
    std_intrinsics = np.asarray(outputs[5], dtype=np.float64).reshape(-1)
    per_view_errors = np.asarray(outputs[7], dtype=np.float64).reshape(-1)
    return _CalibrationPass(
        rms_px=float(rms),
        matrix=matrix,
        distortion=distortion,
        std_intrinsics=tuple(float(value) for value in std_intrinsics),
        per_view_errors=tuple(float(value) for value in per_view_errors),
        input_indices=tuple(input_indices),
    )


def _charuco_views(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Map valid ChArUco views and preserve their original positions."""
    board_points = np.asarray(board_corners(board), dtype=np.float32)
    object_points = []
    image_points = []
    valid_positions = []
    for position, (corners, ids) in enumerate(zip(
        all_charuco_corners, all_charuco_ids
    )):
        if ids is None or corners is None:
            continue
        flat_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        image = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        valid = (flat_ids >= 0) & (flat_ids < len(board_points))
        if int(valid.sum()) < 4:
            continue
        valid_ids = flat_ids[valid]
        if _charuco_ids_collinear(board, valid_ids):
            continue
        object_points.append(board_points[valid_ids].reshape(-1, 1, 3))
        image_points.append(image[valid].reshape(-1, 1, 2))
        valid_positions.append(position)
    if not object_points:
        raise ValueError('No valid calibration-target corner ids captured')
    return object_points, image_points, valid_positions


def _charuco_ids_collinear(board: object, ids: np.ndarray) -> bool:
    """Return true for observations that cannot constrain calibration."""
    if hasattr(board, 'checkCharucoCornersCollinear'):
        return bool(board.checkCharucoCornersCollinear(
            np.asarray(ids, dtype=np.int32).reshape(-1, 1)
        ))
    board_points = np.asarray(board_corners(board), dtype=np.float64)
    points = board_points[np.asarray(ids).reshape(-1), :2]
    return np.linalg.matrix_rank(points - points.mean(axis=0)) < 2
