"""Planar-target intrinsic calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from the_calibrator.calibration.projection import CameraModel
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
class CoverageStatus:
    """Live capture diversity status shown in the intrinsic HUD."""

    filled_ratio: float
    tilt_span_deg: float
    distance_span_m: float
    capture_count: int
    ready: bool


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
    ready = (
        len(all_charuco_corners) >= min_captures
        and filled_ratio >= target_filled_ratio
        and tilt_span >= min_tilt_span_deg
    )
    return CoverageStatus(
        filled_ratio=filled_ratio,
        tilt_span_deg=tilt_span,
        distance_span_m=distance_span,
        capture_count=len(all_charuco_corners),
        ready=ready,
    )


def calibrate_charuco_pinhole(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
    quality_labels: dict[str, Any],
    outlier_rejection: dict[str, Any] | None = None,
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
) -> IntrinsicResult:
    """Calibrate a planar target and remove at most one supported outlier."""
    if not all_corners:
        raise ValueError('No calibration-target observations captured')
    first = _calibrate_once(
        all_corners,
        all_ids,
        board,
        image_size,
        prefer_charuco_api=prefer_charuco_api,
    )
    final = first
    removed: tuple[int, ...] = ()
    settings = outlier_rejection or {}
    if settings.get('enabled', True) and first.per_view_errors:
        removable = _outlier_input_index(first, settings)
        minimum = int(settings.get('min_remaining_views', 6))
        if removable is not None and len(first.input_indices) - 1 >= minimum:
            kept = [
                index for index in range(len(all_corners))
                if index != removable
            ]
            final = _calibrate_once(
                [all_corners[index] for index in kept],
                [all_ids[index] for index in kept],
                board,
                image_size,
                input_indices=kept,
                prefer_charuco_api=prefer_charuco_api,
            )
            removed = (removable,)

    aligned_errors = []
    if final.per_view_errors:
        aligned_errors = [float('nan')] * len(all_corners)
        for index, error in zip(final.input_indices, final.per_view_errors):
            aligned_errors[index] = error
        for index, error in zip(first.input_indices, first.per_view_errors):
            if index in removed:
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
        removed_capture_indices=removed,
    )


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
        )
    else:
        rms, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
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
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float32)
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
        valid = (flat_ids >= 0) & (flat_ids < len(board_corners))
        if int(valid.sum()) < 4:
            continue
        valid_ids = flat_ids[valid]
        if _charuco_ids_collinear(board, valid_ids):
            continue
        object_points.append(board_corners[valid_ids].reshape(-1, 1, 3))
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
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    points = board_corners[np.asarray(ids).reshape(-1), :2]
    return np.linalg.matrix_rank(points - points.mean(axis=0)) < 2
