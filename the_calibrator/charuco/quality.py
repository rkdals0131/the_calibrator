"""Quality metrics and the shared ChArUco capture-boundary gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from the_calibrator.charuco.detector import CharucoDetection
from the_calibrator.focus.metrics import laplacian_variance, to_gray


@dataclass(frozen=True)
class CaptureGateConfig:
    """Thresholds applied once when a live observation is captured."""

    min_corners: int
    blur_laplacian_min: float
    corner_patch_radius_px: int
    min_center_shift_ratio: float
    min_scale_change_ratio: float
    min_tilt_change_deg: float


@dataclass(frozen=True)
class CharucoPose:
    """Approximate pose features used for diversity guidance."""

    center_x_ratio: float
    center_y_ratio: float
    area_ratio: float
    tilt_deg: float
    distance_m: float


@dataclass(frozen=True)
class CaptureGateResult:
    """Decision and operator-facing evidence for one live observation."""

    accepted: bool
    reason: str
    corner_count: int = 0
    blur_laplacian: float = 0.0
    pose: CharucoPose | None = None


def capture_gate_config_from_mapping(
    config: dict[str, Any],
) -> CaptureGateConfig:
    """Read capture-gate thresholds from calibration config."""
    intrinsic = config.get('intrinsic', {})
    gate = intrinsic.get('capture_gate', {})
    novelty = gate.get('pose_novelty', {})
    return CaptureGateConfig(
        min_corners=int(gate.get('min_corners', 8)),
        blur_laplacian_min=float(gate.get('blur_laplacian_min', 40.0)),
        corner_patch_radius_px=int(gate.get('corner_patch_radius_px', 8)),
        min_center_shift_ratio=float(
            novelty.get('min_center_shift_ratio', 0.05)
        ),
        min_scale_change_ratio=float(
            novelty.get('min_scale_change_ratio', 0.08)
        ),
        min_tilt_change_deg=float(
            novelty.get('min_tilt_change_deg', 5.0)
        ),
    )


def evaluate_capture(
    image_bgr: np.ndarray,
    detection: CharucoDetection,
    board: object,
    config: CaptureGateConfig,
    captured_poses: list[CharucoPose],
    expected_image_size: tuple[int, int] | None,
) -> CaptureGateResult:
    """Validate one untrusted live observation at the capture boundary."""
    height, width = image_bgr.shape[:2]
    image_size = (width, height)
    if expected_image_size is not None and image_size != expected_image_size:
        return CaptureGateResult(
            False,
            f'resolution changed: {expected_image_size} -> {image_size}',
        )
    if detection.charuco_corners is None or detection.charuco_ids is None:
        return CaptureGateResult(False, 'ChArUco board not visible')

    corners = np.asarray(
        detection.charuco_corners, dtype=np.float32
    ).reshape(-1, 2)
    ids = np.asarray(detection.charuco_ids, dtype=np.int32).reshape(-1)
    count = len(corners)
    if count != len(ids):
        return CaptureGateResult(False, 'corner/id count mismatch', count)
    if count < config.min_corners:
        return CaptureGateResult(
            False,
            f'need {config.min_corners} corners (found {count})',
            count,
        )

    board_corners = np.asarray(board.getChessboardCorners())
    if np.any(ids < 0) or np.any(ids >= len(board_corners)):
        return CaptureGateResult(False, 'corner id outside board range', count)
    if len(np.unique(ids)) != count:
        return CaptureGateResult(False, 'duplicate corner ids', count)
    if _ids_collinear(board, ids) or np.linalg.matrix_rank(
        corners - corners.mean(axis=0)
    ) < 2:
        return CaptureGateResult(False, 'detected corners are collinear', count)
    if (
        np.any(corners[:, 0] < 0)
        or np.any(corners[:, 0] >= width)
        or np.any(corners[:, 1] < 0)
        or np.any(corners[:, 1] >= height)
    ):
        return CaptureGateResult(False, 'corner outside image bounds', count)

    blur = _corner_patch_laplacian(
        image_bgr, corners, config.corner_patch_radius_px
    )
    if blur < config.blur_laplacian_min:
        return CaptureGateResult(
            False,
            f'blur too high: {blur:.1f} < {config.blur_laplacian_min:.1f}',
            count,
            blur,
        )

    pose = _estimate_pose(board, corners, ids, image_size)
    if pose is None:
        return CaptureGateResult(
            False, 'board pose could not be estimated', count, blur
        )
    if not _pose_is_novel(pose, captured_poses, config):
        return CaptureGateResult(
            False, 'pose too similar to an existing capture', count, blur, pose
        )
    return CaptureGateResult(True, 'ready to capture', count, blur, pose)


def _corner_patch_laplacian(
    image_bgr: np.ndarray,
    corners: np.ndarray,
    radius: int,
) -> float:
    """Return the median Laplacian variance around detected corners."""
    gray = to_gray(image_bgr)
    height, width = gray.shape[:2]
    scores = []
    for x_pos, y_pos in corners:
        x_center = int(round(float(x_pos)))
        y_center = int(round(float(y_pos)))
        x_start = max(0, x_center - radius)
        x_stop = min(width, x_center + radius + 1)
        y_start = max(0, y_center - radius)
        y_stop = min(height, y_center + radius + 1)
        patch = gray[y_start:y_stop, x_start:x_stop]
        if patch.shape[0] >= 3 and patch.shape[1] >= 3:
            scores.append(laplacian_variance(patch))
    return float(np.median(scores)) if scores else 0.0


def _estimate_pose(
    board: object,
    corners: np.ndarray,
    ids: np.ndarray,
    image_size: tuple[int, int],
) -> CharucoPose | None:
    """Estimate approximate board pose without requiring solved intrinsics."""
    board_corners = np.asarray(
        board.getChessboardCorners(), dtype=np.float32
    ).reshape(-1, 3)
    object_points = board_corners[ids].reshape(-1, 1, 3)
    image_points = corners.astype(np.float32).reshape(-1, 1, 2)
    width, height = image_size
    focal = float(max(width, height))
    matrix = np.array([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ])
    estimate_pose = getattr(cv2.aruco, 'estimatePoseCharucoBoard', None)
    if estimate_pose is not None:
        success, rvec, tvec = estimate_pose(
            image_points, ids.reshape(-1, 1), board, matrix, None, None, None
        )
    else:
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            matrix,
            None,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not success:
        return None
    rotation, _jacobian = cv2.Rodrigues(rvec)
    board_normal = rotation[:, 2]
    cosine = float(np.clip(abs(board_normal[2]), 0.0, 1.0))
    tilt_deg = float(np.degrees(np.arccos(cosine)))
    hull = cv2.convexHull(corners.astype(np.float32))
    area_ratio = float(cv2.contourArea(hull) / max(width * height, 1))
    center = corners.mean(axis=0)
    return CharucoPose(
        center_x_ratio=float(center[0] / max(width, 1)),
        center_y_ratio=float(center[1] / max(height, 1)),
        area_ratio=area_ratio,
        tilt_deg=tilt_deg,
        distance_m=float(np.linalg.norm(tvec)),
    )


def _pose_is_novel(
    candidate: CharucoPose,
    captured: list[CharucoPose],
    config: CaptureGateConfig,
) -> bool:
    """Return true when no accepted capture has a near-identical pose."""
    for previous in captured:
        center_shift = float(np.hypot(
            candidate.center_x_ratio - previous.center_x_ratio,
            candidate.center_y_ratio - previous.center_y_ratio,
        ))
        scale_change = abs(candidate.area_ratio - previous.area_ratio) / max(
            candidate.area_ratio, previous.area_ratio, 1e-9
        )
        tilt_change = abs(candidate.tilt_deg - previous.tilt_deg)
        if (
            center_shift < config.min_center_shift_ratio
            and scale_change < config.min_scale_change_ratio
            and tilt_change < config.min_tilt_change_deg
        ):
            return False
    return True


def _ids_collinear(board: object, ids: np.ndarray) -> bool:
    """Return true when the selected board points cannot constrain a pose."""
    if hasattr(board, 'checkCharucoCornersCollinear'):
        return bool(board.checkCharucoCornersCollinear(
            np.asarray(ids, dtype=np.int32).reshape(-1, 1)
        ))
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    points = board_corners[ids, :2]
    return np.linalg.matrix_rank(points - points.mean(axis=0)) < 2


def charuco_quality_metrics(
    detection: CharucoDetection,
    expected_corners: int,
) -> dict[str, float]:
    """Convert a ChArUco detection to score-friendly quality metrics."""
    if not detection.visible or detection.charuco_corners is None:
        return {}
    count = int(len(detection.charuco_corners))
    if count <= 0:
        return {}
    corners = detection.charuco_corners.reshape(-1, 2).astype(np.float64)
    spread = np.std(corners, axis=0)
    quality = float(min(1.0, np.linalg.norm(spread) / 200.0))
    return {
        'charuco_corner_count': float(count) / float(max(expected_corners, 1)),
        'charuco_corner_quality': quality,
    }
