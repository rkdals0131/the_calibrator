"""In-memory extrinsic solve and quality-gate service."""

from __future__ import annotations

from dataclasses import dataclass

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    ExtrinsicSolution,
    solve_camera_from_lidar_with_quality,
)
from the_calibrator.calibration.projection import CameraModel


@dataclass(frozen=True)
class QualityThresholds:
    """Acceptance thresholds configured at the solve boundary."""

    max_mean_error_px: float = 5.0
    max_p95_error_px: float = 8.0
    min_inlier_ratio: float = 0.7
    min_positive_depth_ratio: float = 1.0


@dataclass(frozen=True)
class PreparedExtrinsic:
    """An in-memory solution that has not yet been published or accepted."""

    solution: ExtrinsicSolution
    passes_quality: bool
    rejection_reasons: tuple[str, ...]


def prepare_extrinsic(
    correspondences: list[Correspondence],
    camera: CameraModel,
    *,
    source_frame: str,
    target_frame: str,
    min_correspondences: int,
    thresholds: QualityThresholds,
    ransac_reprojection_error_px: float,
) -> PreparedExtrinsic:
    """Solve entirely in memory and evaluate the configured promotion gates."""
    solution = solve_camera_from_lidar_with_quality(
        correspondences,
        camera,
        source_frame=source_frame,
        target_frame=target_frame,
        min_correspondences=min_correspondences,
        ransac_reprojection_error_px=ransac_reprojection_error_px,
    )
    quality = solution.quality
    reasons = []
    if quality.mean_error_px > thresholds.max_mean_error_px:
        reasons.append(
            f'mean error {quality.mean_error_px:.2f}px > '
            f'{thresholds.max_mean_error_px:.2f}px'
        )
    if quality.p95_error_px > thresholds.max_p95_error_px:
        reasons.append(
            f'p95 error {quality.p95_error_px:.2f}px > '
            f'{thresholds.max_p95_error_px:.2f}px'
        )
    if quality.inlier_ratio < thresholds.min_inlier_ratio:
        reasons.append(
            f'inlier ratio {quality.inlier_ratio:.2f} < '
            f'{thresholds.min_inlier_ratio:.2f}'
        )
    if quality.positive_depth_ratio < thresholds.min_positive_depth_ratio:
        reasons.append(
            f'positive-depth ratio {quality.positive_depth_ratio:.2f} < '
            f'{thresholds.min_positive_depth_ratio:.2f}'
        )
    return PreparedExtrinsic(solution, not reasons, tuple(reasons))
