"""Manual correspondence based camera-LiDAR extrinsic solver."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from the_calibrator.calibration.projection import (
    CameraModel,
    reprojection_errors,
    Transform,
)


@dataclass(frozen=True)
class Correspondence:
    """One image point to LiDAR point correspondence."""

    id: int  # noqa: A003 - YAML schema uses "id" for correspondence numbers.
    image_uv: tuple[float, float]
    lidar_xyz: tuple[float, float, float]
    source: str = 'manual'


@dataclass(frozen=True)
class ExtrinsicQuality:
    """Quality measurements for one camera-from-LiDAR solve."""

    inlier_count: int
    total_count: int
    inlier_ratio: float
    positive_depth_ratio: float
    mean_error_px: float
    median_error_px: float
    p95_error_px: float
    max_error_px: float


@dataclass(frozen=True)
class ExtrinsicSolution:
    """A solved transform together with residuals and RANSAC inliers."""

    transform: Transform
    quality: ExtrinsicQuality
    errors_px: np.ndarray
    inlier_indices: np.ndarray


def solve_camera_from_lidar_with_quality(
    correspondences: list[Correspondence],
    camera: CameraModel,
    *,
    source_frame: str,
    target_frame: str,
    min_correspondences: int = 6,
    ransac_reprojection_error_px: float = 5.0,
    ransac_iterations: int = 200,
    ransac_confidence: float = 0.999,
) -> ExtrinsicSolution:
    """Solve with RANSAC, refine its inliers, and report distortion-aware quality."""
    source_frame = str(source_frame).strip()
    target_frame = str(target_frame).strip()
    if not source_frame:
        raise ValueError('source_frame is required')
    if not target_frame:
        raise ValueError('target_frame is required')
    if len(correspondences) < min_correspondences:
        raise ValueError(f'Need at least {min_correspondences} correspondences')
    object_points = np.asarray(
        [item.lidar_xyz for item in correspondences], dtype=np.float64
    )
    image_points = np.asarray(
        [item.image_uv for item in correspondences], dtype=np.float64
    )
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        camera.camera_matrix,
        camera.distortion,
        iterationsCount=int(ransac_iterations),
        reprojectionError=float(ransac_reprojection_error_px),
        confidence=float(ransac_confidence),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < 4:
        raise RuntimeError(
            'solvePnPRansac failed; add points at different depths and remove mismatches'
        )
    inlier_indices = np.asarray(inliers, dtype=np.int32).reshape(-1)
    if hasattr(cv2, 'solvePnPRefineLM'):
        rvec, tvec = cv2.solvePnPRefineLM(
            object_points[inlier_indices],
            image_points[inlier_indices],
            camera.camera_matrix,
            camera.distortion,
            rvec,
            tvec,
        )
    rotation, _ = cv2.Rodrigues(rvec)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise RuntimeError('Solved rotation matrix is not orthonormal')
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise RuntimeError('Solved rotation matrix determinant is not +1')
    transform = Transform(
        rotation=rotation,
        translation=np.asarray(tvec, dtype=np.float64).reshape(3),
        source_frame=source_frame,
        target_frame=target_frame,
    )
    errors = reprojection_errors(image_points, object_points, camera, transform)
    depths = transform.transform_points(object_points)[:, 2]
    quality = ExtrinsicQuality(
        inlier_count=int(len(inlier_indices)),
        total_count=int(len(correspondences)),
        inlier_ratio=float(len(inlier_indices) / len(correspondences)),
        positive_depth_ratio=float(np.count_nonzero(depths > 0.0) / len(depths)),
        mean_error_px=float(np.mean(errors)),
        median_error_px=float(np.median(errors)),
        p95_error_px=float(np.percentile(errors, 95)),
        max_error_px=float(np.max(errors)),
    )
    return ExtrinsicSolution(
        transform=transform,
        quality=quality,
        errors_px=errors,
        inlier_indices=inlier_indices,
    )


def solve_camera_from_lidar(
    correspondences: list[Correspondence],
    camera: CameraModel,
    *,
    source_frame: str,
    target_frame: str,
    min_correspondences: int = 6,
) -> Transform:
    """Solve T_camera_optical_from_lidar and return its transform."""
    return solve_camera_from_lidar_with_quality(
        correspondences,
        camera,
        source_frame=source_frame,
        target_frame=target_frame,
        min_correspondences=min_correspondences,
    ).transform


def correspondence_to_dict(correspondence: Correspondence) -> dict[str, object]:
    """Serialize a correspondence to YAML-safe data."""
    return {
        'id': int(correspondence.id),
        'image_uv': [float(v) for v in correspondence.image_uv],
        'lidar_xyz': [float(v) for v in correspondence.lidar_xyz],
        'source': correspondence.source,
    }


def correspondence_from_dict(data: dict[str, object]) -> Correspondence:
    """Deserialize a correspondence from YAML data."""
    return Correspondence(
        id=int(data['id']),
        image_uv=tuple(float(v) for v in data['image_uv']),
        lidar_xyz=tuple(float(v) for v in data['lidar_xyz']),
        source=str(data.get('source', 'manual')),
    )
