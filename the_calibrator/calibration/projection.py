"""Camera projection math and overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera model with plumb-bob distortion coefficients."""

    width: int
    height: int
    camera_matrix: np.ndarray
    distortion: np.ndarray
    distortion_model: str = 'plumb_bob'

    @classmethod
    def from_values(
        cls,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        distortion: list[float] | np.ndarray | None = None,
    ) -> 'CameraModel':
        """Create a camera model from scalar intrinsics."""
        matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                          dtype=np.float64)
        dist = np.asarray(distortion if distortion is not None else [0, 0, 0, 0, 0],
                          dtype=np.float64).reshape(-1, 1)
        return cls(width=width, height=height, camera_matrix=matrix,
                   distortion=dist)


@dataclass(frozen=True)
class Transform:
    """Rigid transform that maps points into the camera optical frame."""

    rotation: np.ndarray
    translation: np.ndarray
    source_frame: str = 'lidar'
    target_frame: str = 'camera_optical'

    @classmethod
    def identity(cls) -> 'Transform':
        """Create an identity transform."""
        return cls(rotation=np.eye(3, dtype=np.float64),
                   translation=np.zeros(3, dtype=np.float64))

    def transform_points(self, points_xyz: np.ndarray) -> np.ndarray:
        """Apply the transform to an Nx3 point array."""
        points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        return points @ self.rotation.T + self.translation.reshape(1, 3)


def project_points(
    points_xyz: np.ndarray,
    camera: CameraModel,
    transform: Transform,
    min_depth_m: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project LiDAR points into image pixels.

    Returns a tuple of visible UV coordinates and a boolean mask over the input
    points. The mask is true only for points in front of the camera and inside
    image bounds.
    """
    points_cam = transform.transform_points(points_xyz)
    z = points_cam[:, 2]
    depth_mask = z > float(min_depth_m)
    safe = points_cam[depth_mask]
    if safe.size == 0:
        return np.empty((0, 2), dtype=np.float64), depth_mask
    fx = camera.camera_matrix[0, 0]
    fy = camera.camera_matrix[1, 1]
    cx = camera.camera_matrix[0, 2]
    cy = camera.camera_matrix[1, 2]
    uv = np.column_stack((fx * safe[:, 0] / safe[:, 2] + cx,
                          fy * safe[:, 1] / safe[:, 2] + cy))
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    full_mask = np.zeros(points_cam.shape[0], dtype=bool)
    depth_indices = np.flatnonzero(depth_mask)
    full_mask[depth_indices[inside]] = True
    return uv[inside], full_mask


def draw_projection_overlay(
    image_bgr: np.ndarray,
    points_xyz: np.ndarray,
    camera: CameraModel,
    transform: Transform,
    min_depth_m: float = 0.2,
) -> tuple[np.ndarray, int]:
    """Draw projected cloud points onto an image and return point count."""
    overlay = image_bgr.copy()
    uv, _mask = project_points(points_xyz, camera, transform, min_depth_m)
    for u, v in uv.astype(int):
        cv2.circle(overlay, (int(u), int(v)), 1, (0, 255, 255), -1,
                   lineType=cv2.LINE_AA)
    return overlay, int(len(uv))


def reprojection_errors(
    image_uv: np.ndarray,
    lidar_xyz: np.ndarray,
    camera: CameraModel,
    transform: Transform,
) -> np.ndarray:
    """Return pixel reprojection errors for selected correspondence pairs."""
    points_cam = transform.transform_points(lidar_xyz)
    fx = camera.camera_matrix[0, 0]
    fy = camera.camera_matrix[1, 1]
    cx = camera.camera_matrix[0, 2]
    cy = camera.camera_matrix[1, 2]
    uv = np.column_stack((fx * points_cam[:, 0] / points_cam[:, 2] + cx,
                          fy * points_cam[:, 1] / points_cam[:, 2] + cy))
    return np.linalg.norm(np.asarray(image_uv, dtype=np.float64) - uv, axis=1)
