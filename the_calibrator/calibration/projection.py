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

    def require_source_frame(self, frame_id: str) -> None:
        """Reject applying this transform to points expressed in another frame."""
        actual = str(frame_id).strip()
        expected = str(self.source_frame).strip()
        if not actual:
            raise ValueError('Point cloud frame_id is empty')
        if not expected:
            raise ValueError('Extrinsic source_frame is empty')
        if actual != expected:
            raise ValueError(
                f'Point cloud frame {actual!r} does not match extrinsic '
                f'source_frame {expected!r}'
            )


def project_camera_points(
    points_cam: np.ndarray,
    camera: CameraModel,
) -> np.ndarray:
    """Project camera-frame points with the camera's complete distortion model."""
    points = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    uv, _jacobian = cv2.projectPoints(
        points,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        camera.camera_matrix,
        camera.distortion,
    )
    return uv.reshape(-1, 2)


def require_projection_frames(
    transform: Transform,
    *,
    image_frame: str,
    cloud_frame: str,
) -> None:
    """Require live image/cloud frames to match an extrinsic transform."""
    transform.require_source_frame(cloud_frame)
    actual_image = str(image_frame).strip()
    if not actual_image:
        raise ValueError('Image frame_id is empty')
    if actual_image != transform.target_frame:
        raise ValueError(
            f'Image frame {actual_image!r} does not match extrinsic '
            f'target_frame {transform.target_frame!r}'
        )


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
    uv = project_camera_points(safe, camera)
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
    uv = project_camera_points(points_cam, camera)
    return np.linalg.norm(np.asarray(image_uv, dtype=np.float64) - uv, axis=1)
