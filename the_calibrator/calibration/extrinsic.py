"""Manual correspondence based camera-LiDAR extrinsic solver."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from the_calibrator.calibration.projection import CameraModel, Transform


@dataclass(frozen=True)
class Correspondence:
    """One image point to LiDAR point correspondence."""

    id: int  # noqa: A003 - YAML schema uses "id" for correspondence numbers.
    image_uv: tuple[float, float]
    lidar_xyz: tuple[float, float, float]
    source: str = 'manual'


def solve_camera_from_lidar(
    correspondences: list[Correspondence],
    camera: CameraModel,
    min_correspondences: int = 6,
) -> Transform:
    """Solve T_camera_optical_from_lidar with OpenCV solvePnP."""
    if len(correspondences) < min_correspondences:
        raise ValueError(f'Need at least {min_correspondences} correspondences')
    object_points = np.asarray([c.lidar_xyz for c in correspondences],
                               dtype=np.float64)
    image_points = np.asarray([c.image_uv for c in correspondences],
                              dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera.camera_matrix,
        camera.distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError('solvePnP failed')
    rotation, _ = cv2.Rodrigues(rvec)
    return Transform(rotation=rotation, translation=tvec.reshape(3),
                     source_frame='lidar', target_frame='camera_optical')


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
