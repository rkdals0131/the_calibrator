"""Extrinsic artifact serialization and immutable publication."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from the_calibrator.calibration.extrinsic import Correspondence
from the_calibrator.extrinsic.session import ExtrinsicSession
from the_calibrator.extrinsic.solver_service import PreparedExtrinsic
from the_calibrator.storage.artifacts import (
    load_latest_run,
    publish_extrinsic_run,
    sha256_file,
)
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.yaml_io import write_yaml


def transform_matrix(transform) -> np.ndarray:
    """Return a 4x4 homogeneous transform matrix."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = transform.rotation
    matrix[:3, 3] = transform.translation
    return matrix


def rotation_quaternion(
    rotation: np.ndarray,
) -> tuple[float, float, float, float]:
    """Convert a proper rotation matrix to x/y/z/w quaternion order."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (matrix[2, 1] - matrix[1, 2]) / scale
        qy = (matrix[0, 2] - matrix[2, 0]) / scale
        qz = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = np.sqrt(
                1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]
            ) * 2.0
            qw = (matrix[2, 1] - matrix[1, 2]) / scale
            qx = 0.25 * scale
            qy = (matrix[0, 1] + matrix[1, 0]) / scale
            qz = (matrix[0, 2] + matrix[2, 0]) / scale
        elif index == 1:
            scale = np.sqrt(
                1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]
            ) * 2.0
            qw = (matrix[0, 2] - matrix[2, 0]) / scale
            qx = (matrix[0, 1] + matrix[1, 0]) / scale
            qy = 0.25 * scale
            qz = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(
                1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]
            ) * 2.0
            qw = (matrix[1, 0] - matrix[0, 1]) / scale
            qx = (matrix[0, 2] + matrix[2, 0]) / scale
            qy = (matrix[1, 2] + matrix[2, 1]) / scale
            qz = 0.25 * scale
    return float(qx), float(qy), float(qz), float(qw)


def rotation_rpy(rotation: np.ndarray) -> tuple[float, float, float]:
    """Convert a rotation matrix to roll/pitch/yaw radians."""
    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pitch = float(
        np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0]))
    )
    if abs(np.cos(pitch)) > 1e-8:
        roll = float(np.arctan2(matrix[2, 1], matrix[2, 2]))
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    else:
        roll = float(np.arctan2(-matrix[1, 2], matrix[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def correspondence_data(
    correspondences: list[Correspondence],
) -> dict[str, object]:
    """Return the run-local correspondence artifact mapping."""
    return {
        'columns': ['id', 'x', 'y', 'z', 'u', 'v'],
        'points': [
            [
                item.id,
                item.lidar_xyz[0],
                item.lidar_xyz[1],
                item.lidar_xyz[2],
                item.image_uv[0],
                item.image_uv[1],
            ]
            for item in correspondences
        ],
    }


def extrinsic_data(
    args,
    session: ExtrinsicSession,
    prepared: PreparedExtrinsic,
) -> dict[str, object]:
    """Serialize one prepared solution without path-dependent provenance."""
    solution = prepared.solution
    transform = solution.transform
    quality = solution.quality
    matrix = transform_matrix(transform)
    quaternion = rotation_quaternion(transform.rotation)
    rpy = rotation_rpy(transform.rotation)
    tf_command = (
        'ros2 run tf2_ros static_transform_publisher '
        f'{transform.translation[0]:.9f} {transform.translation[1]:.9f} '
        f'{transform.translation[2]:.9f} {quaternion[0]:.9f} '
        f'{quaternion[1]:.9f} {quaternion[2]:.9f} {quaternion[3]:.9f} '
        f'{transform.source_frame} {transform.target_frame}'
    )
    return {
        'camera': args.camera,
        'source_frame': transform.source_frame,
        'target_frame': transform.target_frame,
        'image_size': list(session.intrinsic_image_size),
        'T_camera_optical_from_lidar': matrix,
        'extrinsic_matrix': matrix,
        'translation_xyz_m': transform.translation,
        'quaternion_xyzw': quaternion,
        'rpy_rad': rpy,
        'correspondence_count': len(session.correspondences),
        'quality': {
            'inlier_count': quality.inlier_count,
            'total_count': quality.total_count,
            'inlier_ratio': quality.inlier_ratio,
            'positive_depth_ratio': quality.positive_depth_ratio,
            'mean_error_px': quality.mean_error_px,
            'median_error_px': quality.median_error_px,
            'p95_error_px': quality.p95_error_px,
            'max_error_px': quality.max_error_px,
            'residuals_px': solution.errors_px,
            'inlier_indices': solution.inlier_indices,
        },
        'static_transform_publisher': tf_command,
    }


def publish_solution(
    args,
    sensors_config: dict,
    session: ExtrinsicSession,
    prepared: PreparedExtrinsic,
    intrinsic: Path,
    *,
    accept: bool,
) -> Path:
    """Publish a rejected/candidate/accepted immutable run after review."""
    if accept and not prepared.passes_quality:
        raise ValueError(
            'Cannot accept a quality-rejected solve: '
            + '; '.join(prepared.rejection_reasons)
        )
    root = calibration_root(sensors_config)
    if accept:
        latest = load_latest_run(root, args.camera, 'intrinsic')
        if sha256_file(intrinsic) != str(latest.manifest['intrinsic_sha256']):
            raise ValueError(
                'Cannot accept extrinsic against a stale or unaccepted intrinsic'
            )
    status = 'accepted' if accept else (
        'candidate' if prepared.passes_quality else 'rejected'
    )
    data = extrinsic_data(args, session, prepared)
    data['status'] = status
    run = publish_extrinsic_run(
        root,
        camera=args.camera,
        intrinsic_path=intrinsic,
        correspondences_data=correspondence_data(session.correspondences),
        extrinsic_data=data,
        status=status,
        sample_metadata=session.sample_dicts(),
    )
    if args.output:
        write_yaml(Path(args.output), data)
    return run.directory / 'extrinsic.yaml'
