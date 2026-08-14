"""Stereo calibration from synchronized ChArUco observations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import cv2
import numpy as np

from the_calibrator.calibration.projection import CameraModel
from the_calibrator.charuco.board import board_corners


@dataclass(frozen=True)
class StereoObservation:
    """ChArUco corners detected in one synchronized left/right image pair."""

    left_corners: np.ndarray
    left_ids: np.ndarray
    right_corners: np.ndarray
    right_ids: np.ndarray
    stamp_delta_sec: float


@dataclass(frozen=True)
class StereoResult:
    """Rigid transform from the left optical frame to the right optical frame."""

    rms_px: float
    rotation_right_from_left: np.ndarray
    translation_right_from_left_m: np.ndarray
    essential_matrix: np.ndarray
    fundamental_matrix: np.ndarray
    capture_count: int
    common_corner_counts: tuple[int, ...]
    max_sync_stamp_delta_sec: float

    @property
    def baseline_m(self) -> float:
        """Return the Euclidean separation between camera optical origins."""
        return float(np.linalg.norm(self.translation_right_from_left_m))

    @property
    def rotation_angle_deg(self) -> float:
        """Return the magnitude of the relative camera rotation."""
        cosine = (np.trace(self.rotation_right_from_left) - 1.0) / 2.0
        return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))

    @property
    def transform_right_from_left(self) -> np.ndarray:
        """Return the relative transform as a homogeneous 4x4 matrix."""
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation_right_from_left
        transform[:3, 3] = self.translation_right_from_left_m.reshape(3)
        return transform


def _matched_view(
    observation: StereoObservation,
    board_points: np.ndarray,
    min_common_corners: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble one deterministic common-corner view for OpenCV."""
    left_corners = np.asarray(observation.left_corners, dtype=np.float32).reshape(-1, 2)
    right_corners = np.asarray(observation.right_corners, dtype=np.float32).reshape(-1, 2)
    left_ids = np.asarray(observation.left_ids, dtype=np.int32).reshape(-1)
    right_ids = np.asarray(observation.right_ids, dtype=np.int32).reshape(-1)
    if len(left_corners) != len(left_ids) or len(right_corners) != len(right_ids):
        raise ValueError('ChArUco corner and ID counts do not match')
    if not np.isfinite(left_corners).all() or not np.isfinite(right_corners).all():
        raise ValueError('ChArUco image corners must be finite')
    if len(set(left_ids.tolist())) != len(left_ids):
        raise ValueError('Left ChArUco corner IDs must be unique')
    if len(set(right_ids.tolist())) != len(right_ids):
        raise ValueError('Right ChArUco corner IDs must be unique')
    if (
        np.any(left_ids < 0)
        or np.any(right_ids < 0)
        or np.any(left_ids >= len(board_points))
        or np.any(right_ids >= len(board_points))
    ):
        raise ValueError('ChArUco corner ID is outside the configured board')

    left_by_id = dict(zip(left_ids.tolist(), left_corners))
    right_by_id = dict(zip(right_ids.tolist(), right_corners))
    common_ids = sorted(set(left_by_id).intersection(right_by_id))
    if len(common_ids) < min_common_corners:
        raise ValueError(
            f'Stereo observation has {len(common_ids)} common ChArUco corners; '
            f'need at least {min_common_corners}'
        )
    object_points = board_points[common_ids].astype(np.float32, copy=True)
    left_points = np.asarray(
        [left_by_id[corner_id] for corner_id in common_ids], dtype=np.float32
    )
    right_points = np.asarray(
        [right_by_id[corner_id] for corner_id in common_ids], dtype=np.float32
    )
    return object_points, left_points, right_points


def solve_stereo_charuco(
    observations: Iterable[StereoObservation],
    board: object,
    left_camera: CameraModel,
    right_camera: CameraModel,
    image_size: tuple[int, int],
    min_common_corners: int = 6,
) -> StereoResult:
    """Solve ``T_right_from_left`` while keeping accepted intrinsics fixed."""
    views = tuple(observations)
    if not views:
        raise ValueError('At least one synchronized stereo observation is required')
    if min_common_corners < 4:
        raise ValueError('min_common_corners must be at least 4')
    width, height = (int(image_size[0]), int(image_size[1]))
    if (width, height) != (left_camera.width, left_camera.height):
        raise ValueError('Left intrinsic image size does not match stereo captures')
    if (width, height) != (right_camera.width, right_camera.height):
        raise ValueError('Right intrinsic image size does not match stereo captures')
    if left_camera.distortion_model != 'plumb_bob':
        raise ValueError('Left intrinsic must use the plumb_bob distortion model')
    if right_camera.distortion_model != 'plumb_bob':
        raise ValueError('Right intrinsic must use the plumb_bob distortion model')

    board_points = np.asarray(board_corners(board), dtype=np.float32)
    matched = [
        _matched_view(view, board_points, min_common_corners) for view in views
    ]
    object_points = [item[0] for item in matched]
    left_points = [item[1] for item in matched]
    right_points = [item[2] for item in matched]
    left_matrix = np.asarray(left_camera.camera_matrix, dtype=np.float64).copy()
    left_distortion = np.asarray(left_camera.distortion, dtype=np.float64).copy()
    right_matrix = np.asarray(right_camera.camera_matrix, dtype=np.float64).copy()
    right_distortion = np.asarray(right_camera.distortion, dtype=np.float64).copy()
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-7,
    )
    (
        rms,
        _left_matrix,
        _left_distortion,
        _right_matrix,
        _right_distortion,
        rotation,
        translation,
        essential,
        fundamental,
    ) = cv2.stereoCalibrate(
        object_points,
        left_points,
        right_points,
        left_matrix,
        left_distortion,
        right_matrix,
        right_distortion,
        (width, height),
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=criteria,
    )
    if not np.isfinite(rms) or not np.isfinite(rotation).all():
        raise ValueError('Stereo calibration produced non-finite output')
    if not np.isfinite(translation).all():
        raise ValueError('Stereo calibration produced non-finite translation')
    return StereoResult(
        rms_px=float(rms),
        rotation_right_from_left=np.asarray(rotation, dtype=np.float64),
        translation_right_from_left_m=np.asarray(
            translation, dtype=np.float64
        ).reshape(3),
        essential_matrix=np.asarray(essential, dtype=np.float64),
        fundamental_matrix=np.asarray(fundamental, dtype=np.float64),
        capture_count=len(views),
        common_corner_counts=tuple(len(item[0]) for item in matched),
        max_sync_stamp_delta_sec=max(
            abs(float(view.stamp_delta_sec)) for view in views
        ),
    )


def stereo_result_yaml(
    result: StereoResult,
    *,
    source_frame: str,
    target_frame: str,
    image_size: tuple[int, int],
    left_intrinsic: dict,
    right_intrinsic: dict,
) -> dict:
    """Serialize a stereo result with explicit transform and provenance semantics."""
    return {
        'calibration_type': 'stereo',
        'transform_direction': 'right_from_left',
        'source_frame': source_frame,
        'target_frame': target_frame,
        'image_size': [int(image_size[0]), int(image_size[1])],
        'T_right_from_left': result.transform_right_from_left,
        'rotation_matrix_right_from_left': result.rotation_right_from_left,
        'translation_right_from_left_m': result.translation_right_from_left_m,
        'baseline_m': result.baseline_m,
        'rotation_angle_deg': result.rotation_angle_deg,
        'rms_px': result.rms_px,
        'capture_count': result.capture_count,
        'common_corner_counts': result.common_corner_counts,
        'max_sync_stamp_delta_sec': result.max_sync_stamp_delta_sec,
        'left_intrinsic': left_intrinsic,
        'right_intrinsic': right_intrinsic,
    }
