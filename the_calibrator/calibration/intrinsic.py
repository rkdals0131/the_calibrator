"""ChArUco based intrinsic calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from the_calibrator.calibration.projection import CameraModel


@dataclass(frozen=True)
class IntrinsicResult:
    """Primary pinhole/plumb-bob intrinsic calibration result."""

    camera: CameraModel
    rms_px: float
    valid_image_count: int
    image_size: tuple[int, int]

    @property
    def quality_label(self) -> str:
        """Return the documented quality label for the RMS value."""
        if self.rms_px < 0.5:
            return 'GOOD'
        if self.rms_px < 1.0:
            return 'USABLE'
        return 'CHECK_AGAIN'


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
    }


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
        for u, v in points:
            col = int(np.clip(u / max(width, 1) * cols, 0, cols - 1))
            row = int(np.clip(v / max(height, 1) * rows, 0, rows - 1))
            heatmap[row, col] += 1
    return {
        'grid_cols': cols,
        'grid_rows': rows,
        'image_width': width,
        'image_height': height,
        'counts': heatmap.tolist(),
    }


def calibrate_charuco_pinhole(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
) -> IntrinsicResult:
    """Run OpenCV ChArUco pinhole calibration."""
    if not all_charuco_corners:
        raise ValueError('No ChArUco observations captured')
    if hasattr(cv2.aruco, 'calibrateCameraCharuco'):
        rms, matrix, distortion, _rvecs, _tvecs = cv2.aruco.calibrateCameraCharuco(
            charucoCorners=all_charuco_corners,
            charucoIds=all_charuco_ids,
            board=board,
            imageSize=image_size,
            cameraMatrix=None,
            distCoeffs=None,
        )
    else:
        object_points, image_points = _charuco_points_for_calibrate_camera(
            all_charuco_corners, all_charuco_ids, board
        )
        rms, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
        )
    camera = CameraModel(width=image_size[0], height=image_size[1],
                         camera_matrix=matrix, distortion=distortion)
    return IntrinsicResult(camera=camera, rms_px=float(rms),
                           valid_image_count=len(all_charuco_corners),
                           image_size=image_size)


def _charuco_points_for_calibrate_camera(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Map ChArUco corner ids to object/image points for cv2.calibrateCamera."""
    if hasattr(board, 'matchImagePoints'):
        return _charuco_points_with_board_match(
            all_charuco_corners, all_charuco_ids, board
        )
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    object_points = []
    image_points = []
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        if ids is None or corners is None:
            continue
        flat_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        image = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        valid = (flat_ids >= 0) & (flat_ids < len(board_corners))
        if int(valid.sum()) < 4:
            continue
        if _charuco_ids_collinear(board, flat_ids[valid]):
            continue
        object_points.append(board_corners[flat_ids[valid]].reshape(-1, 1, 3))
        image_points.append(image[valid].reshape(-1, 1, 2))
    if not object_points:
        raise ValueError('No valid ChArUco corner ids captured')
    return object_points, image_points


def _charuco_points_with_board_match(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Use the current OpenCV board API to map ChArUco ids to 3D/2D points."""
    object_points = []
    image_points = []
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        if ids is None or corners is None:
            continue
        ids_array = np.asarray(ids, dtype=np.int32).reshape(-1, 1)
        if len(ids_array) < 4 or _charuco_ids_collinear(board, ids_array):
            continue
        image = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
        obj_points, img_points = board.matchImagePoints(image, ids_array)
        if len(obj_points) < 4:
            continue
        object_points.append(np.asarray(obj_points, dtype=np.float32))
        image_points.append(np.asarray(img_points, dtype=np.float32))
    if not object_points:
        raise ValueError('No valid ChArUco corner ids captured')
    return object_points, image_points


def _charuco_ids_collinear(board: object, ids: np.ndarray) -> bool:
    """Return true for ChArUco observations that cannot constrain calibration."""
    if hasattr(board, 'checkCharucoCornersCollinear'):
        return bool(board.checkCharucoCornersCollinear(
            np.asarray(ids, dtype=np.int32).reshape(-1, 1)
        ))
    return False
