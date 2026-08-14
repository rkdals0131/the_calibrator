"""Build OpenCV ChArUco boards from config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CharucoBoardConfig:
    """Physical ChArUco board parameters."""

    squares_x: int
    squares_y: int
    square_length_m: float
    marker_length_m: float
    dictionary: str


def _dictionary(name: str) -> object:
    """Return an OpenCV aruco dictionary by symbolic name."""
    if not hasattr(cv2.aruco, name):
        raise ValueError(f'Unknown ArUco dictionary: {name}')
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def config_from_mapping(config: dict[str, Any]) -> CharucoBoardConfig:
    """Extract ChArUco board settings from calibration config."""
    required = (
        'squares_x',
        'squares_y',
        'square_length_m',
        'marker_length_m',
        'dictionary',
    )
    charuco = config.get('charuco')
    if not isinstance(charuco, dict):
        raise ValueError('Missing required calibration config section: charuco')
    missing = [key for key in required if key not in charuco]
    if missing:
        raise ValueError(
            'Missing required ChArUco config keys: ' + ', '.join(missing)
        )
    return CharucoBoardConfig(
        squares_x=int(charuco['squares_x']),
        squares_y=int(charuco['squares_y']),
        square_length_m=float(charuco['square_length_m']),
        marker_length_m=float(charuco['marker_length_m']),
        dictionary=str(charuco['dictionary']),
    )


def create_board(board_config: CharucoBoardConfig) -> object:
    """Create a ChArUco board for the installed OpenCV API version."""
    aruco_dict = _dictionary(board_config.dictionary)
    size = (board_config.squares_x, board_config.squares_y)
    if hasattr(cv2.aruco, 'CharucoBoard'):
        return cv2.aruco.CharucoBoard(
            size,
            board_config.square_length_m,
            board_config.marker_length_m,
            aruco_dict,
        )
    return cv2.aruco.CharucoBoard_create(
        board_config.squares_x,
        board_config.squares_y,
        board_config.square_length_m,
        board_config.marker_length_m,
        aruco_dict,
    )


def board_corners(board: object) -> np.ndarray:
    """Return metric corners across old and new OpenCV board APIs."""
    getter = getattr(board, 'getChessboardCorners', None)
    if getter is not None:
        return np.asarray(getter())
    corners = getattr(board, 'chessboardCorners', None)
    if corners is None:
        raise ValueError('Calibration board does not expose metric corners')
    return np.asarray(corners)
