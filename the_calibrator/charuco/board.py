"""Build OpenCV ChArUco boards from config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2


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
    charuco = config.get('charuco', {})
    return CharucoBoardConfig(
        squares_x=int(charuco.get('squares_x', 7)),
        squares_y=int(charuco.get('squares_y', 11)),
        square_length_m=float(charuco.get('square_length_m', 0.06)),
        marker_length_m=float(charuco.get('marker_length_m', 0.045)),
        dictionary=str(charuco.get('dictionary', 'DICT_5X5_100')),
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
