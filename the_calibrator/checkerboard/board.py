"""Build a metric plain-checkerboard model from configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CheckerboardConfig:
    """Physical checkerboard dimensions expressed as square counts."""

    squares_x: int
    squares_y: int
    square_length_m: float

    @property
    def pattern_size(self) -> tuple[int, int]:
        """Return OpenCV's internal-corner dimensions."""
        return self.squares_x - 1, self.squares_y - 1


class CheckerboardBoard:
    """Metric object-point model with the board API used by calibration."""

    def __init__(self, config: CheckerboardConfig) -> None:
        """Construct row-major internal-corner coordinates."""
        self.config = config
        cols, rows = config.pattern_size
        points = np.zeros((cols * rows, 3), dtype=np.float32)
        points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        points[:, :2] *= config.square_length_m
        self._corners = points

    def getChessboardCorners(self) -> np.ndarray:
        """Return metric internal corners in OpenCV-compatible order."""
        return self._corners.copy()


def config_from_mapping(config: dict[str, Any]) -> CheckerboardConfig:
    """Extract and validate the plain-checkerboard configuration."""
    checkerboard = config.get('checkerboard')
    if not isinstance(checkerboard, dict):
        raise ValueError(
            'Missing required calibration config section: checkerboard'
        )
    required = ('squares_x', 'squares_y', 'square_length_m')
    missing = [key for key in required if key not in checkerboard]
    if missing:
        raise ValueError(
            'Missing required checkerboard config keys: ' + ', '.join(missing)
        )
    result = CheckerboardConfig(
        squares_x=int(checkerboard['squares_x']),
        squares_y=int(checkerboard['squares_y']),
        square_length_m=float(checkerboard['square_length_m']),
    )
    if result.squares_x < 3 or result.squares_y < 3:
        raise ValueError('checkerboard requires at least 3x3 squares')
    if result.square_length_m <= 0.0:
        raise ValueError('checkerboard square_length_m must be positive')
    return result


def create_board(config: CheckerboardConfig) -> CheckerboardBoard:
    """Create the metric checkerboard model."""
    return CheckerboardBoard(config)
