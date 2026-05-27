"""Small point cloud filtering helpers."""

from __future__ import annotations

import numpy as np


def finite_xyz(points_xyz: np.ndarray) -> np.ndarray:
    """Return only finite 3D points."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    return points[np.isfinite(points).all(axis=1)]
