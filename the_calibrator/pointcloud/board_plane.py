"""Experimental board-plane helpers for future FOV refinement."""

from __future__ import annotations

import numpy as np


def centroid_distance(points_xyz: np.ndarray) -> float | None:
    """Return distance to the centroid of supplied board candidate points."""
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return None
    centroid = np.mean(points, axis=0)
    return float(np.linalg.norm(centroid))
