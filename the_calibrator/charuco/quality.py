"""Quality proxies for detected ChArUco observations."""

from __future__ import annotations

import numpy as np

from the_calibrator.charuco.detector import CharucoDetection


def charuco_quality_metrics(detection: CharucoDetection,
                            expected_corners: int) -> dict[str, float]:
    """Convert a ChArUco detection to score-friendly quality metrics."""
    if not detection.visible or detection.charuco_corners is None:
        return {}
    count = int(len(detection.charuco_corners))
    if count <= 0:
        return {}
    corners = detection.charuco_corners.reshape(-1, 2).astype(np.float64)
    spread = np.std(corners, axis=0)
    quality = float(min(1.0, np.linalg.norm(spread) / 200.0))
    return {
        'charuco_corner_count': float(count) / float(max(expected_corners, 1)),
        'charuco_corner_quality': quality,
        'charuco_reprojection': quality,
    }
