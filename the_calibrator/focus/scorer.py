"""Focus score fusion for image and optional ChArUco quality metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from the_calibrator.focus.metrics import compute_image_metrics
from the_calibrator.focus.normalizer import RollingPercentileNormalizer


DEFAULT_WEIGHTS = {
    'laplacian_var': 0.35,
    'tenengrad': 0.25,
    'brenner': 0.10,
    'fft_high_freq': 0.10,
    'charuco_corner_count': 0.10,
    'charuco_corner_quality': 0.05,
    'charuco_reprojection': 0.05,
}


@dataclass(frozen=True)
class FocusScore:
    """Computed focus score and its supporting metrics."""

    score: float
    raw_metrics: dict[str, float]
    normalized_metrics: dict[str, float]


class FocusScorer:
    """Fuse normalized focus metrics into a single higher-is-better score."""

    def __init__(self, weights: dict[str, float] | None = None,
                 window: int = 120) -> None:
        """Create the scorer."""
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.normalizer = RollingPercentileNormalizer(window=window)

    def score(self, image_bgr: np.ndarray,
              charuco_metrics: dict[str, float] | None = None) -> FocusScore:
        """Compute the fused focus score."""
        raw = compute_image_metrics(image_bgr)
        if charuco_metrics:
            raw.update({k: float(v) for k, v in charuco_metrics.items()})
        normalized = self.normalizer.update(raw)
        active_weights = {
            name: weight
            for name, weight in self.weights.items()
            if name in normalized
        }
        total_weight = sum(active_weights.values())
        fused = 0.0
        if total_weight > 0:
            fused = sum(
                normalized[name] * weight
                for name, weight in active_weights.items()
            ) / total_weight
        return FocusScore(score=float(fused), raw_metrics=raw,
                          normalized_metrics=normalized)


def scorer_from_config(config: dict[str, Any]) -> FocusScorer:
    """Build a focus scorer from calibration config."""
    focus_config = config.get('focus', {})
    weights = focus_config.get('weights', DEFAULT_WEIGHTS)
    return FocusScorer(weights=weights)
