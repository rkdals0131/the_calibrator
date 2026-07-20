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
    fused_score: float


class FocusScorer:
    """Fuse normalized focus metrics into a single higher-is-better score."""

    def __init__(self, weights: dict[str, float] | None = None,
                 window: int = 120, gamma: float = 1.6,
                 ema_alpha: float = 0.18) -> None:
        """Create the scorer."""
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.normalizer = RollingPercentileNormalizer(window=window)
        self.gamma = float(gamma)
        self.ema_alpha = float(ema_alpha)
        self._ema: float | None = None

    def score(self, image_bgr: np.ndarray,
              charuco_metrics: dict[str, float] | None = None) -> FocusScore:
        """Compute the fused focus score."""
        return self.score_metrics(compute_image_metrics(image_bgr), charuco_metrics)

    def score_metrics(
        self,
        image_metrics: dict[str, float],
        charuco_metrics: dict[str, float] | None = None,
    ) -> FocusScore:
        """Fuse already-computed image metrics with optional ChArUco metrics."""
        raw = {name: float(value) for name, value in image_metrics.items()}
        if charuco_metrics:
            raw.update({k: float(v) for k, v in charuco_metrics.items()})
        normalized = self.normalizer.update(_compress_metrics(raw))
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
        fused = float(np.clip(fused, 0.0, 1.0))
        curved = float(fused ** self.gamma)
        if self._ema is None:
            self._ema = curved
        else:
            alpha = float(np.clip(self.ema_alpha, 0.0, 1.0))
            self._ema = self._ema * (1.0 - alpha) + curved * alpha
        return FocusScore(score=float(self._ema), raw_metrics=raw,
                          normalized_metrics=normalized, fused_score=fused)


def _compress_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """Compress high dynamic range image metrics before rolling normalization."""
    compressed = {}
    for name, value in metrics.items():
        finite_value = float(value) if np.isfinite(value) else 0.0
        if name in {'laplacian_var', 'tenengrad', 'brenner', 'fft_high_freq'}:
            compressed[name] = float(np.log1p(max(finite_value, 0.0)))
        else:
            compressed[name] = finite_value
    return compressed


def scorer_from_config(config: dict[str, Any]) -> FocusScorer:
    """Build a focus scorer from calibration config."""
    focus_config = config.get('focus', {})
    weights = focus_config.get('weights', DEFAULT_WEIGHTS)
    return FocusScorer(weights=weights)
