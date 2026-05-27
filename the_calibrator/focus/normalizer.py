"""Rolling percentile normalization for focus scores."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import DefaultDict

import numpy as np


class RollingPercentileNormalizer:
    """Normalize named metrics using rolling p05/p95 robust min-max bounds."""

    def __init__(self, window: int = 120, lower: float = 5.0,
                 upper: float = 95.0) -> None:
        """Create the normalizer."""
        self.window = int(window)
        self.lower = float(lower)
        self.upper = float(upper)
        self._values: DefaultDict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )

    def update(self, metrics: dict[str, float]) -> dict[str, float]:
        """Add new raw metrics and return normalized values in [0, 1]."""
        normalized = {}
        for name, value in metrics.items():
            finite_value = float(value) if np.isfinite(value) else 0.0
            values = self._values[name]
            values.append(finite_value)
            arr = np.asarray(values, dtype=np.float64)
            p_low = float(np.percentile(arr, self.lower))
            p_high = float(np.percentile(arr, self.upper))
            denom = p_high - p_low
            if denom <= 1e-12:
                normalized[name] = 0.0
            else:
                normalized[name] = float(np.clip((finite_value - p_low) / denom, 0, 1))
        return normalized
