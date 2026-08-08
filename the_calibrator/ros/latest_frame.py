"""Latest-frame data and worker primitives for responsive camera tools."""

from __future__ import annotations

from dataclasses import dataclass, replace
import threading
import time
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    """Latest frame received from one image source."""

    sequence: int
    image: np.ndarray
    captured_at: float
    capture_fps: float
    source: Any


class RateMeter:
    """Measure event rate over one-second-or-longer windows."""

    def __init__(self, update_interval: float = 1.0) -> None:
        """Create an initially empty rate meter."""
        self.update_interval = float(update_interval)
        self._started_at: float | None = None
        self._count = 0
        self.value = 0.0

    def tick(self, now: float | None = None) -> float:
        """Record one event and return the most recently measured rate."""
        timestamp = time.monotonic() if now is None else float(now)
        if self._started_at is None:
            self._started_at = timestamp
        self._count += 1
        elapsed = timestamp - self._started_at
        if elapsed >= self.update_interval:
            self.value = self._count / elapsed
            self._started_at = timestamp
            self._count = 0
        return self.value


class LatestFrameAnalyzer:
    """Analyze newest frames on one worker and discard superseded frames."""

    def __init__(
        self,
        analyzer: Any,
        on_result: Callable[[Any], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Create and start an analysis worker."""
        self._analyzer = analyzer
        self._on_result = on_result
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending: tuple[int, Any] | None = None
        self._stopping = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, sequence: int, image: Any) -> None:
        """Replace any pending work with the newest immutable source frame."""
        with self._condition:
            if self._stopping:
                return
            self._pending = (int(sequence), image)
            self._condition.notify()

    def stop(self, timeout: float = 2.0) -> None:
        """Discard pending work and stop the analysis thread."""
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify()
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        rate = RateMeter()
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                sequence, image = self._pending
                self._pending = None
            try:
                result = self._analyzer.analyze(image, sequence=sequence)
                result = replace(
                    result,
                    analysis_fps=rate.tick(time.monotonic()),
                )
                self._on_result(result)
            except Exception as exc:
                if self._on_error is not None:
                    self._on_error(exc)
