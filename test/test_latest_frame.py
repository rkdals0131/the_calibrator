"""Regression tests for the shared newest-frame analysis worker."""

from dataclasses import dataclass
import threading

import numpy as np

from the_calibrator.ros.latest_frame import LatestFrameAnalyzer


@dataclass(frozen=True)
class _WorkerResult:
    sequence: int
    analysis_fps: float = 0.0


class _BlockingAnalyzer:
    """Hold the first analysis while newer submissions replace each other."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze(self, _image, sequence=0):
        if sequence == 1:
            self.started.set()
            assert self.release.wait(1.0)
        return _WorkerResult(sequence)


def test_latest_frame_analyzer_discards_superseded_pending_frames():
    """Slow analysis keeps one pending newest frame instead of a backlog."""
    analyzer = _BlockingAnalyzer()
    completed = []
    done = threading.Event()

    def on_result(result):
        completed.append(result.sequence)
        if len(completed) == 2:
            done.set()

    worker = LatestFrameAnalyzer(analyzer, on_result)
    try:
        worker.submit(1, np.zeros((2, 2), dtype=np.uint8))
        assert analyzer.started.wait(1.0)
        worker.submit(2, np.zeros((2, 2), dtype=np.uint8))
        worker.submit(3, np.zeros((2, 2), dtype=np.uint8))
        analyzer.release.set()
        assert done.wait(1.0)
        assert completed == [1, 3]
    finally:
        analyzer.release.set()
        worker.stop()
