"""Tests for focus metric normalization and the live analysis pipeline."""

from dataclasses import dataclass
import threading
import time

import numpy as np
import pytest

from the_calibrator.charuco.detector import CharucoDetection
from the_calibrator.focus.normalizer import RollingPercentileNormalizer
from the_calibrator.focus.pipeline import (
    CameraCaptureWorker,
    FocusAnalysisConfig,
    FocusAnalyzer,
    LatestFrameAnalyzer,
    prepare_analysis_image,
)
from the_calibrator.focus.scorer import FocusScorer
from the_calibrator.tools.live_focus_fov import _analysis_config, _parse_args


def test_rolling_percentile_normalizer_clips_to_unit_interval():
    """Rolling percentile normalization returns values in [0, 1]."""
    normalizer = RollingPercentileNormalizer(window=5)
    values = [normalizer.update({'metric': float(i)})['metric'] for i in range(10)]
    assert all(0.0 <= value <= 1.0 for value in values)
    assert values[-1] == 1.0


def test_focus_scorer_scores_sharper_image_higher_after_history():
    """A high-frequency image should score above a flat image."""
    scorer = FocusScorer(window=10)
    flat = np.full((80, 80, 3), 127, dtype=np.uint8)
    sharp = flat.copy()
    sharp[:, ::2] = 0
    sharp[:, 1::2] = 255
    for _ in range(4):
        scorer.score(flat)
    sharp_score = scorer.score(sharp).score
    flat_score = scorer.score(flat).score
    assert sharp_score > flat_score


def test_focus_scorer_smooths_first_sharp_jump():
    """Gamma and EMA keep a sudden sharp frame from immediately saturating."""
    scorer = FocusScorer(window=10, gamma=1.6, ema_alpha=0.2)
    flat = np.full((80, 80, 3), 127, dtype=np.uint8)
    sharp = flat.copy()
    sharp[:, ::2] = 0
    sharp[:, 1::2] = 255
    for _ in range(4):
        scorer.score(flat)
    score = scorer.score(sharp)
    assert score.fused_score > 0.5
    assert 0.0 < score.score < 0.5


class _FakeDetector:
    """Return deterministic analysis-image coordinates for pipeline tests."""

    def __init__(self, point: tuple[float, float] | None = None):
        self.point = point
        self.shapes = []

    def detect(self, image):
        self.shapes.append(image.shape[:2])
        if self.point is None:
            return CharucoDetection([], None, None, None)
        corner = np.asarray([[[self.point[0], self.point[1]]]], dtype=np.float32)
        return CharucoDetection(
            marker_corners=[corner.copy()],
            marker_ids=np.asarray([[1]], dtype=np.int32),
            charuco_corners=corner.copy(),
            charuco_ids=np.asarray([[1]], dtype=np.int32),
        )


def test_analysis_image_is_center_cropped_and_downscaled():
    """The analysis boundary uses only the configured fraction of source pixels."""
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    config = FocusAnalysisConfig(
        scale=0.25,
        roi_mode='center',
        roi_fraction=0.5,
    )
    analysis, transform = prepare_analysis_image(image, config)
    assert analysis.shape == (12, 25, 3)
    assert (transform.x, transform.y, transform.width, transform.height) == (
        50, 25, 100, 50
    )


def test_analysis_config_rejects_rates_outside_operating_range():
    """FFT cadence remains within the documented configurable 2--4 Hz range."""
    with pytest.raises(ValueError, match='between 2 and 4 Hz'):
        FocusAnalysisConfig(fft_hz=1.0)
    with pytest.raises(ValueError, match='between 2 and 4 Hz'):
        FocusAnalysisConfig(fft_hz=5.0)


def test_live_focus_cli_applies_analysis_rate_and_scale_overrides():
    """The real CLI entrypoint forwards bounded performance controls."""
    args = _parse_args([
        '--analysis-scale', '0.25',
        '--fft-hz', '2.0',
        '--detect-hz', '6.0',
        '--roi-mode', 'center',
        '--roi-fraction', '0.6',
    ])
    config = _analysis_config({'focus': {}}, args)
    assert config == FocusAnalysisConfig(
        scale=0.25,
        fft_hz=2.0,
        detect_hz=6.0,
        roi_mode='center',
        roi_fraction=0.6,
    )


def test_focus_analyzer_rate_limits_fft_and_holds_latest_value(monkeypatch):
    """Spatial metrics run per analysis while FFT refreshes only when due."""
    calls = []

    def fake_fft(image):
        calls.append(image.shape)
        return float(len(calls) * 10)

    monkeypatch.setattr(
        'the_calibrator.focus.pipeline.fft_high_freq', fake_fft
    )
    analyzer = FocusAnalyzer(
        _FakeDetector(),
        expected_corners=60,
        scorer=FocusScorer(window=10),
        config=FocusAnalysisConfig(scale=0.5, fft_hz=4.0),
    )
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    first = analyzer.analyze(image, sequence=1, now=1.0)
    held = analyzer.analyze(image, sequence=2, now=1.20)
    refreshed = analyzer.analyze(image, sequence=3, now=1.25)
    assert first.fft_updated
    assert not held.fft_updated
    assert refreshed.fft_updated
    assert len(calls) == 2
    assert held.score.raw_metrics['fft_high_freq'] == 10.0
    assert refreshed.score.raw_metrics['fft_high_freq'] == 20.0


def test_analysis_detection_coordinates_map_back_to_source_frame(monkeypatch):
    """ROI/downscale detection coordinates retain source-frame identity."""
    monkeypatch.setattr(
        'the_calibrator.focus.pipeline.fft_high_freq', lambda _image: 1.0
    )
    analyzer = FocusAnalyzer(
        _FakeDetector(point=(5.0, 5.0)),
        expected_corners=60,
        scorer=FocusScorer(window=10),
        config=FocusAnalysisConfig(
            scale=0.5,
            roi_mode='center',
            roi_fraction=0.5,
        ),
    )
    result = analyzer.analyze(
        np.zeros((100, 200, 3), dtype=np.uint8), now=1.0
    )
    mapped = result.detection.charuco_corners.reshape(-1, 2)[0]
    np.testing.assert_allclose(mapped, [60.0, 35.0])
    assert result.analysis_size == (50, 25)
    assert result.source_roi == (50, 25, 100, 50)


def test_downscaled_analysis_meets_four_fps_cpu_budget():
    """Downscaled metrics including scheduled FFT keep a conservative budget."""
    analyzer = FocusAnalyzer(
        _FakeDetector(),
        expected_corners=60,
        scorer=FocusScorer(window=10),
        config=FocusAnalysisConfig(scale=0.5, fft_hz=3.0),
    )
    image = np.zeros((1200, 1600, 3), dtype=np.uint8)
    frame_count = 4
    started_at = time.perf_counter()
    for sequence in range(frame_count):
        analyzer.analyze(image, sequence=sequence)
    elapsed = time.perf_counter() - started_at
    assert elapsed < frame_count / 4.0


@dataclass(frozen=True)
class _WorkerResult:
    sequence: int
    analysis_fps: float = 0.0


class _BlockingAnalyzer:

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze(self, _image, sequence=0):
        if sequence == 1:
            self.started.set()
            assert self.release.wait(1.0)
        return _WorkerResult(sequence)


def test_latest_frame_analyzer_discards_superseded_pending_frames():
    """A slow analysis does not build an unbounded stale-frame queue."""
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


def test_camera_capture_lifecycle_stays_on_worker_thread():
    """Camera open/read/release all stay outside the display thread."""
    calls = []

    class FakeCamera:
        negotiated = object()

        def __init__(self):
            calls.append(('open', threading.get_ident()))

        def read(self):
            calls.append(('read', threading.get_ident()))
            time.sleep(0.001)
            return np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            calls.append(('release', threading.get_ident()))

    main_thread = threading.get_ident()
    worker = CameraCaptureWorker(FakeCamera)
    worker.start()
    deadline = time.monotonic() + 1.0
    while worker.latest() is None and time.monotonic() < deadline:
        time.sleep(0.001)
    worker.stop()
    assert worker.latest() is not None
    worker_threads = {thread_id for _name, thread_id in calls}
    assert len(worker_threads) == 1
    assert main_thread not in worker_threads
    assert calls[0][0] == 'open'
    assert calls[-1][0] == 'release'
