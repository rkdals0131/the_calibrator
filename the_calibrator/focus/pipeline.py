"""Threaded capture and downscaled focus-analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from the_calibrator.charuco.detector import CharucoDetection, CharucoDetector
from the_calibrator.charuco.quality import charuco_quality_metrics
from the_calibrator.focus.metrics import compute_spatial_metrics, fft_high_freq
from the_calibrator.focus.scorer import FocusScore, FocusScorer


@dataclass(frozen=True)
class FocusAnalysisConfig:
    """Controls the bounded-cost focus-analysis path."""

    scale: float = 0.5
    fft_hz: float = 3.0
    detect_hz: float = 8.0
    roi_mode: str = 'full_image'
    roi_fraction: float = 0.75

    def __post_init__(self) -> None:
        """Validate external configuration at construction time."""
        if not 0.25 <= self.scale <= 0.5:
            raise ValueError('focus analysis scale must be between 0.25 and 0.5')
        if not 2.0 <= self.fft_hz <= 4.0:
            raise ValueError('focus FFT rate must be between 2 and 4 Hz')
        if self.detect_hz <= 0.0:
            raise ValueError('ChArUco detection rate must be positive')
        if self.roi_mode not in {'full_image', 'center', 'charuco'}:
            raise ValueError(
                'focus ROI mode must be full_image, center, or charuco'
            )
        if not 0.25 <= self.roi_fraction <= 1.0:
            raise ValueError('focus ROI fraction must be between 0.25 and 1.0')

    @classmethod
    def from_mapping(cls, calibration: dict[str, Any]) -> 'FocusAnalysisConfig':
        """Read optional analysis settings from the focus config section."""
        focus = calibration.get('focus', {})
        analysis = focus.get('analysis', {})
        return cls(
            scale=float(analysis.get('scale', 0.5)),
            fft_hz=float(analysis.get('fft_hz', 3.0)),
            detect_hz=float(analysis.get('detect_hz', 8.0)),
            roi_mode=str(analysis.get('roi_mode', focus.get('roi_mode', 'full_image'))),
            roi_fraction=float(analysis.get('roi_fraction', 0.75)),
        )


@dataclass(frozen=True)
class AnalysisTransform:
    """Maps pixels in a resized analysis image back to the source frame."""

    x: int
    y: int
    width: int
    height: int
    scale_x: float
    scale_y: float


@dataclass(frozen=True)
class FocusAnalysisResult:
    """One completed analysis result ready for a display consumer."""

    sequence: int
    score: FocusScore
    detection: CharucoDetection
    visible: bool
    analysis_size: tuple[int, int]
    source_roi: tuple[int, int, int, int]
    fft_updated: bool
    analysis_fps: float = 0.0


@dataclass(frozen=True)
class CapturedFrame:
    """Latest frame published by one camera capture thread."""

    sequence: int
    image: np.ndarray
    captured_at: float
    capture_fps: float
    negotiated: Any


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


class FocusAnalyzer:
    """Analyze downscaled frames while rate-limiting the FFT metric."""

    def __init__(
        self,
        detector: CharucoDetector,
        expected_corners: int,
        scorer: FocusScorer,
        config: FocusAnalysisConfig | None = None,
    ) -> None:
        """Create one stateful analyzer for one camera."""
        self.detector = detector
        self.expected_corners = int(expected_corners)
        self.scorer = scorer
        self.config = config or FocusAnalysisConfig()
        self._last_fft_at: float | None = None
        self._last_fft = 0.0
        self._last_detection_at: float | None = None
        self._last_detection: CharucoDetection | None = None

    def analyze(
        self,
        image: np.ndarray,
        sequence: int = 0,
        now: float | None = None,
    ) -> FocusAnalysisResult:
        """Analyze one source frame without mutating it."""
        timestamp = time.monotonic() if now is None else float(now)
        analysis_image, transform = prepare_analysis_image(
            image,
            self.config,
            self._last_detection,
        )
        detection_due = (
            self._last_detection_at is None
            or timestamp - self._last_detection_at >= 1.0 / self.config.detect_hz
        )
        if detection_due or self._last_detection is None:
            detection = _map_detection_to_source(
                self.detector.detect(analysis_image), transform
            )
            self._last_detection = detection
            self._last_detection_at = timestamp
        else:
            detection = self._last_detection
        image_metrics = compute_spatial_metrics(analysis_image)
        fft_updated = (
            self._last_fft_at is None
            or timestamp - self._last_fft_at >= 1.0 / self.config.fft_hz
        )
        if fft_updated:
            self._last_fft = fft_high_freq(analysis_image)
            self._last_fft_at = timestamp
        image_metrics['fft_high_freq'] = self._last_fft
        quality = charuco_quality_metrics(detection, self.expected_corners)
        score = self.scorer.score_metrics(image_metrics, quality)
        return FocusAnalysisResult(
            sequence=int(sequence),
            score=score,
            detection=detection,
            visible=detection.visible,
            analysis_size=(analysis_image.shape[1], analysis_image.shape[0]),
            source_roi=(transform.x, transform.y, transform.width, transform.height),
            fft_updated=fft_updated,
        )


def draw_detection(
    image: np.ndarray,
    detection: CharucoDetection | None,
) -> np.ndarray:
    """Render a cached source-coordinate detection on the current frame."""
    output = image.copy()
    if detection is None:
        return output
    if detection.marker_ids is not None:
        cv2.aruco.drawDetectedMarkers(
            output, detection.marker_corners, detection.marker_ids
        )
    if detection.charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(
            output, detection.charuco_corners, detection.charuco_ids
        )
    return output


def prepare_analysis_image(
    image: np.ndarray,
    config: FocusAnalysisConfig,
    previous_detection: CharucoDetection | None = None,
) -> tuple[np.ndarray, AnalysisTransform]:
    """Crop and resize a source image for bounded-cost analysis."""
    height, width = image.shape[:2]
    x, y, roi_width, roi_height = _analysis_roi(
        width, height, config, previous_detection
    )
    roi = image[y:y + roi_height, x:x + roi_width]
    output_width = max(1, int(round(roi_width * config.scale)))
    output_height = max(1, int(round(roi_height * config.scale)))
    resized = cv2.resize(
        roi, (output_width, output_height), interpolation=cv2.INTER_AREA
    )
    transform = AnalysisTransform(
        x=x,
        y=y,
        width=roi_width,
        height=roi_height,
        scale_x=output_width / roi_width,
        scale_y=output_height / roi_height,
    )
    return resized, transform


def _analysis_roi(
    width: int,
    height: int,
    config: FocusAnalysisConfig,
    previous_detection: CharucoDetection | None,
) -> tuple[int, int, int, int]:
    """Choose the source-frame ROI for the next analysis."""
    if config.roi_mode == 'full_image':
        return 0, 0, width, height
    if config.roi_mode == 'charuco' and previous_detection is not None:
        points = _detection_points(previous_detection)
        if points.size:
            minimum_width = width * config.roi_fraction
            minimum_height = height * config.roi_fraction
            point_width = float(np.ptp(points[:, 0])) * 1.4
            point_height = float(np.ptp(points[:, 1])) * 1.4
            roi_width = min(width, max(minimum_width, point_width))
            roi_height = min(height, max(minimum_height, point_height))
            center_x = float(np.mean([points[:, 0].min(), points[:, 0].max()]))
            center_y = float(np.mean([points[:, 1].min(), points[:, 1].max()]))
            return _bounded_roi(
                width, height, center_x, center_y, roi_width, roi_height
            )
        return 0, 0, width, height
    return _bounded_roi(
        width,
        height,
        width / 2.0,
        height / 2.0,
        width * config.roi_fraction,
        height * config.roi_fraction,
    )


def _bounded_roi(
    width: int,
    height: int,
    center_x: float,
    center_y: float,
    roi_width: float,
    roi_height: float,
) -> tuple[int, int, int, int]:
    """Return an integer ROI contained by the source image."""
    bounded_width = max(1, min(width, int(round(roi_width))))
    bounded_height = max(1, min(height, int(round(roi_height))))
    x = int(round(center_x - bounded_width / 2.0))
    y = int(round(center_y - bounded_height / 2.0))
    x = min(max(x, 0), width - bounded_width)
    y = min(max(y, 0), height - bounded_height)
    return x, y, bounded_width, bounded_height


def _detection_points(detection: CharucoDetection) -> np.ndarray:
    """Collect source-frame points from a ChArUco detection."""
    arrays = []
    if detection.marker_corners:
        arrays.extend(np.asarray(corner).reshape(-1, 2) for corner in detection.marker_corners)
    if detection.charuco_corners is not None:
        arrays.append(np.asarray(detection.charuco_corners).reshape(-1, 2))
    if not arrays:
        return np.empty((0, 2), dtype=np.float32)
    return np.concatenate(arrays, axis=0).astype(np.float32, copy=False)


def _map_detection_to_source(
    detection: CharucoDetection,
    transform: AnalysisTransform,
) -> CharucoDetection:
    """Map analysis-image detection coordinates to the source frame."""
    def mapped(points: np.ndarray) -> np.ndarray:
        output = np.asarray(points, dtype=np.float32).copy()
        output[..., 0] = output[..., 0] / transform.scale_x + transform.x
        output[..., 1] = output[..., 1] / transform.scale_y + transform.y
        return output

    return CharucoDetection(
        marker_corners=[mapped(corner) for corner in detection.marker_corners],
        marker_ids=detection.marker_ids,
        charuco_corners=(
            None if detection.charuco_corners is None
            else mapped(detection.charuco_corners)
        ),
        charuco_ids=detection.charuco_ids,
    )


class CameraCaptureWorker:
    """Continuously capture one camera and retain only its newest frame."""

    def __init__(self, camera_factory: Callable[[], Any]) -> None:
        """Create a stopped capture worker."""
        self._camera_factory = camera_factory
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest: CapturedFrame | None = None
        self._error: str | None = None

    def start(self) -> None:
        """Start capture on a dedicated daemon thread."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def latest(self, after_sequence: int = -1) -> CapturedFrame | None:
        """Return the newest frame when it is newer than the consumer's copy."""
        with self._lock:
            if self._latest is None or self._latest.sequence <= after_sequence:
                return None
            return self._latest

    @property
    def error(self) -> str | None:
        """Return the most recent capture error."""
        with self._lock:
            return self._error

    @property
    def finished(self) -> bool:
        """Return whether the capture loop has exited."""
        return self._finished.is_set()

    def stop(self, timeout: float = 2.0) -> None:
        """Request capture shutdown and wait briefly for the read loop."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        camera = None
        sequence = 0
        rate = RateMeter()
        try:
            camera = self._camera_factory()
            while not self._stop.is_set():
                image = camera.read()
                now = time.monotonic()
                if image is None:
                    with self._lock:
                        self._error = 'read failed'
                    self._stop.wait(0.01)
                    continue
                sequence += 1
                captured = CapturedFrame(
                    sequence=sequence,
                    image=image,
                    captured_at=now,
                    capture_fps=rate.tick(now),
                    negotiated=camera.negotiated,
                )
                with self._lock:
                    self._latest = captured
                    self._error = None
        except Exception as exc:  # camera adapter is an external runtime boundary
            with self._lock:
                self._error = str(exc)
        finally:
            if camera is not None:
                camera.release()
            self._finished.set()


class LatestFrameAnalyzer:
    """Analyze newest frames on one worker and discard superseded frames."""

    def __init__(
        self,
        analyzer: FocusAnalyzer,
        on_result: Callable[[FocusAnalysisResult], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Create and start an analysis worker."""
        self._analyzer = analyzer
        self._on_result = on_result
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending: tuple[int, np.ndarray] | None = None
        self._stopping = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, sequence: int, image: np.ndarray) -> None:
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
