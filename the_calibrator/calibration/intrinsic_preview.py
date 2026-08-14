"""Bounded-cost calibration-target preview analysis."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np

from the_calibrator.charuco.detector import CharucoDetection


@dataclass(frozen=True)
class IntrinsicPreviewConfig:
    """Controls preview resolution, analysis rate, and display refresh."""

    scale: float = 0.5
    detect_hz: float = 30.0
    display_hz: float = 30.0

    def __post_init__(self) -> None:
        """Validate operator configuration once when it enters the process."""
        if not 0.1 <= self.scale <= 1.0:
            raise ValueError('intrinsic preview scale must be between 0.1 and 1.0')
        if self.detect_hz <= 0.0:
            raise ValueError('intrinsic preview detection rate must be positive')
        if self.display_hz <= 0.0:
            raise ValueError('intrinsic display rate must be positive')

    @classmethod
    def from_mapping(
        cls, calibration: dict[str, Any]
    ) -> 'IntrinsicPreviewConfig':
        """Read the intrinsic display settings from calibration config."""
        display = calibration.get('intrinsic', {}).get('display', {})
        return cls(
            scale=float(display.get('preview_scale', 0.5)),
            detect_hz=float(display.get('preview_detect_hz', 30.0)),
            display_hz=float(display.get('target_fps', 30.0)),
        )


@dataclass(frozen=True)
class IntrinsicPreviewResult:
    """A source-bound lightweight overlay and target visibility result."""

    sequence: int
    image: np.ndarray
    source_image: np.ndarray
    visible: bool
    corner_count: int
    analysis_size: tuple[int, int]
    processing_ms: float
    captured_at: float = 0.0
    source_fps: float = 0.0
    analysis_fps: float = 0.0


@dataclass(frozen=True)
class IntrinsicPreviewFrame:
    """Source frame metadata carried through the preview worker."""

    image: np.ndarray
    captured_at: float
    source_fps: float


class IntrinsicPreviewAnalyzer:
    """Detect a calibration target on a resized copy of a source frame."""

    def __init__(self, detector, config: IntrinsicPreviewConfig) -> None:
        """Store the worker-owned detector and preview configuration."""
        self.detector = detector
        self.config = config

    def analyze(
        self,
        image: np.ndarray | IntrinsicPreviewFrame,
        sequence: int = 0,
    ) -> IntrinsicPreviewResult:
        """Return a full-frame lightweight overlay without changing input."""
        started_at = time.perf_counter()
        if isinstance(image, IntrinsicPreviewFrame):
            source_image = image.image
            captured_at = image.captured_at
            source_fps = image.source_fps
        else:
            source_image = image
            captured_at = 0.0
            source_fps = 0.0
        height, width = source_image.shape[:2]
        preview_width = max(1, int(round(width * self.config.scale)))
        preview_height = max(1, int(round(height * self.config.scale)))
        preview = cv2.resize(
            source_image,
            (preview_width, preview_height),
            interpolation=cv2.INTER_AREA,
        )
        detection = self.detector.detect(preview)
        source_detection = _scale_detection(
            detection,
            width / preview_width,
            height / preview_height,
        )
        annotated = self.detector.draw(source_image, source_detection)
        corner_count = (
            0 if detection.charuco_ids is None else len(detection.charuco_ids)
        )
        return IntrinsicPreviewResult(
            sequence=int(sequence),
            image=annotated,
            source_image=source_image,
            visible=bool(detection.visible),
            corner_count=int(corner_count),
            analysis_size=(preview_width, preview_height),
            processing_ms=(time.perf_counter() - started_at) * 1000.0,
            captured_at=float(captured_at),
            source_fps=float(source_fps),
        )


def _scale_detection(
    detection: CharucoDetection,
    scale_x: float,
    scale_y: float,
) -> CharucoDetection:
    """Map lightweight detector coordinates to the source image."""
    def scaled(points: np.ndarray) -> np.ndarray:
        output = np.asarray(points, dtype=np.float32).copy()
        output[..., 0] *= scale_x
        output[..., 1] *= scale_y
        return output

    return CharucoDetection(
        marker_corners=[scaled(corner) for corner in detection.marker_corners],
        marker_ids=detection.marker_ids,
        charuco_corners=(
            None if detection.charuco_corners is None
            else scaled(detection.charuco_corners)
        ),
        charuco_ids=detection.charuco_ids,
    )
