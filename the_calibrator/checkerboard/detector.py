"""Plain checkerboard detection using OpenCV's sector-based detector."""

from __future__ import annotations

import cv2
import numpy as np

from the_calibrator.calibration.image_quality import to_gray
from the_calibrator.charuco.detector import CharucoDetection
from the_calibrator.checkerboard.board import CheckerboardBoard


class CheckerboardDetector:
    """Detect every internal corner of one configured checkerboard."""

    def __init__(
        self,
        board: CheckerboardBoard,
        high_accuracy: bool = True,
    ) -> None:
        """Store the board and select capture or preview detector flags."""
        self.board = board
        self.pattern_size = board.config.pattern_size
        self.high_accuracy = bool(high_accuracy)

    def detect(self, image_bgr: np.ndarray) -> CharucoDetection:
        """Return detected corners through the shared observation contract."""
        if self.high_accuracy:
            flags = (
                cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_EXHAUSTIVE
                | cv2.CALIB_CB_ACCURACY
            )
            found, corners = cv2.findChessboardCornersSB(
                to_gray(image_bgr), self.pattern_size, flags=flags
            )
        else:
            flags = (
                cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK
            )
            found, corners = cv2.findChessboardCorners(
                to_gray(image_bgr), self.pattern_size, flags=flags
            )
        if not found or corners is None:
            return CharucoDetection([], None, None, None)
        ids = np.arange(len(corners), dtype=np.int32).reshape(-1, 1)
        return CharucoDetection([], None, corners.astype(np.float32), ids)

    def draw(
        self,
        image_bgr: np.ndarray,
        detection: CharucoDetection,
    ) -> np.ndarray:
        """Draw the detected checkerboard corners on a copy of the frame."""
        output = image_bgr.copy()
        if detection.charuco_corners is not None:
            cv2.drawChessboardCorners(
                output,
                self.pattern_size,
                detection.charuco_corners,
                True,
            )
        return output
