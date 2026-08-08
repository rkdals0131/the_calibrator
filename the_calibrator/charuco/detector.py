"""ChArUco marker and corner detection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from the_calibrator.calibration.image_quality import to_gray


@dataclass(frozen=True)
class CharucoDetection:
    """Detected ChArUco marker and interpolated corner data."""

    marker_corners: list[np.ndarray]
    marker_ids: np.ndarray | None
    charuco_corners: np.ndarray | None
    charuco_ids: np.ndarray | None

    @property
    def visible(self) -> bool:
        """Return true when at least one ChArUco corner is available."""
        return self.charuco_ids is not None and len(self.charuco_ids) > 0


class CharucoDetector:
    """Detect markers and interpolate ChArUco corners."""

    def __init__(self, board: object) -> None:
        """Create the detector."""
        self.board = board
        self.dictionary = board.getDictionary()
        self.parameters = cv2.aruco.DetectorParameters()
        self._detector = None
        self._charuco_detector = None
        if hasattr(cv2.aruco, 'CharucoDetector'):
            self._charuco_detector = cv2.aruco.CharucoDetector(board)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self._detector = cv2.aruco.ArucoDetector(self.dictionary,
                                                     self.parameters)

    def detect(self, image_bgr: np.ndarray) -> CharucoDetection:
        """Detect ChArUco features in an OpenCV BGR image."""
        gray = to_gray(image_bgr)
        if self._charuco_detector is not None:
            charuco_corners, charuco_ids, marker_corners, marker_ids = (
                self._charuco_detector.detectBoard(gray)
            )
            return CharucoDetection(marker_corners=marker_corners,
                                    marker_ids=marker_ids,
                                    charuco_corners=charuco_corners,
                                    charuco_ids=charuco_ids)
        if self._detector is not None:
            marker_corners, marker_ids, _ = self._detector.detectMarkers(gray)
        else:
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
                gray, self.dictionary, parameters=self.parameters
            )
        charuco_corners = None
        charuco_ids = None
        if marker_ids is not None and len(marker_ids) > 0:
            _count, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners, marker_ids, gray, self.board
            )
        return CharucoDetection(marker_corners=marker_corners,
                                marker_ids=marker_ids,
                                charuco_corners=charuco_corners,
                                charuco_ids=charuco_ids)

    def draw(self, image_bgr: np.ndarray, detection: CharucoDetection) -> np.ndarray:
        """Draw detected markers and corners on a copy of the image."""
        output = image_bgr.copy()
        if detection.marker_ids is not None:
            cv2.aruco.drawDetectedMarkers(output, detection.marker_corners,
                                          detection.marker_ids)
        if detection.charuco_ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(
                output, detection.charuco_corners, detection.charuco_ids
            )
        return output
