"""Small image helpers shared by calibration target detection and gates."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image to grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def laplacian_variance(image: np.ndarray) -> float:
    """Return variance of the Laplacian; higher means sharper edges."""
    gray = to_gray(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
