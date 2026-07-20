"""Image-only focus metrics used during manual lens tuning."""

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


def tenengrad(image: np.ndarray) -> float:
    """Return Sobel gradient energy."""
    gray = to_gray(image)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def brenner(image: np.ndarray) -> float:
    """Return the Brenner focus gradient."""
    gray = to_gray(image).astype(np.float64)
    if gray.shape[1] < 3:
        return 0.0
    diff = gray[:, 2:] - gray[:, :-2]
    return float(np.mean(diff * diff))


def fft_high_freq(image: np.ndarray, radius_ratio: float = 0.08) -> float:
    """Return high-frequency FFT energy outside a low-frequency center mask."""
    gray = to_gray(image).astype(np.float64)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(spectrum)
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    radius = min(h, w) * radius_ratio
    mask = (yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2 > radius ** 2
    return float(np.mean(np.log1p(magnitude[mask])))


def compute_spatial_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute the inexpensive spatial-domain focus metrics."""
    return {
        'laplacian_var': laplacian_variance(image),
        'tenengrad': tenengrad(image),
        'brenner': brenner(image),
    }


def compute_image_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute all image-only focus metrics."""
    return {
        **compute_spatial_metrics(image),
        'fft_high_freq': fft_high_freq(image),
    }
