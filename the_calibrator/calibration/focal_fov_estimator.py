"""Approximate focal length and FOV helper for manual lens setup."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees, hypot, tan


@dataclass(frozen=True)
class FovEstimate:
    """Approximate focal and field-of-view values."""

    fx_px: float
    fy_px: float
    f_avg_px: float
    hfov_deg: float
    vfov_deg: float
    dfov_deg: float
    status: str


def fov_from_focal(width_px: int, height_px: int, fx_px: float,
                   fy_px: float, status: str = 'LIVE_CHARUCO') -> FovEstimate:
    """Convert focal length in pixels to horizontal, vertical, diagonal FOV."""
    f_avg = (float(fx_px) + float(fy_px)) / 2.0
    diagonal = hypot(float(width_px), float(height_px))
    return FovEstimate(
        fx_px=float(fx_px),
        fy_px=float(fy_px),
        f_avg_px=f_avg,
        hfov_deg=degrees(2.0 * atan(float(width_px) / (2.0 * float(fx_px)))),
        vfov_deg=degrees(2.0 * atan(float(height_px) / (2.0 * float(fy_px)))),
        dfov_deg=degrees(2.0 * atan(diagonal / (2.0 * f_avg))),
        status=status,
    )


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    """Compute focal length in pixels from a horizontal FOV."""
    return float(width_px) / (2.0 * tan(float(hfov_deg) * 3.141592653589793 / 360.0))


def traffic_light_pixels(width_px: int, hfov_deg: float, object_size_m: float,
                         distance_m: float) -> float:
    """Estimate object footprint in image pixels from HFOV and distance."""
    return focal_from_hfov(width_px, hfov_deg) * float(object_size_m) / float(distance_m)
