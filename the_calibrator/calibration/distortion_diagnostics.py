"""Physical and image-space diagnostics for plumb-bob distortion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from the_calibrator.calibration.projection import CameraModel


SECTOR_LABELS = (
    'right',
    'lower-right',
    'bottom',
    'lower-left',
    'left',
    'upper-left',
    'top',
    'upper-right',
)


@dataclass(frozen=True)
class SectorCoverage:
    """Directional support measured from actual detected target corners."""

    max_radius_ratio: tuple[float, ...]
    distinct_views: tuple[int, ...]
    required_radius_ratio: float
    min_distinct_views: int
    weakest_sector: int
    ready: bool

    def as_yaml(self) -> dict[str, object]:
        """Return a YAML-safe operator report."""
        return {
            'sector_labels': list(SECTOR_LABELS),
            'max_radius_ratio': list(self.max_radius_ratio),
            'distinct_views': list(self.distinct_views),
            'required_radius_ratio': self.required_radius_ratio,
            'min_distinct_views': self.min_distinct_views,
            'weakest_sector': SECTOR_LABELS[self.weakest_sector],
            'ready': self.ready,
        }


@dataclass(frozen=True)
class DistortionPhysicalAnalysis:
    """Full-frame physical validity of one five-coefficient camera model."""

    valid: bool
    reason: str
    min_det_j: float
    first_fold_radius: float | None
    first_fold_uv: tuple[float, float] | None
    radial_turning_radii: tuple[float, ...]
    first_radial_turn_radius: float | None
    first_radial_turn_pixel_radius: float | None
    fold_contour_uv: tuple[tuple[float, float], ...]

    def as_yaml(self) -> dict[str, object]:
        """Return a YAML-safe physical-gate report."""
        return {
            'valid': self.valid,
            'reason': self.reason,
            'min_det_j': self.min_det_j,
            'first_fold_radius': self.first_fold_radius,
            'first_fold_uv': (
                list(self.first_fold_uv)
                if self.first_fold_uv is not None else None
            ),
            'radial_turning_radii': list(self.radial_turning_radii),
            'first_radial_turn_radius': self.first_radial_turn_radius,
            'first_radial_turn_pixel_radius': (
                self.first_radial_turn_pixel_radius
            ),
            'fold_contour_uv': [list(point) for point in self.fold_contour_uv],
        }


def plumb_bob_coefficients(
    distortion: np.ndarray | Sequence[float],
) -> tuple[float, float, float, float, float]:
    """Return ``k1, k2, p1, p2, k3`` from an OpenCV coefficient array."""
    values = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if len(values) < 4:
        raise ValueError('plumb_bob distortion requires at least 4 coefficients')
    k1, k2, p1, p2 = (float(value) for value in values[:4])
    k3 = float(values[4]) if len(values) >= 5 else 0.0
    return k1, k2, p1, p2, k3


def distort_normalized(
    points_xy: np.ndarray,
    distortion: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Apply the OpenCV five-coefficient plumb-bob mapping."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.empty((0, 2), dtype=np.float64)
    k1, k2, p1, p2, k3 = plumb_bob_coefficients(distortion)
    x_pos = points[:, 0]
    y_pos = points[:, 1]
    radius2 = x_pos * x_pos + y_pos * y_pos
    radial = 1.0 + radius2 * (
        k1 + radius2 * (k2 + radius2 * k3)
    )
    x_distorted = (
        x_pos * radial
        + 2.0 * p1 * x_pos * y_pos
        + p2 * (radius2 + 2.0 * x_pos * x_pos)
    )
    y_distorted = (
        y_pos * radial
        + p1 * (radius2 + 2.0 * y_pos * y_pos)
        + 2.0 * p2 * x_pos * y_pos
    )
    return np.column_stack((x_distorted, y_distorted))


def distortion_jacobian(
    points_xy: np.ndarray,
    distortion: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Return the analytic 2x2 Jacobian at normalized camera points."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.empty((0, 2, 2), dtype=np.float64)
    k1, k2, p1, p2, k3 = plumb_bob_coefficients(distortion)
    x_pos = points[:, 0]
    y_pos = points[:, 1]
    radius2 = x_pos * x_pos + y_pos * y_pos
    radial = 1.0 + radius2 * (
        k1 + radius2 * (k2 + radius2 * k3)
    )
    radial_slope = k1 + 2.0 * k2 * radius2 + 3.0 * k3 * radius2**2
    d_radial_dx = 2.0 * x_pos * radial_slope
    d_radial_dy = 2.0 * y_pos * radial_slope

    jacobian = np.empty((len(points), 2, 2), dtype=np.float64)
    jacobian[:, 0, 0] = (
        radial + x_pos * d_radial_dx + 2.0 * p1 * y_pos
        + 6.0 * p2 * x_pos
    )
    jacobian[:, 0, 1] = (
        x_pos * d_radial_dy + 2.0 * p1 * x_pos + 2.0 * p2 * y_pos
    )
    jacobian[:, 1, 0] = (
        y_pos * d_radial_dx + 2.0 * p1 * x_pos + 2.0 * p2 * y_pos
    )
    jacobian[:, 1, 1] = (
        radial + y_pos * d_radial_dy + 6.0 * p1 * y_pos
        + 2.0 * p2 * x_pos
    )
    return jacobian


def jacobian_determinant(
    points_xy: np.ndarray,
    distortion: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Return the local oriented-area scale of the distortion mapping."""
    jacobian = distortion_jacobian(points_xy, distortion)
    if not len(jacobian):
        return np.empty(0, dtype=np.float64)
    return (
        jacobian[:, 0, 0] * jacobian[:, 1, 1]
        - jacobian[:, 0, 1] * jacobian[:, 1, 0]
    )


def radial_scale(
    radius: np.ndarray | Sequence[float] | float,
    distortion: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Return the radial scale without tangential terms."""
    values = np.asarray(radius, dtype=np.float64)
    k1, k2, _p1, _p2, k3 = plumb_bob_coefficients(distortion)
    radius2 = values * values
    return 1.0 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))


def radial_derivative(
    radius: np.ndarray | Sequence[float] | float,
    distortion: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Return ``d(r * radial_scale) / dr``."""
    values = np.asarray(radius, dtype=np.float64)
    k1, k2, _p1, _p2, k3 = plumb_bob_coefficients(distortion)
    radius2 = values * values
    return 1.0 + radius2 * (
        3.0 * k1 + radius2 * (5.0 * k2 + radius2 * 7.0 * k3)
    )


def radial_turning_radii(
    distortion: np.ndarray | Sequence[float],
) -> tuple[float, ...]:
    """Return positive real radii where the radial branch turns around."""
    k1, k2, _p1, _p2, k3 = plumb_bob_coefficients(distortion)
    coefficients = np.array([7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0])
    coefficients = np.trim_zeros(coefficients, trim='f')
    roots = np.roots(coefficients)
    radii = []
    for root in roots:
        if abs(float(root.imag)) > 1e-9 or float(root.real) <= 0.0:
            continue
        radii.append(math.sqrt(float(root.real)))
    return tuple(sorted(radii))


def normalized_to_pixels(points_xy: np.ndarray, camera: CameraModel) -> np.ndarray:
    """Convert normalized distorted coordinates to image pixels."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    matrix = np.asarray(camera.camera_matrix, dtype=np.float64)
    pixels = np.empty_like(points)
    pixels[:, 0] = points[:, 0] * matrix[0, 0] + matrix[0, 2]
    pixels[:, 1] = points[:, 1] * matrix[1, 1] + matrix[1, 2]
    return pixels


def analyze_full_frame_distortion(
    camera: CameraModel,
    *,
    min_det_j: float = 1.0e-6,
    angular_samples: int = 720,
    radial_samples: int = 4096,
) -> DistortionPhysicalAnalysis:
    """Check whether the central branch covers the raw frame before folding."""
    if camera.distortion_model != 'plumb_bob':
        raise ValueError('Only plumb_bob distortion is supported')
    if camera.width <= 0 or camera.height <= 0:
        raise ValueError('Camera image dimensions must be positive')
    matrix = np.asarray(camera.camera_matrix, dtype=np.float64)
    fx = float(matrix[0, 0])
    fy = float(matrix[1, 1])
    cx = float(matrix[0, 2])
    cy = float(matrix[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError('Camera focal lengths must be positive')

    corner_xy = np.array([
        [(u_pos - cx) / fx, (v_pos - cy) / fy]
        for u_pos in (0.0, float(camera.width - 1))
        for v_pos in (0.0, float(camera.height - 1))
    ])
    corner_radius = float(np.linalg.norm(corner_xy, axis=1).max())
    maximum_radius = max(2.0, 3.0 * corner_radius)
    radii = np.linspace(0.0, maximum_radius, max(256, radial_samples))
    angles = np.linspace(
        0.0, 2.0 * math.pi, max(32, angular_samples), endpoint=False
    )

    global_min_det = float('inf')
    first_fold_radius: float | None = None
    first_fold_uv: tuple[float, float] | None = None
    contour = []
    uncovered_direction = False
    for angle in angles:
        direction = np.array([math.cos(angle), math.sin(angle)])
        points = radii[:, None] * direction[None, :]
        distorted = distort_normalized(points, camera.distortion)
        pixels = normalized_to_pixels(distorted, camera)
        determinants = jacobian_determinant(points, camera.distortion)
        finite = np.isfinite(pixels).all(axis=1) & np.isfinite(determinants)
        inside = (
            finite
            & (pixels[:, 0] >= 0.0)
            & (pixels[:, 0] <= float(camera.width - 1))
            & (pixels[:, 1] >= 0.0)
            & (pixels[:, 1] <= float(camera.height - 1))
        )
        outside_indices = np.flatnonzero(~inside)
        exit_index = (
            int(outside_indices[0]) if len(outside_indices) else len(radii)
        )
        fold_indices = np.flatnonzero((determinants <= min_det_j) | ~finite)
        fold_index = int(fold_indices[0]) if len(fold_indices) else len(radii)
        central_end = min(exit_index, fold_index)
        if central_end > 0:
            global_min_det = min(
                global_min_det,
                float(np.min(determinants[:central_end])),
            )
        if fold_index < len(radii):
            fold_r = float(radii[fold_index])
            fold_pixel = pixels[fold_index]
            contour.append((float(fold_pixel[0]), float(fold_pixel[1])))
            if fold_index <= exit_index:
                if first_fold_radius is None or fold_r < first_fold_radius:
                    first_fold_radius = fold_r
                    first_fold_uv = (
                        float(fold_pixel[0]), float(fold_pixel[1])
                    )
        if exit_index >= len(radii) or fold_index <= exit_index:
            uncovered_direction = True

    turning = radial_turning_radii(camera.distortion)
    first_turn = turning[0] if turning else None
    first_turn_pixel = None
    if first_turn is not None:
        mapped_radius = first_turn * float(
            radial_scale(first_turn, camera.distortion)
        )
        first_turn_pixel = mapped_radius * math.sqrt(fx * fy)

    if not math.isfinite(global_min_det):
        global_min_det = float('-inf')
    radial_monotonic = not turning
    valid = (
        radial_monotonic
        and not uncovered_direction
        and global_min_det > min_det_j
    )
    if not radial_monotonic:
        reason = 'radial distortion reverses for a front-facing camera ray'
    elif valid:
        reason = 'central distortion branch covers the complete raw frame'
    elif first_fold_radius is not None:
        reason = 'distortion mapping folds before covering the complete raw frame'
    else:
        reason = 'central distortion branch does not cover the complete raw frame'
    return DistortionPhysicalAnalysis(
        valid=valid,
        reason=reason,
        min_det_j=global_min_det,
        first_fold_radius=first_fold_radius,
        first_fold_uv=first_fold_uv,
        radial_turning_radii=turning,
        first_radial_turn_radius=first_turn,
        first_radial_turn_pixel_radius=first_turn_pixel,
        fold_contour_uv=tuple(contour),
    )


def boundary_normalized_points(
    points_uv: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return rectangle-boundary radius ratios and one of eight sectors."""
    points = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
    width, height = (int(image_size[0]), int(image_size[1]))
    if width <= 1 or height <= 1:
        raise ValueError('Image dimensions must be greater than one pixel')
    center = np.array([(width - 1) * 0.5, (height - 1) * 0.5])
    delta = points - center
    scales = np.full(len(points), np.inf, dtype=np.float64)
    for axis, maximum in ((0, width - 1), (1, height - 1)):
        positive = delta[:, axis] > 0.0
        negative = delta[:, axis] < 0.0
        scales[positive] = np.minimum(
            scales[positive],
            (float(maximum) - center[axis]) / delta[positive, axis],
        )
        scales[negative] = np.minimum(
            scales[negative],
            (0.0 - center[axis]) / delta[negative, axis],
        )
    ratios = np.zeros(len(points), dtype=np.float64)
    finite = np.isfinite(scales) & (scales > 0.0)
    ratios[finite] = 1.0 / scales[finite]
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    sectors = np.floor((angles + math.pi / 8.0) / (math.pi / 4.0))
    return ratios, np.mod(sectors.astype(np.int32), 8)


def directional_corner_coverage(
    observations: Sequence[np.ndarray],
    image_size: tuple[int, int],
    *,
    required_radius_ratio: float = 0.90,
    min_distinct_views: int = 2,
) -> SectorCoverage:
    """Summarize actual outer-field support independently per direction."""
    maxima = np.zeros(8, dtype=np.float64)
    view_counts = np.zeros(8, dtype=np.int32)
    for corners in observations:
        points = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        ratios, sectors = boundary_normalized_points(points, image_size)
        for sector in range(8):
            selected = ratios[sectors == sector]
            if not len(selected):
                continue
            maximum = float(np.max(selected))
            maxima[sector] = max(maxima[sector], maximum)
            if maximum >= required_radius_ratio:
                view_counts[sector] += 1
    radius_progress = maxima / max(required_radius_ratio, 1.0e-12)
    view_progress = view_counts / max(min_distinct_views, 1)
    weakest = int(np.argmin(np.minimum(radius_progress, view_progress)))
    ready = bool(
        np.all(maxima >= required_radius_ratio)
        and np.all(view_counts >= min_distinct_views)
    )
    return SectorCoverage(
        max_radius_ratio=tuple(float(value) for value in maxima),
        distinct_views=tuple(int(value) for value in view_counts),
        required_radius_ratio=float(required_radius_ratio),
        min_distinct_views=int(min_distinct_views),
        weakest_sector=weakest,
        ready=ready,
    )
