"""
Kalibr-style calibration quality statistics and debug visualizations.

Every renderer draws with OpenCV primitives only, so this module stays
importable in the ROS-free CI environment (numpy + opencv-headless).
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from the_calibrator.calibration.distortion_diagnostics import (
    distort_normalized,
    jacobian_determinant,
    normalized_to_pixels,
    radial_derivative,
    radial_scale,
    SECTOR_LABELS,
)
from the_calibrator.calibration.projection import CameraModel
from the_calibrator.charuco.board import board_corners


DEBUG_DIR = 'debug'

_BACKGROUND_BGR = (24, 24, 24)
_GRID_BGR = (70, 70, 70)
_TEXT_BGR = (235, 235, 235)
_OK_BGR = (90, 200, 90)
_FLAG_BGR = (0, 165, 255)
_FAIL_BGR = (60, 60, 230)
_RMS_BGR = (0, 200, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class ReprojectionStats:
    """Aggregate reprojection error statistics across calibration views."""

    mean_px: float
    median_px: float
    p95_px: float
    max_px: float
    view_count: int

    def as_yaml(self) -> dict[str, object]:
        """Return a plain-scalar mapping for YAML serialization."""
        return {
            'mean_px': float(self.mean_px),
            'median_px': float(self.median_px),
            'p95_px': float(self.p95_px),
            'max_px': float(self.max_px),
            'view_count': int(self.view_count),
        }


def reprojection_stats(
    per_view_errors_px: Iterable[float],
) -> ReprojectionStats | None:
    """Summarize finite per-view errors, or None when no view has one."""
    values = np.asarray(
        [float(value) for value in per_view_errors_px], dtype=np.float64
    )
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return ReprojectionStats(
        mean_px=float(values.mean()),
        median_px=float(np.median(values)),
        p95_px=float(np.percentile(values, 95.0)),
        max_px=float(values.max()),
        view_count=int(values.size),
    )


def intrinsic_std_summary(
    camera_matrix: np.ndarray,
    std_deviations: Sequence[float],
) -> dict[str, dict[str, float]]:
    """
    Report fx/fy/cx/cy estimates with absolute and relative uncertainty.

    OpenCV extended calibration orders intrinsic standard deviations as
    fx, fy, cx, cy followed by the distortion coefficients.
    """
    stds = np.asarray(std_deviations, dtype=np.float64).reshape(-1)
    if stds.size < 4:
        return {}
    matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    values = {
        'fx': float(matrix[0, 0]),
        'fy': float(matrix[1, 1]),
        'cx': float(matrix[0, 2]),
        'cy': float(matrix[1, 2]),
    }
    summary: dict[str, dict[str, float]] = {}
    for index, (name, value) in enumerate(values.items()):
        std = float(stds[index])
        relative = abs(std / value) * 100.0 if value else 0.0
        summary[name] = {
            'value_px': value,
            'std_px': std,
            'rel_pct': relative,
        }
    return summary


def per_view_residuals(
    all_charuco_corners: Sequence[np.ndarray],
    all_charuco_ids: Sequence[np.ndarray],
    board: object,
    camera: CameraModel,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recompute signed per-corner residuals for every solvable view.

    Returns an (N, 2) array of observed-minus-projected pixel residuals and
    an (N,) array mapping each residual to its source view index.
    """
    board_points = np.asarray(board_corners(board), dtype=np.float64)
    residuals: list[np.ndarray] = []
    view_indices: list[np.ndarray] = []
    for view, (corners, ids) in enumerate(
        zip(all_charuco_corners, all_charuco_ids)
    ):
        if corners is None or ids is None:
            continue
        flat_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        image = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        valid = (flat_ids >= 0) & (flat_ids < len(board_points))
        if int(valid.sum()) < 4:
            continue
        object_points = board_points[flat_ids[valid]]
        image_points = image[valid]
        try:
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera.camera_matrix,
                camera.distortion,
            )
        except cv2.error:
            continue
        if not ok:
            continue
        projected, _jacobian = cv2.projectPoints(
            object_points,
            rvec,
            tvec,
            camera.camera_matrix,
            camera.distortion,
        )
        residuals.append(image_points - projected.reshape(-1, 2))
        view_indices.append(
            np.full(len(image_points), view, dtype=np.int32)
        )
    if not residuals:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros(0, dtype=np.int32),
        )
    return np.concatenate(residuals), np.concatenate(view_indices)


def _rainbow_bgr(index: int, total: int) -> tuple[int, int, int]:
    """Return a vivid BGR color for one indexed series."""
    hue = float(index) / float(max(total, 1))
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def _encode_png(image: np.ndarray) -> bytes:
    """PNG-encode one BGR image or raise a clear error."""
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError('Failed to PNG-encode a debug image')
    return encoded.tobytes()


def _put_text(image: np.ndarray, text: str, origin: tuple[int, int],
              color: tuple[int, int, int] = _TEXT_BGR,
              scale: float = 0.45) -> None:
    """Draw one anti-aliased single-line label."""
    cv2.putText(image, text, origin, _FONT, scale, color, 1,
                lineType=cv2.LINE_AA)


def render_residual_scatter(
    residuals: np.ndarray,
    view_indices: np.ndarray,
    rms_px: float,
    size: tuple[int, int] = (640, 640),
) -> np.ndarray:
    """Render an axis-centered residual scatter with an RMS radius circle."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    center = (width // 2, height // 2)
    points = np.asarray(residuals, dtype=np.float64).reshape(-1, 2)
    views = np.asarray(view_indices, dtype=np.int64).reshape(-1)
    finite_rms = (
        float(rms_px)
        if np.isfinite(rms_px) and float(rms_px) > 0.0
        else 0.5
    )
    limit = max(3.0 * finite_rms, 0.5)
    if len(points):
        limit = max(limit, float(np.abs(points).max()) * 1.1)
    scale = (min(width, height) / 2.0 - 40.0) / limit
    cv2.line(canvas, (center[0], 20), (center[0], height - 20),
             _GRID_BGR, 1)
    cv2.line(canvas, (20, center[1]), (width - 20, center[1]),
             _GRID_BGR, 1)
    cv2.circle(canvas, center, max(int(round(finite_rms * scale)), 1),
               _RMS_BGR, 1, lineType=cv2.LINE_AA)
    total_views = int(views.max()) + 1 if len(views) else 1
    for (du, dv), view in zip(points, views):
        color = _rainbow_bgr(int(view), total_views)
        cv2.circle(
            canvas,
            (
                int(round(center[0] + du * scale)),
                int(round(center[1] + dv * scale)),
            ),
            2,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )
    _put_text(canvas,
              f'reprojection residuals: {len(points)} corners, '
              f'{total_views} views',
              (12, 22))
    _put_text(canvas,
              f'rms {finite_rms:.3f}px (circle)  axis range '
              f'+-{limit:.2f}px',
              (12, 42), color=_RMS_BGR)
    return canvas


def render_error_chart(
    errors_px: Sequence[float],
    *,
    flagged_indices: Sequence[int] = (),
    threshold_px: float | None = None,
    threshold_label: str = 'gate',
    title: str = 'per-view reprojection error (px)',
    size: tuple[int, int] = (800, 400),
) -> np.ndarray:
    """Render one bar chart of per-item pixel errors with a gate line."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    values = [float(value) for value in errors_px]
    flagged = {int(index) for index in flagged_indices}
    left, top, bottom = 52, 34, height - 30
    finite = [value for value in values if np.isfinite(value)]
    y_top = max(finite, default=0.0) * 1.15
    if threshold_px is not None:
        y_top = max(y_top, float(threshold_px) * 1.25)
    y_top = max(y_top, 0.5)

    def y_pixel(value: float) -> int:
        ratio = np.clip(value / y_top, 0.0, 1.0)
        return int(round(bottom - ratio * (bottom - top)))

    cv2.line(canvas, (left, top), (left, bottom), _GRID_BGR, 1)
    cv2.line(canvas, (left, bottom), (width - 12, bottom), _GRID_BGR, 1)
    _put_text(canvas, f'{y_top:.2f}', (6, top + 6))
    _put_text(canvas, '0', (6, bottom + 4))
    slot = max((width - 12 - left) / max(len(values), 1), 3.0)
    bar_width = max(int(slot * 0.7), 2)
    for index, value in enumerate(values):
        x_start = int(round(left + 4 + index * slot))
        if not np.isfinite(value):
            _put_text(canvas, 'x', (x_start, bottom - 4),
                      color=_GRID_BGR)
            continue
        if index in flagged:
            color = _FLAG_BGR
        elif threshold_px is not None and value > float(threshold_px):
            color = _FAIL_BGR
        else:
            color = _OK_BGR
        cv2.rectangle(
            canvas,
            (x_start, y_pixel(value)),
            (x_start + bar_width, bottom - 1),
            color,
            -1,
        )
    if threshold_px is not None:
        gate_y = y_pixel(float(threshold_px))
        for x_start in range(left, width - 12, 12):
            cv2.line(canvas, (x_start, gate_y),
                     (min(x_start + 6, width - 12), gate_y), _FAIL_BGR, 1)
        _put_text(canvas,
                  f'{threshold_label} {float(threshold_px):.2f}px',
                  (width - 190, gate_y - 6), color=_FAIL_BGR)
    _put_text(canvas, title, (left, 20))
    return canvas


def render_coverage_heatmap_image(
    heatmap: dict[str, Any],
    size: tuple[int, int] = (640, 480),
) -> np.ndarray:
    """Render the image-space corner coverage grid with per-cell counts."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    counts = np.asarray(heatmap['counts'], dtype=np.int64)
    rows, cols = counts.shape
    left, top = 16, 40
    cell_width = (width - 2 * left) // cols
    cell_height = (height - top - 16) // rows
    maximum = max(int(counts.max()), 1)
    for row in range(rows):
        for col in range(cols):
            value = int(counts[row, col])
            strength = value / maximum
            fill = (
                (30, int(70 + 185 * strength),
                 int(20 + 80 * (1.0 - strength)))
                if value
                else (45, 45, 45)
            )
            top_left = (left + col * cell_width, top + row * cell_height)
            bottom_right = (
                top_left[0] + cell_width - 2,
                top_left[1] + cell_height - 2,
            )
            cv2.rectangle(canvas, top_left, bottom_right, fill, -1)
            cv2.rectangle(canvas, top_left, bottom_right,
                          (150, 150, 150), 1)
            _put_text(
                canvas,
                str(value),
                (top_left[0] + 6, top_left[1] + cell_height // 2 + 4),
            )
    filled = float(np.count_nonzero(counts) / max(counts.size, 1))
    _put_text(
        canvas,
        f'corner coverage: {filled * 100.0:.0f}% of {cols}x{rows} cells '
        f'({heatmap.get("image_width", "?")}x'
        f'{heatmap.get("image_height", "?")} px)',
        (left, 24),
        scale=0.5,
    )
    return canvas


def correspondence_residual_heatmap(
    correspondences: Sequence[Any],
    residuals_px: Sequence[float],
    image_size: tuple[int, int],
    grid_shape: tuple[int, int] = (8, 6),
) -> dict[str, Any]:
    """Summarize correspondence coverage and residuals by image-space cell."""
    if len(correspondences) != len(residuals_px):
        raise ValueError('Correspondence/residual count mismatch')
    width, height = (int(image_size[0]), int(image_size[1]))
    cols, rows = (int(grid_shape[0]), int(grid_shape[1]))
    if width <= 0 or height <= 0 or cols <= 0 or rows <= 0:
        raise ValueError('Image and heatmap grid dimensions must be positive')
    cell_values: list[list[list[float]]] = [
        [[] for _col in range(cols)] for _row in range(rows)
    ]
    for item, residual in zip(correspondences, residuals_px):
        u, v = (float(item.image_uv[0]), float(item.image_uv[1]))
        col = min(max(int(u / width * cols), 0), cols - 1)
        row = min(max(int(v / height * rows), 0), rows - 1)
        cell_values[row][col].append(float(residual))

    counts = []
    means = []
    for row in cell_values:
        count_row = []
        mean_row = []
        for values in row:
            count_row.append(len(values))
            mean_row.append(float(np.mean(values)) if values else None)
        counts.append(count_row)
        means.append(mean_row)
    return {
        'image_width': width,
        'image_height': height,
        'grid_cols': cols,
        'grid_rows': rows,
        'counts': counts,
        'mean_residual_px': means,
    }


def render_correspondence_residual_heatmap(
    heatmap: dict[str, Any],
    size: tuple[int, int] = (800, 600),
) -> np.ndarray:
    """Render per-cell sample count and mean residual; blank cells are unverified."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    counts = np.asarray(heatmap['counts'], dtype=np.int64)
    means = np.asarray(heatmap['mean_residual_px'], dtype=object)
    rows, cols = counts.shape
    left, top, bottom_margin = 16, 58, 18
    cell_width = (width - 2 * left) // cols
    cell_height = (height - top - bottom_margin) // rows
    finite_means = [
        float(value) for value in means.flat if value is not None
    ]
    error_scale = max(finite_means, default=1.0)
    for row in range(rows):
        for col in range(cols):
            count = int(counts[row, col])
            mean = means[row, col]
            top_left = (left + col * cell_width, top + row * cell_height)
            bottom_right = (
                top_left[0] + cell_width - 2,
                top_left[1] + cell_height - 2,
            )
            if mean is None:
                fill = (45, 45, 45)
            else:
                ratio = float(np.clip(float(mean) / error_scale, 0.0, 1.0))
                fill = (
                    35,
                    int(180 * (1.0 - ratio) + 45),
                    int(180 * ratio + 45),
                )
            cv2.rectangle(canvas, top_left, bottom_right, fill, -1)
            cv2.rectangle(canvas, top_left, bottom_right, (150, 150, 150), 1)
            if mean is None:
                _put_text(
                    canvas, 'unverified',
                    (top_left[0] + 5, top_left[1] + cell_height // 2 + 4),
                    color=(190, 190, 190), scale=0.38,
                )
            else:
                _put_text(
                    canvas, f'n={count}',
                    (top_left[0] + 5, top_left[1] + cell_height // 2 - 5),
                    scale=0.4,
                )
                _put_text(
                    canvas, f'mean={float(mean):.1f}px',
                    (top_left[0] + 5, top_left[1] + cell_height // 2 + 14),
                    scale=0.36,
                )
    filled = float(np.count_nonzero(counts) / max(counts.size, 1))
    _put_text(
        canvas,
        f'correspondence coverage {filled:.0%} | '
        f'{cols}x{rows} cells | gray = unverified',
        (left, 24), scale=0.5,
    )
    _put_text(
        canvas,
        'cell color: green = lower mean residual, red = higher mean residual',
        (left, 44), scale=0.45,
    )
    return canvas


def render_undistort_preview(
    frame_bgr: np.ndarray,
    camera: CameraModel,
) -> np.ndarray:
    """Return the labeled original and undistorted frames side by side."""
    undistorted = cv2.undistort(
        frame_bgr,
        camera.camera_matrix,
        camera.distortion,
    )
    original = frame_bgr.copy()
    cv2.putText(original, 'original', (12, 28), _FONT, 0.7,
                (0, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(undistorted, 'undistorted', (12, 28), _FONT, 0.7,
                (0, 255, 0), 2, lineType=cv2.LINE_AA)
    return np.hstack((original, undistorted))


def render_radial_diagnostics(
    camera: CameraModel,
    physical: Any,
    size: tuple[int, int] = (800, 600),
) -> np.ndarray:
    """Render radial mapping and derivative with the first turning point."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    first_turn = physical.first_radial_turn_radius
    matrix = np.asarray(camera.camera_matrix, dtype=np.float64)
    corner_radius = max(
        np.hypot(
            (u_pos - matrix[0, 2]) / matrix[0, 0],
            (v_pos - matrix[1, 2]) / matrix[1, 1],
        )
        for u_pos in (0.0, float(camera.width - 1))
        for v_pos in (0.0, float(camera.height - 1))
    )
    radius_max = max(corner_radius * 1.35, (first_turn or 0.0) * 1.25, 1.0)
    radii = np.linspace(0.0, radius_max, 600)
    mapped = radii * radial_scale(radii, camera.distortion)
    derivative = radial_derivative(radii, camera.distortion)
    left, right = 64, width - 24
    top_a, bottom_a = 52, height // 2 - 22
    top_b, bottom_b = height // 2 + 42, height - 42

    def draw_curve(values, top, bottom, color, zero_value=None):
        finite = np.isfinite(values)
        usable = values[finite]
        if not len(usable):
            return
        low = float(min(np.min(usable), zero_value or np.min(usable)))
        high = float(max(np.max(usable), zero_value or np.max(usable)))
        if high - low < 1.0e-12:
            high = low + 1.0
        x_pos = left + radii / radius_max * (right - left)
        y_pos = bottom - (values - low) / (high - low) * (bottom - top)
        points = np.column_stack((x_pos, y_pos)).astype(np.int32)
        cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
        if zero_value is not None and low <= zero_value <= high:
            zero_y = int(round(
                bottom - (zero_value - low) / (high - low) * (bottom - top)
            ))
            cv2.line(canvas, (left, zero_y), (right, zero_y), _GRID_BGR, 1)

    draw_curve(mapped, top_a, bottom_a, (255, 200, 40))
    draw_curve(derivative, top_b, bottom_b, (80, 220, 120), zero_value=0.0)
    for top, bottom in ((top_a, bottom_a), (top_b, bottom_b)):
        cv2.rectangle(canvas, (left, top), (right, bottom), _GRID_BGR, 1)
    if first_turn is not None and first_turn <= radius_max:
        x_pos = int(round(left + first_turn / radius_max * (right - left)))
        cv2.line(canvas, (x_pos, top_a), (x_pos, bottom_b), _FAIL_BGR, 2)
        _put_text(
            canvas,
            f'first turn r={first_turn:.4f}, '
            f'{physical.first_radial_turn_pixel_radius:.1f}px',
            (min(x_pos + 6, width - 300), top_a + 20),
            color=_FAIL_BGR,
        )
    _put_text(canvas, 'radial mapping r -> rd', (left, 28), scale=0.55)
    _put_text(
        canvas, 'radial derivative drd/dr', (left, height // 2 + 18),
        scale=0.55,
    )
    _put_text(
        canvas,
        f'physical gate: {"PASS" if physical.valid else "FAIL"} | '
        f'{physical.reason}',
        (left, height - 14),
        color=_OK_BGR if physical.valid else _FAIL_BGR,
    )
    return canvas


def render_distortion_grid(
    camera: CameraModel,
    physical: Any,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render a warped normalized grid and the detected fold contour."""
    output_size = size or (camera.width, camera.height)
    width, height = output_size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    matrix = np.asarray(camera.camera_matrix, dtype=np.float64).copy()
    matrix[0] *= width / float(camera.width)
    matrix[1] *= height / float(camera.height)
    display_camera = CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=camera.distortion,
    )
    limit = max(1.25, (physical.first_radial_turn_radius or 0.0) * 1.18)
    axis_values = np.linspace(-limit, limit, 19)
    sweep = np.linspace(-limit, limit, 500)
    for fixed in axis_values:
        for points in (
            np.column_stack((np.full_like(sweep, fixed), sweep)),
            np.column_stack((sweep, np.full_like(sweep, fixed))),
        ):
            pixels = normalized_to_pixels(
                distort_normalized(points, camera.distortion), display_camera
            )
            segments = np.round(pixels).astype(np.int32)
            cv2.polylines(canvas, [segments], False, _GRID_BGR, 1, cv2.LINE_AA)
    if physical.fold_contour_uv:
        scale = np.array([
            width / float(camera.width), height / float(camera.height)
        ])
        contour = np.asarray(physical.fold_contour_uv) * scale
        inside = (
            (contour[:, 0] >= 0) & (contour[:, 0] < width)
            & (contour[:, 1] >= 0) & (contour[:, 1] < height)
        )
        for point in contour[inside]:
            cv2.circle(
                canvas, tuple(np.round(point).astype(int)), 2, _FAIL_BGR, -1
            )
    _put_text(
        canvas,
        'warped normalized grid | red = det(J) collapse contour',
        (14, 25),
        color=_TEXT_BGR,
        scale=0.5,
    )
    return canvas


def render_jacobian_heatmap(
    camera: CameraModel,
    physical: Any,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Map determinant samples into the raw image domain."""
    output_size = size or (camera.width, camera.height)
    width, height = output_size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    matrix = np.asarray(camera.camera_matrix, dtype=np.float64).copy()
    matrix[0] *= width / float(camera.width)
    matrix[1] *= height / float(camera.height)
    display_camera = CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=camera.distortion,
    )
    limit = max(1.35, (physical.first_radial_turn_radius or 0.0) * 1.25)
    x_grid, y_grid = np.meshgrid(
        np.linspace(-limit, limit, 520),
        np.linspace(-limit, limit, 390),
    )
    points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
    determinants = jacobian_determinant(points, camera.distortion)
    pixels = normalized_to_pixels(
        distort_normalized(points, camera.distortion), display_camera
    )
    finite = np.isfinite(pixels).all(axis=1) & np.isfinite(determinants)
    pixel_int = np.round(pixels[finite]).astype(np.int32)
    values = determinants[finite]
    inside = (
        (pixel_int[:, 0] >= 0) & (pixel_int[:, 0] < width)
        & (pixel_int[:, 1] >= 0) & (pixel_int[:, 1] < height)
    )
    pixel_int = pixel_int[inside]
    values = values[inside]
    colors = np.empty((len(values), 3), dtype=np.uint8)
    negative = values < 0.0
    positive_strength = np.clip(values, 0.0, 1.0)
    colors[:, 0] = 40
    colors[:, 1] = np.rint(80 + 160 * positive_strength).astype(np.uint8)
    colors[:, 2] = np.rint(230 - 170 * positive_strength).astype(np.uint8)
    colors[negative] = _FAIL_BGR
    canvas[pixel_int[:, 1], pixel_int[:, 0]] = colors
    canvas = cv2.dilate(canvas, np.ones((3, 3), dtype=np.uint8))
    _put_text(
        canvas,
        f'det(J) raw-domain heatmap | min central={physical.min_det_j:.3g}',
        (14, 25),
        scale=0.5,
    )
    return canvas


def render_sector_support(
    coverage: Any,
    size: tuple[int, int] = (800, 600),
) -> np.ndarray:
    """Render directional outer-field radius and repeated-view support."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    center = np.array([width * 0.5, height * 0.5])
    radius = min(width, height) * 0.39
    cv2.circle(canvas, tuple(center.astype(int)), int(radius), _GRID_BGR, 1)
    for index, label in enumerate(SECTOR_LABELS):
        angle = index * np.pi / 4.0
        direction = np.array([np.cos(angle), np.sin(angle)])
        endpoint = center + direction * radius
        support = float(coverage.max_radius_ratio[index])
        marker = center + direction * radius * min(support, 1.0)
        passed = (
            support >= coverage.required_radius_ratio
            and coverage.distinct_views[index] >= coverage.min_distinct_views
        )
        color = _OK_BGR if passed else _FAIL_BGR
        cv2.line(
            canvas, tuple(center.astype(int)), tuple(endpoint.astype(int)),
            _GRID_BGR, 1,
        )
        cv2.circle(canvas, tuple(marker.astype(int)), 7, color, -1)
        text_point = center + direction * (radius + 45)
        _put_text(
            canvas,
            f'{label} {support:.2f} '
            f'({coverage.distinct_views[index]} views)',
            tuple(text_point.astype(int)),
            color=color,
            scale=0.38,
        )
    _put_text(
        canvas,
        f'target rho >= {coverage.required_radius_ratio:.2f}, '
        f'{coverage.min_distinct_views} distinct views per sector',
        (16, 26),
        scale=0.5,
    )
    return canvas


def render_model_comparison(
    selection: Any,
    size: tuple[int, int] = (900, 430),
) -> np.ndarray:
    """Render the two candidate gates and held-out metrics as one table."""
    width, height = size
    canvas = np.full((height, width, 3), _BACKGROUND_BGR, dtype=np.uint8)
    _put_text(
        canvas,
        f'selected: {selection.selected.name} | {selection.reason}',
        (20, 32),
        color=_OK_BGR if selection.accepted else _FAIL_BGR,
        scale=0.56,
    )
    columns = [20, width // 2 + 10]
    for x_pos, candidate in zip(columns, selection.candidates):
        held = candidate.held_out
        lines = [
            candidate.name,
            f'training RMS: {candidate.result.rms_px:.4f}px',
            f'physical: {"PASS" if candidate.physical.valid else "FAIL"}',
            f'min det(J): {candidate.physical.min_det_j:.4g}',
            (
                f'first turn: '
                f'{candidate.physical.first_radial_turn_pixel_radius:.1f}px'
                if candidate.physical.first_radial_turn_pixel_radius is not None
                else 'first turn: none'
            ),
            (
                f'held-out mean/p95: {held.mean_px:.3f}/{held.p95_px:.3f}px'
                if held is not None else 'held-out: unavailable'
            ),
            (
                f'outer p95: {held.outer_p95_px:.3f}px'
                if held is not None else ''
            ),
            (
                f'CV mapping spread p95: '
                f'{held.mapping_spread_p95_px:.3f}px'
                if held is not None else ''
            ),
            f'eligible: {candidate.eligible}',
        ]
        if candidate.rejection_reasons:
            lines.extend(
                f'- {reason}' for reason in candidate.rejection_reasons[:3]
            )
        for index, line in enumerate(lines):
            _put_text(
                canvas,
                line,
                (x_pos, 76 + index * 28),
                color=(
                    _OK_BGR if candidate.eligible else _TEXT_BGR
                ),
                scale=0.45,
            )
    return canvas


def intrinsic_debug_artifacts(
    all_charuco_corners: Sequence[np.ndarray],
    all_charuco_ids: Sequence[np.ndarray],
    board: object,
    result: Any,
    heatmap: dict[str, Any],
    last_frame: np.ndarray | None = None,
    view_error_threshold_px: float = 1.5,
    physical: Any | None = None,
    sector_coverage: Any | None = None,
    model_selection: Any | None = None,
) -> dict[str, bytes]:
    """Render and PNG-encode the standard intrinsic debug image set."""
    artifacts = {
        f'{DEBUG_DIR}/coverage_heatmap.png': _encode_png(
            render_coverage_heatmap_image(heatmap)
        ),
    }
    if result.per_view_errors_px:
        artifacts[f'{DEBUG_DIR}/per_view_errors.png'] = _encode_png(
            render_error_chart(
                result.per_view_errors_px,
                flagged_indices=result.removed_capture_indices,
                threshold_px=view_error_threshold_px,
                threshold_label='max view error',
            )
        )
    residuals, view_indices = per_view_residuals(
        all_charuco_corners, all_charuco_ids, board, result.camera
    )
    if len(residuals):
        artifacts[f'{DEBUG_DIR}/residual_scatter.png'] = _encode_png(
            render_residual_scatter(residuals, view_indices, result.rms_px)
        )
    if last_frame is not None:
        artifacts[f'{DEBUG_DIR}/undistort_preview.png'] = _encode_png(
            render_undistort_preview(last_frame, result.camera)
        )
    if physical is not None:
        artifacts[f'{DEBUG_DIR}/radial_curve.png'] = _encode_png(
            render_radial_diagnostics(result.camera, physical)
        )
        artifacts[f'{DEBUG_DIR}/distortion_grid.png'] = _encode_png(
            render_distortion_grid(result.camera, physical)
        )
        artifacts[f'{DEBUG_DIR}/jacobian_heatmap.png'] = _encode_png(
            render_jacobian_heatmap(result.camera, physical)
        )
    if sector_coverage is not None:
        artifacts[f'{DEBUG_DIR}/radial_sector_support.png'] = _encode_png(
            render_sector_support(sector_coverage)
        )
    if model_selection is not None:
        artifacts[f'{DEBUG_DIR}/model_comparison.png'] = _encode_png(
            render_model_comparison(model_selection)
        )
    return artifacts


def extrinsic_debug_artifacts(
    quality: dict[str, Any],
    correspondences: Sequence[Any] | None = None,
    image_size: tuple[int, int] | None = None,
) -> dict[str, bytes]:
    """Render residual and image-space coverage diagnostics for one solve."""
    residuals = [float(value) for value in quality.get('residuals_px', [])]
    if not residuals:
        return {}
    inliers = {int(value) for value in quality.get('inlier_indices', [])}
    flagged = tuple(
        index for index in range(len(residuals)) if index not in inliers
    )
    threshold = quality.get('p95_error_px')
    chart = render_error_chart(
        residuals,
        flagged_indices=flagged,
        threshold_px=float(threshold) if threshold is not None else None,
        threshold_label='p95',
        title='correspondence residuals (px, orange = RANSAC outlier)',
    )
    artifacts = {f'{DEBUG_DIR}/residual_chart.png': _encode_png(chart)}
    if correspondences is not None and image_size is not None:
        heatmap = correspondence_residual_heatmap(
            correspondences, residuals, image_size
        )
        artifacts[
            f'{DEBUG_DIR}/correspondence_coverage_residual_heatmap.png'
        ] = _encode_png(render_correspondence_residual_heatmap(heatmap))
    return artifacts
