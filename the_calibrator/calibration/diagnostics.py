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

from the_calibrator.calibration.projection import CameraModel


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
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    residuals: list[np.ndarray] = []
    view_indices: list[np.ndarray] = []
    for view, (corners, ids) in enumerate(
        zip(all_charuco_corners, all_charuco_ids)
    ):
        if corners is None or ids is None:
            continue
        flat_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        image = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        valid = (flat_ids >= 0) & (flat_ids < len(board_corners))
        if int(valid.sum()) < 4:
            continue
        object_points = board_corners[flat_ids[valid]]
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


def intrinsic_debug_artifacts(
    all_charuco_corners: Sequence[np.ndarray],
    all_charuco_ids: Sequence[np.ndarray],
    board: object,
    result: Any,
    heatmap: dict[str, Any],
    last_frame: np.ndarray | None = None,
    view_error_threshold_px: float = 1.5,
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
    return artifacts


def extrinsic_debug_artifacts(quality: dict[str, Any]) -> dict[str, bytes]:
    """Render the correspondence-residual chart for one extrinsic solve."""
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
    return {f'{DEBUG_DIR}/residual_chart.png': _encode_png(chart)}
