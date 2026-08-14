"""ROS2/OpenCV planar-target intrinsic calibration tool."""

# flake8: noqa: E402

from __future__ import annotations

import argparse
import colorsys
from dataclasses import dataclass, field, replace
from datetime import datetime
import io
import os
from pathlib import Path
import sys
import threading
import time

FONT_DIR_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu',
    '/usr/share/fonts/truetype/liberation2',
    '/usr/share/fonts',
)


def _configure_qt_fonts() -> None:
    """Point OpenCV Qt at an existing font directory when one is available."""
    current = os.environ.get('QT_QPA_FONTDIR')
    if current and Path(current).exists():
        return
    for _font_path in FONT_DIR_CANDIDATES:
        if Path(_font_path).exists():
            os.environ['QT_QPA_FONTDIR'] = _font_path
            break


_configure_qt_fonts()
os.environ.setdefault('QT_LOGGING_RULES', 'qt.qpa.fonts=false')

import cv2  # noqa: E402
import numpy as np
import yaml

_configure_qt_fonts()

import rclpy
from rclpy.executors import SingleThreadedExecutor

from the_calibrator.calibration.diagnostics import (
    intrinsic_debug_artifacts,
    intrinsic_std_summary,
    render_undistort_preview,
    reprojection_stats,
)
from the_calibrator.calibration.distortion_diagnostics import (
    boundary_normalized_points,
)
from the_calibrator.calibration.intrinsic_preview import (
    IntrinsicPreviewAnalyzer,
    IntrinsicPreviewConfig,
    IntrinsicPreviewFrame,
    IntrinsicPreviewResult,
)
from the_calibrator.calibration.intrinsic import (
    calibrate_intrinsic_candidates,
    camera_info_yaml,
    corner_coverage_heatmap,
    coverage_status,
    IntrinsicModelSelection,
)
from the_calibrator.charuco.board import (
    config_from_mapping as charuco_config_from_mapping,
    create_board as create_charuco_board,
)
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import (
    CaptureGateResult,
    CharucoPose,
    capture_gate_config_from_mapping,
    evaluate_capture,
)
from the_calibrator.checkerboard.board import (
    config_from_mapping as checkerboard_config_from_mapping,
    create_board as create_checkerboard_board,
)
from the_calibrator.checkerboard.detector import CheckerboardDetector
from the_calibrator.config.loader import load_config_set
from the_calibrator.ros.intrinsic_image_source import IntrinsicImageNode
from the_calibrator.ros.latest_frame import LatestFrameAnalyzer, RateMeter
from the_calibrator.storage.artifacts import publish_intrinsic_run
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.yaml_io import write_yaml


SAVE_KEY_COOLDOWN_SEC = 2.0
EDIT_KEY_COOLDOWN_SEC = 0.2
CAPTURE_FLASH_SEC = 0.6
LEFT_KEYS = {2424832, 65361}
RIGHT_KEYS = {2555904, 65363}
DELETE_KEYS = {3014656, 65535, 127}


@dataclass
class CaptureSession:
    """Accepted target observations from the configured ROS image topic."""

    corners: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    poses: list[CharucoPose] = field(default_factory=list)
    blur_scores: list[float] = field(default_factory=list)
    source_capture_indices: list[int] = field(default_factory=list)
    image_size: tuple[int, int] | None = None
    revision: int = 0
    capture_sequence: int = 0

    def remove(self, index: int) -> None:
        """Remove one operator-selected capture while preserving alignment."""
        aligned_values = [
            self.corners,
            self.ids,
            self.frames,
            self.poses,
            self.blur_scores,
        ]
        if self.source_capture_indices:
            aligned_values.append(self.source_capture_indices)
        for values in aligned_values:
            values.pop(index)
        self.revision += 1
        if not self.corners:
            self.image_size = None

    def excluding(self, indices: tuple[int, ...]) -> 'CaptureSession':
        """Return the solve dataset without automatically rejected views."""
        excluded = set(indices)
        kept = [
            index for index in range(len(self.corners))
            if index not in excluded
        ]
        return CaptureSession(
            corners=[self.corners[index] for index in kept],
            ids=[self.ids[index] for index in kept],
            frames=[self.frames[index] for index in kept] if self.frames else [],
            poses=[self.poses[index] for index in kept] if self.poses else [],
            blur_scores=[
                self.blur_scores[index] for index in kept
            ] if self.blur_scores else [],
            source_capture_indices=[
                self.source_capture_indices[index] for index in kept
            ] if self.source_capture_indices else [],
            image_size=self.image_size,
            revision=self.revision,
            capture_sequence=self.capture_sequence,
        )


@dataclass(frozen=True)
class ProvisionalSolve:
    """Background result bound to one observation revision."""

    revision: int
    selection: IntrinsicModelSelection
    source_capture_indices: tuple[int, ...]
    solved_at: float


class ProvisionalSolver:
    """Solve only the newest immutable observation snapshot."""

    def __init__(
        self,
        board,
        intrinsic_config: dict,
        prefer_charuco_api: bool,
        on_result,
        on_error,
    ) -> None:
        """Start one worker owned by the intrinsic UI session."""
        self._board = board
        self._intrinsic_config = intrinsic_config
        self._prefer_charuco_api = prefer_charuco_api
        self._on_result = on_result
        self._on_error = on_error
        self._condition = threading.Condition()
        self._pending = None
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run,
            name='intrinsic_provisional_solver',
            daemon=True,
        )
        self._thread.start()

    def submit(self, session: CaptureSession) -> None:
        """Replace pending work with the current observation revision."""
        if session.image_size is None or len(session.corners) < 4:
            return
        request = (
            session.revision,
            [np.asarray(value).copy() for value in session.corners],
            [np.asarray(value).copy() for value in session.ids],
            tuple(session.image_size),
            tuple(
                session.source_capture_indices
                if session.source_capture_indices
                else range(1, len(session.corners) + 1)
            ),
        )
        with self._condition:
            if self._stopping:
                return
            self._pending = request
            self._condition.notify()

    def stop(self) -> None:
        """Discard pending work and join the owned worker."""
        with self._condition:
            self._stopping = True
            self._pending = None
            self._condition.notify()
        self._thread.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    return
                revision, corners, ids, image_size, source_indices = self._pending
                self._pending = None
            try:
                selection = calibrate_intrinsic_candidates(
                    corners,
                    ids,
                    self._board,
                    image_size,
                    self._intrinsic_config,
                    prefer_charuco_api=self._prefer_charuco_api,
                )
                self._on_result(ProvisionalSolve(
                    revision=revision,
                    selection=selection,
                    source_capture_indices=source_indices,
                    solved_at=time.monotonic(),
                ))
            except Exception as exc:
                self._on_error(revision, exc)


def _configure_stdout() -> None:
    """Flush console logs line by line during an interactive session."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass


def _key_allowed(key: int, key_state: dict[int, float]) -> bool:
    """Return true when a key press is outside its repeat debounce window."""
    now = time.monotonic()
    cooldown = SAVE_KEY_COOLDOWN_SEC if key == ord('s') else EDIT_KEY_COOLDOWN_SEC
    if now - key_state.get(key, 0.0) < cooldown:
        return False
    key_state[key] = now
    return True


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument(
        '--target', choices=['charuco', 'checkerboard'], default='checkerboard'
    )
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--min-captures', type=int, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _coverage_config(calibration_config: dict) -> tuple:
    """Return coarse and directional live coverage thresholds."""
    intrinsic = calibration_config.get('intrinsic', {})
    coverage = intrinsic.get('coverage', {})
    return (
        (int(coverage.get('grid_cols', 8)),
         int(coverage.get('grid_rows', 6))),
        float(coverage.get('target_filled_ratio', 0.80)),
        float(coverage.get('min_tilt_span_deg', 20.0)),
        float(coverage.get('required_radius_ratio', 0.90)),
        int(coverage.get('min_distinct_views_per_sector', 2)),
    )


def _coverage_snapshot(session: CaptureSession, args, calibration_config: dict,
                       fallback_image_size: tuple[int, int]):
    """Return heatmap and progress for the current capture session."""
    image_size = session.image_size or fallback_image_size
    (
        grid_size,
        target_ratio,
        min_tilt,
        required_radius,
        min_sector_views,
    ) = _coverage_config(calibration_config)
    heatmap = corner_coverage_heatmap(
        session.corners, image_size, grid_size
    )
    status = coverage_status(
        session.corners,
        session.poses,
        image_size,
        _minimum_captures(args, calibration_config),
        target_ratio,
        min_tilt,
        grid_size,
        required_radius,
        min_sector_views,
    )
    return heatmap, status


def _minimum_captures(args, calibration_config: dict) -> int:
    """Return the CLI override or canonical intrinsic capture minimum."""
    if args.min_captures is not None:
        return int(args.min_captures)
    return int(calibration_config.get('intrinsic', {}).get('min_captures', 10))


def _draw_coverage_hud(image, heatmap: dict, status, poses: list[CharucoPose]):
    """Draw the fixed 8x6 coverage grid and pose diversity history."""
    output = image.copy()
    counts = np.asarray(heatmap['counts'], dtype=np.int32)
    rows, cols = counts.shape
    cell_size = max(12, min(24, output.shape[1] // 50))
    grid_width = cols * cell_size
    panel_width = max(grid_width, 310)
    x_start = max(8, output.shape[1] - panel_width - 12)
    y_start = 12
    maximum = max(int(counts.max()), 1)
    for row in range(rows):
        for col in range(cols):
            value = int(counts[row, col])
            strength = value / maximum
            color = (
                30,
                int(70 + 185 * strength),
                int(20 + 80 * (1.0 - strength)),
            ) if value else (45, 45, 45)
            top_left = (
                x_start + col * cell_size,
                y_start + row * cell_size,
            )
            bottom_right = (
                top_left[0] + cell_size - 2,
                top_left[1] + cell_size - 2,
            )
            cv2.rectangle(output, top_left, bottom_right, color, -1)
            cv2.rectangle(output, top_left, bottom_right, (190, 190, 190), 1)

    text_y = y_start + rows * cell_size + 22
    cv2.putText(
        output,
        f'coverage {status.filled_ratio * 100:.0f}%  '
        f'tilt span {status.tilt_span_deg:.0f} deg',
        (x_start, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    sector = status.sector_coverage
    if sector is not None:
        sector_y = text_y + 48
        for index, label in enumerate(
            ('R', 'BR', 'B', 'BL', 'L', 'TL', 'T', 'TR')
        ):
            passed = (
                sector.max_radius_ratio[index]
                >= sector.required_radius_ratio
                and sector.distinct_views[index]
                >= sector.min_distinct_views
            )
            color = (80, 220, 100) if passed else (60, 80, 240)
            cv2.putText(
                output,
                f'{label}:{sector.max_radius_ratio[index]:.2f}/'
                f'{sector.distinct_views[index]}',
                (
                    x_start + (index % 2) * 105,
                    sector_y + (index // 2) * 18,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                lineType=cv2.LINE_AA,
            )
    cv2.putText(
        output,
        f'distance span {status.distance_span_m:.2f} m',
        (x_start, text_y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )
    if poses:
        _draw_pose_bars(output, poses, x_start, text_y + 30, grid_width)
    return output


def _next_capture_instruction(status, selection) -> str:
    """Return one concrete action from actual support and model evidence."""
    sector = status.sector_coverage
    if sector is not None and not sector.ready:
        labels = (
            'right', 'lower-right', 'bottom', 'lower-left',
            'left', 'upper-left', 'top', 'upper-right',
        )
        index = sector.weakest_sector
        return (
            f'NEXT: move board to {labels[index]} outer field '
            f'(rho {sector.max_radius_ratio[index]:.2f}/'
            f'{sector.required_radius_ratio:.2f}, '
            f'views {sector.distinct_views[index]}/'
            f'{sector.min_distinct_views})'
        )
    if status.tilt_span_deg < status.required_tilt_span_deg:
        return 'NEXT: vary board tilt around another axis'
    if selection is None:
        return 'NEXT: keep collecting diverse views for provisional solve'
    if not selection.selected.physical.valid:
        return 'MODEL FOLDS: add repeated corner/edge views before saving'
    if not selection.accepted:
        return 'MODEL UNSTABLE: review high-error views and outer coverage'
    return 'READY TO SAVE: coverage and provisional model gates pass'


def _draw_pose_bars(image, poses: list[CharucoPose], x_pos: int,
                    y_pos: int, width: int) -> None:
    """Draw compact tilt and distance history bars below the coverage grid."""
    bar_width = max(3, width // max(len(poses), 1))
    distances = [pose.distance_m for pose in poses]
    max_distance = max(distances, default=1.0)
    for index, pose in enumerate(poses):
        x_start = x_pos + index * bar_width
        tilt_height = int(np.clip(pose.tilt_deg / 60.0, 0.0, 1.0) * 36)
        distance_height = int(
            np.clip(pose.distance_m / max(max_distance, 1e-6), 0.0, 1.0)
            * 36
        )
        cv2.rectangle(
            image,
            (x_start, y_pos + 40 - tilt_height),
            (x_start + max(1, bar_width // 2), y_pos + 40),
            (0, 200, 255),
            -1,
        )
        cv2.rectangle(
            image,
            (x_start + max(1, bar_width // 2), y_pos + 40 - distance_height),
            (x_start + bar_width - 1, y_pos + 40),
            (255, 180, 0),
            -1,
        )


def _overlay(image, camera: str, session: CaptureSession,
             gate: CaptureGateResult, args, calibration_config: dict,
             show_hud: bool, preview: IntrinsicPreviewResult | None,
             source_sequence: int, source_fps: float, source_age_ms: float,
             display_fps: float, preview_lag: int,
             preview_error: str | None = None,
             provisional: ProvisionalSolve | None = None,
             provisional_error: str | None = None):
    """Draw live rates, capture feedback, coverage, and next action."""
    output = image.copy()
    fallback_size = (image.shape[1], image.shape[0])
    heatmap, status = _coverage_snapshot(
        session, args, calibration_config, fallback_size
    )
    if show_hud:
        output = _draw_coverage_hud(output, heatmap, status, session.poses)
    selection = provisional.selection if provisional is not None else None
    cta = _next_capture_instruction(status, selection)
    if provisional_error:
        model_lines = [f'Provisional error: {provisional_error}']
    elif provisional is None:
        model_lines = ['Provisional: collecting/solving']
    else:
        model_lines = [
            f'Provisional r{provisional.revision}: '
            f'selected {provisional.selection.selected.name}',
        ]
        removed = provisional.selection.selected.result.removed_capture_indices
        if removed:
            model_lines.append(
                'AUTO-EXCLUDED captures: ' + ', '.join(
                    str(provisional.source_capture_indices[index])
                    for index in removed
                )
            )
        for candidate in provisional.selection.candidates:
            held = candidate.held_out
            held_text = (
                f'HO p95 {held.p95_px:.2f} / outer {held.outer_p95_px:.2f}'
                if held is not None else 'HO unavailable'
            )
            model_lines.append(
                f'{candidate.name}: RMS {candidate.result.rms_px:.3f} | '
                f'{held_text} | detJ {candidate.physical.min_det_j:.3g} | '
                f'{"PASS" if candidate.eligible else "FAIL"}'
            )
    if preview_error:
        preview_line = f'Preview error: {preview_error}'
    elif preview is None:
        preview_line = 'Preview: waiting for first lightweight detection'
    else:
        preview_label = 'BOARD DETECTED' if preview.visible else 'BOARD NOT FOUND'
        preview_line = (
            f'Preview: {preview_label} {preview.corner_count} | '
            f'{preview.processing_ms:.1f} ms | lag {preview_lag}'
        )
    lines = [
        f'{camera} {args.target} | captures {len(session.corners)}',
        f'RX {source_fps:.1f} Hz | UI {display_fps:.1f} Hz | '
        f'age {source_age_ms:.0f} ms | frame {source_sequence}',
        preview_line,
        *model_lines,
        f'Last: {gate.reason} | blur {gate.blur_laplacian:.1f}',
        cta,
        'SPACE/C capture | U undo | arrows review | DEL remove | H HUD',
        'S solve+save | Q/ESC quit',
    ]
    panel_height = 18 + len(lines) * 21
    panel_width = min(465, output.shape[1])
    overlay_panel = output[:panel_height, :panel_width].copy()
    shade = np.zeros_like(overlay_panel)
    output[:panel_height, :panel_width] = cv2.addWeighted(
        overlay_panel, 0.40, shade, 0.60, 0.0
    )
    for idx, line in enumerate(lines):
        color = (0, 255, 0)
        if idx == 2 and (preview is None or not preview.visible):
            color = (0, 180, 255)
        if 'FAIL' in line or 'FOLD' in line or 'error:' in line.lower():
            color = (0, 180, 255)
        cv2.putText(output, line, (10, 21 + idx * 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1,
                    lineType=cv2.LINE_AA)
    return output


def _rainbow_bgr(index: int, total: int) -> tuple[int, int, int]:
    """Return a vivid BGR color for one indexed detected corner."""
    hue = float(index) / float(max(total, 1))
    red, green, blue = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def _draw_charuco_corner_flash(image, corners, ids):
    """Draw captured target corners without extra marker boxes."""
    output = image.copy()
    if corners is None or ids is None:
        return output
    points = corners.reshape(-1, 2)
    flat_ids = ids.reshape(-1)
    for idx, ((x_pos, y_pos), corner_id) in enumerate(zip(points, flat_ids)):
        color = _rainbow_bgr(idx, len(points))
        center = (int(round(x_pos)), int(round(y_pos)))
        cv2.circle(output, center, 6, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(output, center, 8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(output, str(int(corner_id)), (center[0] + 7, center[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1,
                    lineType=cv2.LINE_AA)
    return output


def _display_frame(
    frame,
    capture_flash: dict,
    session: CaptureSession,
    review_index: int | None,
    provisional: ProvisionalSolve | None = None,
) -> object:
    """Return the live, capture-flash, or operator-selected review frame."""
    if review_index is not None and session.frames:
        index = min(max(int(review_index), 0), len(session.frames) - 1)
        output = _draw_charuco_corner_flash(
            session.frames[index], session.corners[index], session.ids[index]
        )
        per_view_error = None
        if provisional is not None and provisional.revision == session.revision:
            errors = provisional.selection.selected.result.per_view_errors_px
            if index < len(errors) and np.isfinite(errors[index]):
                per_view_error = float(errors[index])
        ratios, _sectors = boundary_normalized_points(
            session.corners[index], session.image_size
        )
        detail = (
            f'blur {session.blur_scores[index]:.1f} | '
            f'max rho {float(np.max(ratios)):.2f}'
        )
        if per_view_error is not None:
            detail += f' | view error {per_view_error:.3f}px'
        cv2.putText(
            output,
            f'REVIEW {index + 1}/{len(session.frames)} | arrows | DEL remove',
            (12, output.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            output,
            detail,
            (12, output.shape[0] - 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 220, 255),
            1,
            lineType=cv2.LINE_AA,
        )
        return output
    if (time.monotonic() < float(capture_flash.get('until', 0.0))
            and capture_flash.get('frame') is not None):
        return _draw_charuco_corner_flash(
            capture_flash.get('frame'),
            capture_flash.get('corners'),
            capture_flash.get('ids'),
        )
    return frame.copy()


def _observations_artifact(session: CaptureSession) -> bytes:
    """Serialize aligned corners, IDs, offsets, poses, and image size."""
    offsets = [0]
    corner_rows = []
    id_rows = []
    for corners, ids in zip(session.corners, session.ids):
        points = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        corner_rows.append(points)
        id_rows.append(np.asarray(ids, dtype=np.int32).reshape(-1))
        offsets.append(offsets[-1] + len(points))
    pose_rows = np.asarray([
        [
            pose.center_x_ratio,
            pose.center_y_ratio,
            pose.area_ratio,
            pose.tilt_deg,
            pose.distance_m,
        ]
        for pose in session.poses
    ], dtype=np.float64)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        corners=np.concatenate(corner_rows).astype(np.float32),
        ids=np.concatenate(id_rows).astype(np.int32),
        offsets=np.asarray(offsets, dtype=np.int64),
        poses=pose_rows,
        blur_laplacian=np.asarray(session.blur_scores, dtype=np.float64),
        source_capture_indices=np.asarray(
            session.source_capture_indices
            if len(session.source_capture_indices) == len(session.corners)
            else np.arange(1, len(session.corners) + 1),
            dtype=np.int32,
        ),
        image_size=np.asarray(session.image_size, dtype=np.int32),
    )
    return buffer.getvalue()


def _yaml_artifact(data: dict) -> bytes:
    """Encode one diagnostic mapping without introducing another file API."""
    return yaml.safe_dump(data, sort_keys=False).encode('utf-8')


def _save(args: argparse.Namespace, sensors_config: dict, calibration_config: dict,
          board, session: CaptureSession, *, source_run_id: str | None = None,
          excluded_source_capture_indices: tuple[int, ...] = ()):
    """Run target calibration and save a YAML result."""
    minimum = _minimum_captures(args, calibration_config)
    if len(session.corners) < minimum:
        raise ValueError(f'Need at least {minimum} valid captures')
    if session.image_size is None:
        raise ValueError('No valid calibration-target captures yet')
    intrinsic = calibration_config.get('intrinsic', {})
    selection = calibrate_intrinsic_candidates(
        session.corners,
        session.ids,
        board,
        session.image_size,
        intrinsic,
        prefer_charuco_api=args.target == 'charuco',
    )
    result = selection.selected.result
    solve_session = session.excluding(result.removed_capture_indices)
    removed_positions = set(result.removed_capture_indices)
    used_errors = tuple(
        error for index, error in enumerate(result.per_view_errors_px)
        if index not in removed_positions
    )
    debug_result = result
    if result.removed_capture_indices:
        debug_result = replace(
            result,
            per_view_errors_px=used_errors,
            removed_capture_indices=(),
        )
    camera_name = f'{args.camera}_camera'
    data = camera_info_yaml(result, camera_name)
    if result.removed_capture_indices:
        data['outlier_removed_capture_indices'] = [
            int(session.source_capture_indices[index])
            if session.source_capture_indices else index + 1
            for index in result.removed_capture_indices
        ]
    data['calibration_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    data['target_type'] = args.target
    if args.target == 'charuco':
        data['charuco'] = calibration_config.get('charuco', {})
    else:
        checkerboard = dict(calibration_config.get('checkerboard', {}))
        checkerboard['internal_corners_x'] = int(
            checkerboard['squares_x']
        ) - 1
        checkerboard['internal_corners_y'] = int(
            checkerboard['squares_y']
        ) - 1
        data['checkerboard'] = checkerboard
    heatmap = corner_coverage_heatmap(
        solve_session.corners, solve_session.image_size
    )
    data['corner_coverage_heatmap'] = heatmap
    data['captured_frame_count'] = len(solve_session.frames)
    if source_run_id is not None:
        data['reprocessed_from_run_id'] = source_run_id
        data['excluded_source_capture_indices'] = [
            int(value) for value in excluded_source_capture_indices
        ]
    data['model_selection'] = selection.as_yaml()
    data['physical_validity'] = selection.selected.physical.as_yaml()
    stats = reprojection_stats(used_errors)
    if stats is not None:
        data['reprojection_error_stats'] = stats.as_yaml()
    std_summary = intrinsic_std_summary(
        result.camera.camera_matrix, result.std_deviations_intrinsics
    )
    if std_summary:
        data['intrinsic_std_summary'] = std_summary
    save_frames = bool(intrinsic.get('save_capture_frames', True))
    data['capture_frames_saved'] = save_frames
    extra_artifacts = {
        'observations.npz': _observations_artifact(solve_session),
    }
    for candidate in selection.candidates:
        extra_artifacts[
            f'models/{candidate.name}.yaml'
        ] = _yaml_artifact(candidate.as_yaml())
    if save_frames:
        for index, frame in enumerate(solve_session.frames, start=1):
            ok, encoded = cv2.imencode('.png', frame)
            if not ok:
                raise OSError(f'Failed to encode captured frame {index}')
            extra_artifacts[f'captures/{index:03d}.png'] = encoded.tobytes()
        data['capture_frames_directory'] = 'captures'
    _heatmap, readiness = _coverage_snapshot(
        solve_session, args, calibration_config, solve_session.image_size
    )
    if readiness.sector_coverage is not None:
        data['directional_corner_coverage'] = (
            readiness.sector_coverage.as_yaml()
        )
    extra_artifacts.update(intrinsic_debug_artifacts(
        solve_session.corners,
        solve_session.ids,
        board,
        debug_result,
        heatmap,
        solve_session.frames[-1] if solve_session.frames else None,
        view_error_threshold_px=float(
            intrinsic.get('outlier_rejection', {}).get(
                'max_view_error_px', 1.5
            )
        ),
        physical=selection.selected.physical,
        sector_coverage=readiness.sector_coverage,
        model_selection=selection,
    ))
    data['debug_images_directory'] = 'debug'
    data['coverage_ready'] = readiness.ready
    max_view_error = float(
        intrinsic.get('outlier_rejection', {}).get(
            'max_view_error_px', 1.5
        )
    )
    high_error_indices = [
        index + 1
        for index, error in enumerate(result.per_view_errors_px)
        if (
            index not in removed_positions
            and np.isfinite(error)
            and float(error) > max_view_error
        )
    ]
    data['unresolved_high_error_capture_indices'] = high_error_indices
    failures = []
    if not readiness.ready:
        failures.append('directional/pose coverage is incomplete')
    if not selection.accepted:
        failures.append(selection.reason)
    if high_error_indices:
        failures.append('high-error captures require operator review')
    data['acceptance_failures'] = failures
    accepted = not failures
    data['status'] = 'accepted' if accepted else 'rejected'
    run = publish_intrinsic_run(
        calibration_root(sensors_config),
        camera=args.camera,
        intrinsic_data=data,
        status=data['status'],
        extra_artifacts=extra_artifacts,
    )
    output = run.directory / 'intrinsic.yaml'
    if args.output:
        write_yaml(Path(args.output), data)
    return output, result


def _show_undistort_preview(frame, result) -> None:
    """Show the just-solved original and undistorted image side by side."""
    preview = render_undistort_preview(frame, result.camera)
    cv2.namedWindow('the_calibrator undistort preview', cv2.WINDOW_NORMAL)
    cv2.imshow('the_calibrator undistort preview', preview)


def _capture_full_resolution(
    frame,
    detector,
    board,
    gate_config,
    session: CaptureSession,
    logger,
    capture_flash: dict,
) -> CaptureGateResult:
    """Detect and evaluate exactly one operator-selected source frame."""
    captured_frame = frame.copy()
    detection = detector.detect(captured_frame)
    gate = evaluate_capture(
        captured_frame,
        detection,
        board,
        gate_config,
        session.poses,
        session.image_size,
    )
    corners = (
        None if detection.charuco_corners is None
        else detection.charuco_corners.copy()
    )
    ids = (
        None if detection.charuco_ids is None
        else detection.charuco_ids.copy()
    )
    capture_flash.update({
        'until': time.monotonic() + CAPTURE_FLASH_SEC,
        'frame': captured_frame,
        'corners': corners if gate.accepted else None,
        'ids': ids if gate.accepted else None,
    })
    if gate.accepted and gate.pose is not None:
        session.capture_sequence += 1
        session.corners.append(corners)
        session.ids.append(ids)
        session.frames.append(captured_frame)
        session.poses.append(gate.pose)
        session.blur_scores.append(float(gate.blur_laplacian))
        session.source_capture_indices.append(session.capture_sequence)
        session.revision += 1
        if session.image_size is None:
            session.image_size = (
                captured_frame.shape[1], captured_frame.shape[0]
            )
        logger(
            f'Captured {len(session.corners)} frames '
            f'(corners={gate.corner_count}, blur={gate.blur_laplacian:.1f}, '
            f'tilt={gate.pose.tilt_deg:.1f} deg, '
            f'distance={gate.pose.distance_m:.2f} m)'
        )
    else:
        logger(f'Capture rejected: {gate.reason}')
    return gate


def _handle_key(args: argparse.Namespace, configs, board, frame,
                capture_detector, gate_config, session: CaptureSession,
                logger, key: int, key_state: dict[int, float],
                capture_flash: dict, display_state: dict,
                provisional_solver: ProvisionalSolver | None = None) -> bool:
    """Handle OpenCV keyboard shortcuts for intrinsic capture."""
    if key < 0:
        return False
    if not _key_allowed(key, key_state):
        return False
    if key in (ord(' '), ord('c'), 13):
        if time.monotonic() < float(capture_flash.get('until', 0.0)):
            return False
        display_state['capture_gate'] = _capture_full_resolution(
            frame,
            capture_detector,
            board,
            gate_config,
            session,
            logger,
            capture_flash,
        )
        display_state['review_index'] = None
        if (
            display_state['capture_gate'].accepted
            and provisional_solver is not None
        ):
            provisional_solver.submit(session)
    elif key == ord('u') and session.corners:
        session.remove(len(session.corners) - 1)
        display_state['review_index'] = None
        if provisional_solver is not None:
            provisional_solver.submit(session)
        logger(f'Undo: {len(session.corners)} frames remain')
    elif key in LEFT_KEYS and session.corners:
        current = display_state.get('review_index')
        display_state['review_index'] = (
            len(session.corners) - 1
            if current is None else (int(current) - 1) % len(session.corners)
        )
    elif key in RIGHT_KEYS and session.corners:
        current = display_state.get('review_index')
        display_state['review_index'] = (
            0 if current is None else (int(current) + 1) % len(session.corners)
        )
    elif key in DELETE_KEYS and session.corners:
        current = display_state.get('review_index')
        if current is not None:
            removed = int(current)
            session.remove(removed)
            display_state['review_index'] = (
                min(removed, len(session.corners) - 1)
                if session.corners else None
            )
            if provisional_solver is not None:
                provisional_solver.submit(session)
            logger(
                f'Deleted capture {removed + 1}: '
                f'{len(session.corners)} frames remain'
            )
    elif key == ord('h'):
        display_state['show_hud'] = not display_state.get('show_hud', True)
    elif key == ord('s'):
        if session.image_size is None:
            logger('No valid calibration-target captures yet')
        else:
            try:
                logger('Solving intrinsic calibration...')
                path, result = _save(
                    args,
                    configs.sensors,
                    configs.calibration,
                    board,
                    session,
                )
                logger(f'Intrinsic calibration saved to {path}')
                logger(f'Debug images: {path.parent / "debug"}')
                logger(
                    f'RMS={result.rms_px:.4f}px '
                    f'quality={result.quality_label} '
                    f'views={result.valid_image_count}'
                )
                if result.removed_capture_indices:
                    removed = ', '.join(
                        str(session.source_capture_indices[index])
                        if session.source_capture_indices else str(index + 1)
                        for index in result.removed_capture_indices
                    )
                    logger(f'Outlier capture removed and re-solved: {removed}')
                _show_undistort_preview(session.frames[-1], result)
            except Exception as exc:
                logger(str(exc))
    elif key in (27, ord('q')):
        return True
    return False


def _run_ros(
    args: argparse.Namespace,
    configs,
    board,
    capture_detector,
    preview_detector,
) -> int:
    """Run intrinsic calibration from a ROS image topic."""
    rclpy.init(args=None)
    node = None
    executor = None
    spin_thread = None
    preview_worker = None
    provisional_solver = None
    try:
        topic_key = 'camera'
        node = IntrinsicImageNode(configs.sensors, topic_key)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin_thread = threading.Thread(
            target=executor.spin,
            name='intrinsic_ros_receiver',
        )
        spin_thread.start()
        node.get_logger().info(
            f'Subscribing to {topic_key} {node.transport} image topic '
            f'for {args.camera} storage: '
            f'{node.topic}'
        )
        window = f'the_calibrator {args.camera} intrinsic'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 800, 600)
        session = CaptureSession()
        gate_config = capture_gate_config_from_mapping(configs.calibration)
        key_state = {}
        capture_flash = {}
        display_config = configs.calibration.get(
            'intrinsic', {}
        ).get('display', {})
        preview_config = IntrinsicPreviewConfig.from_mapping(
            configs.calibration
        )
        display_state = {
            'show_hud': bool(display_config.get('show_coverage_hud', True)),
            'capture_gate': CaptureGateResult(
                False, 'press space for full-resolution capture'
            ),
            'review_index': None,
        }
        preview_lock = threading.Lock()
        preview_state = {'result': None, 'error': None}

        def on_preview(result: IntrinsicPreviewResult) -> None:
            with preview_lock:
                preview_state['result'] = result
                preview_state['error'] = None

        def on_preview_error(exc: Exception) -> None:
            with preview_lock:
                preview_state['error'] = str(exc)

        preview_analyzer = IntrinsicPreviewAnalyzer(
            preview_detector, preview_config
        )
        preview_worker = LatestFrameAnalyzer(
            preview_analyzer,
            on_preview,
            on_preview_error,
        )
        solve_lock = threading.Lock()
        solve_state = {'result': None, 'error': None, 'revision': -1}

        def on_solve(result: ProvisionalSolve) -> None:
            with solve_lock:
                solve_state['result'] = result
                solve_state['error'] = None
                solve_state['revision'] = result.revision

        def on_solve_error(revision: int, exc: Exception) -> None:
            with solve_lock:
                solve_state['result'] = None
                solve_state['error'] = str(exc)
                solve_state['revision'] = revision

        provisional_solver = ProvisionalSolver(
            board,
            configs.calibration.get('intrinsic', {}),
            args.target == 'charuco',
            on_solve,
            on_solve_error,
        )
        current_frame = None
        displayed_sequence = -1
        next_preview_at = 0.0
        display_rate = RateMeter()
        display_period = 1.0 / preview_config.display_hz
        next_display_at = time.monotonic()
    except Exception:
        _shutdown_intrinsic_runtime(
            provisional_solver, preview_worker, executor, spin_thread, node
        )
        raise
    try:
        while rclpy.ok():
            now = time.monotonic()
            newest = node.latest(displayed_sequence)
            if newest is not None:
                current_frame = newest
                displayed_sequence = newest.sequence
                preview_due = (
                    preview_config.detect_hz >= preview_config.display_hz
                    or now >= next_preview_at
                )
                if preview_due:
                    preview_worker.submit(
                        newest.sequence,
                        IntrinsicPreviewFrame(
                            image=newest.image,
                            captured_at=newest.captured_at,
                            source_fps=newest.capture_fps,
                        ),
                    )
                    next_preview_at = now + 1.0 / preview_config.detect_hz

            if current_frame is None:
                waiting = np.full((600, 800, 3), 25, dtype=np.uint8)
                message = node.error() or f'Waiting for {node.topic}'
                cv2.putText(
                    waiting,
                    message,
                    (24, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )
                cv2.imshow(window, waiting)
                key = cv2.waitKeyEx(1)
                if key in (27, ord('q')):
                    return 0
                next_display_at = _wait_for_next_display(
                    next_display_at, display_period
                )
                continue

            with preview_lock:
                preview_result = preview_state['result']
                preview_error = preview_state['error']
            with solve_lock:
                provisional_result = solve_state['result']
                provisional_error = solve_state['error']
                provisional_revision = solve_state['revision']
            if (
                provisional_result is not None
                and provisional_result.revision != session.revision
            ):
                provisional_result = None
            if provisional_revision != session.revision:
                provisional_error = None
            flash_active = (
                now < float(capture_flash.get('until', 0.0))
                and capture_flash.get('frame') is not None
            )
            preview_lag = (
                0 if preview_result is None
                else max(0, current_frame.sequence - preview_result.sequence)
            )
            preview_is_fresh = (
                preview_result is not None
                and preview_result.visible
                and preview_lag <= 1
            )
            if preview_is_fresh:
                live_display_frame = preview_result.image
                capture_source_frame = preview_result.source_image
                live_sequence = preview_result.sequence
                live_source_fps = preview_result.source_fps
                live_captured_at = preview_result.captured_at
            else:
                live_display_frame = current_frame.image
                capture_source_frame = current_frame.image
                live_sequence = current_frame.sequence
                live_source_fps = current_frame.capture_fps
                live_captured_at = current_frame.captured_at
            shown_preview = (
                capture_flash.get('preview')
                if flash_active else preview_result
            )
            shown_sequence = int(
                capture_flash.get('sequence', live_sequence)
                if flash_active else live_sequence
            )
            shown_source_fps = float(
                capture_flash.get('source_fps', live_source_fps)
                if flash_active else live_source_fps
            )
            shown_captured_at = float(
                capture_flash.get('captured_at', live_captured_at)
                if flash_active else live_captured_at
            )
            shown_preview_lag = int(
                capture_flash.get('preview_lag', preview_lag)
                if flash_active else preview_lag
            )
            display_frame = _display_frame(
                live_display_frame,
                capture_flash,
                session,
                display_state.get('review_index'),
                provisional_result,
            )
            measured_display_fps = display_rate.tick(now)
            cv2.imshow(window, _overlay(
                display_frame,
                args.camera,
                session,
                display_state['capture_gate'],
                args,
                configs.calibration,
                display_state['show_hud'],
                shown_preview,
                shown_sequence,
                shown_source_fps,
                max(0.0, (now - shown_captured_at) * 1000.0),
                measured_display_fps,
                shown_preview_lag,
                preview_error,
                provisional_result,
                provisional_error,
            ))
            key = cv2.waitKeyEx(1)
            done = _handle_key(
                args,
                configs,
                board,
                capture_source_frame,
                capture_detector,
                gate_config,
                session,
                node.get_logger().info,
                key,
                key_state,
                capture_flash,
                display_state,
                provisional_solver,
            )
            if (
                key in (ord(' '), ord('c'), 13)
                and not flash_active
                and time.monotonic()
                < float(capture_flash.get('until', 0.0))
            ):
                capture_flash.update({
                    'preview': shown_preview,
                    'preview_lag': shown_preview_lag,
                    'sequence': shown_sequence,
                    'source_fps': shown_source_fps,
                    'captured_at': shown_captured_at,
                })
            if done:
                return 0
            next_display_at = _wait_for_next_display(
                next_display_at, display_period
            )
        return 0
    finally:
        _shutdown_intrinsic_runtime(
            provisional_solver, preview_worker, executor, spin_thread, node
        )


def _shutdown_intrinsic_runtime(
    provisional_solver,
    preview_worker,
    executor,
    spin_thread,
    node,
) -> None:
    """Release only the worker, executor, node, and windows owned here."""
    if provisional_solver is not None:
        provisional_solver.stop()
    if preview_worker is not None:
        preview_worker.stop(timeout=5.0)
    cv2.destroyAllWindows()
    if executor is not None:
        executor.shutdown(timeout_sec=2.0)
    if spin_thread is not None:
        spin_thread.join(timeout=2.0)
        if spin_thread.is_alive() and rclpy.ok():
            rclpy.shutdown()
            spin_thread.join(timeout=2.0)
    if executor is not None and node is not None:
        executor.remove_node(node)
    if node is not None:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


def _wait_for_next_display(next_at: float, period: float) -> float:
    """Pace the UI without accumulating catch-up iterations after a pause."""
    scheduled = next_at + period
    now = time.monotonic()
    if scheduled <= now:
        return now
    time.sleep(scheduled - now)
    return scheduled


def _create_detector(target: str, board, high_accuracy: bool = True):
    """Create one detector instance owned by exactly one execution thread."""
    return (
        CheckerboardDetector(board, high_accuracy=high_accuracy)
        if target == 'checkerboard'
        else CharucoDetector(board)
    )


def main(argv: list[str] | None = None) -> int:
    """Run the live planar-target intrinsic calibration workflow."""
    _configure_stdout()
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        args.sensors_config,
        args.calibration_config,
        calib_dir=args.calib_dir,
    )
    if args.target == 'checkerboard':
        board_config = checkerboard_config_from_mapping(configs.calibration)
        board = create_checkerboard_board(board_config)
    else:
        board_config = charuco_config_from_mapping(configs.calibration)
        board = create_charuco_board(board_config)
    capture_detector = _create_detector(
        args.target, board, high_accuracy=True
    )
    preview_detector = _create_detector(
        args.target, board, high_accuracy=False
    )
    return _run_ros(
        args, configs, board, capture_detector, preview_detector
    )


if __name__ == '__main__':
    raise SystemExit(main())
