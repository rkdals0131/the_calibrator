"""Fixed-snapshot camera/LiDAR distortion and projection diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import cv2
import numpy as np
import rclpy

from the_calibrator.calibration.diagnostics import (
    render_distortion_grid,
    render_jacobian_heatmap,
    render_radial_diagnostics,
)
from the_calibrator.calibration.distortion_diagnostics import (
    analyze_full_frame_distortion,
    boundary_normalized_points,
    distort_normalized,
    jacobian_determinant,
    normalized_to_pixels,
    radial_scale,
)
from the_calibrator.calibration.projection import (
    CameraModel,
    require_projection_frames,
    Transform,
)
from the_calibrator.config.loader import configured_image_topic, load_config_set
from the_calibrator.extrinsic.capture_ros import wait_for_synced_sample
from the_calibrator.storage.artifacts import (
    bound_artifact,
    discover_calibration_runs,
    load_latest_run,
)
from the_calibrator.storage.calibration_paths import calibration_root
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


@dataclass(frozen=True)
class ProjectionBundle:
    """Exact K/D/T inputs and their calibration provenance."""

    camera: CameraModel
    transform: Transform
    extrinsic_run_id: str
    intrinsic_run_id: str | None
    intrinsic_path: Path
    extrinsic_path: Path
    warning: str


@dataclass(frozen=True)
class DiagnosticSnapshot:
    """One immutable image/cloud pair loaded from a diagnostic session."""

    directory: Path
    image_bgr: np.ndarray
    points_xyz: np.ndarray
    fields: dict[str, np.ndarray]
    camera: CameraModel
    transform: Transform
    metadata: dict[str, Any]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse capture/view subcommands."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='command', required=True)
    capture = subparsers.add_parser('capture')
    capture.add_argument('--camera', choices=['left', 'right'], required=True)
    capture.add_argument('--lidar-topic', required=True)
    capture.add_argument('--sensors-config', default=None)
    capture.add_argument('--calibration-config', default=None)
    capture.add_argument('--calib-dir', default=None)
    capture.add_argument('--intrinsic', default=None)
    capture.add_argument('--session-dir', default=None)
    capture.add_argument('--timeout-sec', type=float, default=None)
    capture.add_argument('--no-baseline-render', action='store_true')
    view = subparsers.add_parser('view')
    view.add_argument('--session-dir', required=True)
    view.add_argument('--no-gui', action='store_true')
    return parser.parse_args(argv)


def _matrix_data(mapping: dict[str, Any]) -> np.ndarray:
    rows = int(mapping.get('rows', 3))
    cols = int(mapping.get('cols', mapping.get('columns', 3)))
    return np.asarray(mapping['data'], dtype=np.float64).reshape(rows, cols)


def _load_camera_model(path: Path) -> CameraModel:
    data = read_yaml(path)
    return CameraModel(
        width=int(data['image_width']),
        height=int(data['image_height']),
        camera_matrix=_matrix_data(data['camera_matrix']),
        distortion=_matrix_data(data['distortion_coefficients']).reshape(-1, 1),
        distortion_model=str(data.get('distortion_model', 'plumb_bob')),
    )


def _load_transform(path: Path) -> Transform:
    data = read_yaml(path)
    matrix_data = data.get(
        'T_camera_optical_from_lidar', data.get('extrinsic_matrix')
    )
    if matrix_data is None:
        raise ValueError('Extrinsic artifact has no camera-from-LiDAR matrix')
    matrix = np.asarray(matrix_data, dtype=np.float64).reshape(4, 4)
    return Transform(
        rotation=matrix[:3, :3],
        translation=matrix[:3, 3],
        source_frame=str(data['source_frame']),
        target_frame=str(data['target_frame']),
    )


def _run_for_intrinsic_path(root: Path, path: Path) -> str | None:
    resolved = path.resolve()
    for run in discover_calibration_runs(root):
        if run.manifest.get('kind') != 'intrinsic':
            continue
        candidate = run.directory / str(run.manifest.get('intrinsic_artifact'))
        if candidate.resolve() == resolved:
            return str(run.manifest.get('run_id'))
    return None


def load_projection_bundle(
    root: Path,
    camera_name: str,
    alternate_intrinsic: str | None = None,
) -> ProjectionBundle:
    """Load one accepted extrinsic and its exact manifest-bound intrinsic."""
    run = load_latest_run(root, camera_name, 'extrinsic')
    extrinsic_path = bound_artifact(
        run, 'extrinsic_artifact', 'extrinsic_sha256'
    )
    bound_intrinsic = bound_artifact(
        run, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    warning = ''
    intrinsic_path = bound_intrinsic
    intrinsic_run_id = _run_for_intrinsic_path(root, bound_intrinsic)
    if alternate_intrinsic:
        intrinsic_path = Path(alternate_intrinsic).resolve()
        warning = 'DIAGNOSTIC INTRINSIC/EXTRINSIC MISMATCH'
        intrinsic_run_id = _run_for_intrinsic_path(root, intrinsic_path)
    return ProjectionBundle(
        camera=_load_camera_model(intrinsic_path),
        transform=_load_transform(extrinsic_path),
        extrinsic_run_id=str(run.manifest['run_id']),
        intrinsic_run_id=intrinsic_run_id,
        intrinsic_path=intrinsic_path,
        extrinsic_path=extrinsic_path,
        warning=warning,
    )


def diagnostic_session_directory(
    root: Path,
    camera_name: str,
    subdirectory: str = 'diagnostics',
) -> Path:
    """Return a timestamped non-authoritative diagnostic session path."""
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S%f')
    return root / subdirectory / f'{stamp}_{camera_name}'


def capture_snapshot(args: argparse.Namespace) -> Path:
    """Capture, validate, persist, and baseline-render one synchronized pair."""
    configs = load_config_set(
        args.sensors_config,
        args.calibration_config,
        calib_dir=args.calib_dir,
    )
    root = Path(calibration_root(configs.sensors))
    bundle = load_projection_bundle(root, args.camera, args.intrinsic)
    settings = configs.calibration.get('projection_diagnostic', {})
    timeout = (
        float(args.timeout_sec)
        if args.timeout_sec is not None
        else float(settings.get('sync_timeout_sec', 10.0))
    )
    session_dir = (
        Path(args.session_dir)
        if args.session_dir else diagnostic_session_directory(
            root,
            args.camera,
            str(settings.get('snapshot_subdir', 'diagnostics')),
        )
    )
    initialized_here = not rclpy.ok()
    if initialized_here:
        rclpy.init(args=None)
    try:
        synchronized = wait_for_synced_sample(
            configs.sensors,
            args.camera,
            timeout,
            lidar_topic=args.lidar_topic,
        )
        if synchronized is None:
            raise TimeoutError(
                f'No synchronized image/cloud pair arrived within {timeout:.1f}s'
            )
    finally:
        if initialized_here and rclpy.ok():
            rclpy.shutdown()

    image = synchronized.image
    cloud = synchronized.cloud
    require_projection_frames(
        bundle.transform,
        image_frame=image.frame_id,
        cloud_frame=cloud.frame_id,
    )
    height, width = image.image_bgr.shape[:2]
    if (width, height) != (bundle.camera.width, bundle.camera.height):
        raise ValueError(
            f'Live image {(width, height)} does not match intrinsic '
            f'{(bundle.camera.width, bundle.camera.height)}'
        )
    transport, image_topic = configured_image_topic(
        configs.sensors, args.camera
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = bundle.transform.rotation
    matrix[:3, 3] = bundle.transform.translation
    metadata = {
        'kind': 'projection_diagnostic_snapshot',
        'camera': args.camera,
        'image': {
            'artifact': 'image.png',
            'topic': image_topic,
            'transport': transport,
            'encoding': image.encoding,
            'frame_id': image.frame_id,
            'stamp_sec': image.stamp_sec,
            'size': [width, height],
        },
        'cloud': {
            'artifact': 'cloud.npz',
            'topic': args.lidar_topic,
            'frame_id': cloud.frame_id,
            'stamp_sec': cloud.stamp_sec,
            'point_count': int(len(cloud.points_xyz)),
            'fields': sorted(
                name for name in cloud.fields if name not in {'x', 'y', 'z'}
            ),
        },
        'stamp_delta_sec': abs(image.stamp_sec - cloud.stamp_sec),
        'camera_matrix': bundle.camera.camera_matrix.tolist(),
        'distortion_coefficients': bundle.camera.distortion.reshape(-1).tolist(),
        'distortion_model': bundle.camera.distortion_model,
        'T_camera_optical_from_lidar': matrix.tolist(),
        'source_frame': bundle.transform.source_frame,
        'target_frame': bundle.transform.target_frame,
        'extrinsic_run_id': bundle.extrinsic_run_id,
        'intrinsic_run_id': bundle.intrinsic_run_id,
        'intrinsic_path': str(bundle.intrinsic_path),
        'extrinsic_path': str(bundle.extrinsic_path),
        'warning': bundle.warning,
        'deskew_applied': False,
    }
    _persist_snapshot(
        session_dir,
        image.image_bgr,
        cloud.points_xyz,
        cloud.fields,
        metadata,
        render_baseline=not args.no_baseline_render,
    )
    return session_dir


def _persist_snapshot(
    final_directory: Path,
    image_bgr: np.ndarray,
    points_xyz: np.ndarray,
    fields: dict[str, np.ndarray],
    metadata: dict[str, Any],
    *,
    render_baseline: bool,
) -> None:
    """Atomically publish one complete non-authoritative diagnostic session."""
    final_directory.parent.mkdir(parents=True, exist_ok=True)
    if final_directory.exists():
        raise FileExistsError(f'Diagnostic session already exists: {final_directory}')
    temporary = Path(tempfile.mkdtemp(
        prefix=f'.{final_directory.name}.',
        dir=final_directory.parent,
    ))
    try:
        image_path = temporary / 'image.png'
        if not cv2.imwrite(str(image_path), image_bgr):
            raise OSError(f'Failed to write {image_path}')
        cloud_payload = {'points_xyz': np.asarray(points_xyz)}
        cloud_payload.update({
            f'field_{name}': np.asarray(value)
            for name, value in fields.items()
            if name not in {'x', 'y', 'z'}
        })
        np.savez_compressed(temporary / 'cloud.npz', **cloud_payload)
        write_yaml(temporary / 'snapshot.yaml', metadata)
        if render_baseline:
            render_baseline_artifacts(load_snapshot(temporary))
        os.replace(temporary, final_directory)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_snapshot(directory: str | Path) -> DiagnosticSnapshot:
    """Decode a stored snapshot once at the offline-viewer boundary."""
    session_dir = Path(directory)
    metadata = read_yaml(session_dir / 'snapshot.yaml')
    image = cv2.imread(str(session_dir / metadata['image']['artifact']))
    if image is None:
        raise ValueError('Snapshot image cannot be decoded')
    with np.load(session_dir / metadata['cloud']['artifact']) as cloud_data:
        points = np.asarray(cloud_data['points_xyz'], dtype=np.float64)
        fields = {
            name.removeprefix('field_'): np.asarray(cloud_data[name])
            for name in cloud_data.files if name.startswith('field_')
        }
    camera = CameraModel(
        width=int(metadata['image']['size'][0]),
        height=int(metadata['image']['size'][1]),
        camera_matrix=np.asarray(metadata['camera_matrix'], dtype=np.float64),
        distortion=np.asarray(
            metadata['distortion_coefficients'], dtype=np.float64
        ).reshape(-1, 1),
        distortion_model=str(metadata.get('distortion_model', 'plumb_bob')),
    )
    matrix = np.asarray(
        metadata['T_camera_optical_from_lidar'], dtype=np.float64
    ).reshape(4, 4)
    transform = Transform(
        rotation=matrix[:3, :3],
        translation=matrix[:3, 3],
        source_frame=str(metadata['source_frame']),
        target_frame=str(metadata['target_frame']),
    )
    return DiagnosticSnapshot(
        directory=session_dir,
        image_bgr=image,
        points_xyz=points,
        fields=fields,
        camera=camera,
        transform=transform,
        metadata=metadata,
    )


def analyze_snapshot(
    snapshot: DiagnosticSnapshot,
    camera: CameraModel | None = None,
    *,
    min_depth_m: float = 0.2,
) -> dict[str, Any]:
    """Compute every projection stage from one fixed point cloud."""
    selected_camera = camera or snapshot.camera
    points_camera = snapshot.transform.transform_points(snapshot.points_xyz)
    depth = points_camera[:, 2]
    finite = np.isfinite(points_camera).all(axis=1)
    positive = finite & (depth > min_depth_m)
    safe = points_camera[positive]
    source_indices = np.flatnonzero(positive)
    normalized = safe[:, :2] / safe[:, 2:3]
    distorted = distort_normalized(normalized, selected_camera.distortion)
    ideal_uv = normalized_to_pixels(normalized, selected_camera)
    distorted_uv = normalized_to_pixels(distorted, selected_camera)
    determinants = jacobian_determinant(
        normalized, selected_camera.distortion
    )
    radius = np.linalg.norm(normalized, axis=1)
    scales = radial_scale(radius, selected_camera.distortion)
    inside = (
        (distorted_uv[:, 0] >= 0)
        & (distorted_uv[:, 0] < selected_camera.width)
        & (distorted_uv[:, 1] >= 0)
        & (distorted_uv[:, 1] < selected_camera.height)
    )
    physical = analyze_full_frame_distortion(selected_camera)
    lidar_ratios, lidar_sectors = boundary_normalized_points(
        distorted_uv, (selected_camera.width, selected_camera.height)
    )
    calibration_ratios, calibration_sectors = _calibration_corner_support(
        snapshot
    )
    outside_support_count = None
    outside_support_ratio = None
    if len(calibration_ratios):
        sector_limits = np.zeros(8, dtype=np.float64)
        for sector in range(8):
            supported = calibration_ratios[calibration_sectors == sector]
            if len(supported):
                sector_limits[sector] = float(np.max(supported))
        outside_support = lidar_ratios > sector_limits[lidar_sectors]
        outside_support_count = int(np.count_nonzero(outside_support))
        outside_support_ratio = float(np.mean(outside_support))
    return {
        'camera': selected_camera,
        'physical': physical,
        'points_camera': points_camera,
        'depth': depth,
        'source_indices': source_indices,
        'normalized': normalized,
        'ideal_uv': ideal_uv,
        'distorted_uv': distorted_uv,
        'det_j': determinants,
        'radius': radius,
        'radial_scale': scales,
        'inside': inside,
        'stats': {
            'total_points': int(len(points_camera)),
            'nonfinite_points': int(np.count_nonzero(~finite)),
            'z_nonpositive_or_near': int(np.count_nonzero(finite & ~positive)),
            'projectable_points': int(np.count_nonzero(positive)),
            'visible_points': int(np.count_nonzero(inside)),
            'outside_image_points': int(np.count_nonzero(~inside)),
            'fold_region_points': int(np.count_nonzero(determinants <= 0.0)),
            'min_det_j': float(np.min(determinants)) if len(determinants) else None,
            'max_det_j': float(np.max(determinants)) if len(determinants) else None,
            'min_radial_scale': (
                float(np.min(scales)) if len(scales) else None
            ),
            'max_radial_scale': (
                float(np.max(scales)) if len(scales) else None
            ),
            'outside_calibration_support_points': outside_support_count,
            'outside_calibration_support_ratio': outside_support_ratio,
        },
    }


def _sample_indices(count: int, maximum: int = 40000) -> np.ndarray:
    if count <= maximum:
        return np.arange(count)
    stride = int(math.ceil(count / float(maximum)))
    return np.arange(0, count, stride)


def _draw_points(
    image: np.ndarray,
    uv: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    output = image.copy()
    if not len(uv):
        return output
    selected = _sample_indices(len(uv))
    pixels = np.round(uv[selected]).astype(np.int32)
    values = values[selected]
    inside = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < output.shape[1])
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < output.shape[0])
    )
    pixels = pixels[inside]
    values = values[inside]
    normalized = np.clip((values + 0.2) / 1.2, 0.0, 1.0)
    keys = np.rint((1.0 - normalized) * 255).astype(np.uint8).reshape(-1, 1)
    colors = cv2.applyColorMap(keys, cv2.COLORMAP_TURBO).reshape(-1, 3)
    colors[values < 0.0] = (40, 40, 255)
    for x_offset, y_offset in (
        (0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)
    ):
        x_pos = pixels[:, 0] + x_offset
        y_pos = pixels[:, 1] + y_offset
        valid = (
            (x_pos >= 0) & (x_pos < output.shape[1])
            & (y_pos >= 0) & (y_pos < output.shape[0])
        )
        output[y_pos[valid], x_pos[valid]] = colors[valid]
    return output


def _draw_ring_lines(
    image: np.ndarray,
    snapshot: DiagnosticSnapshot,
    analysis: dict[str, Any],
) -> tuple[np.ndarray, bool]:
    rings = snapshot.fields.get('ring')
    if rings is None:
        return image, False
    output = image.copy()
    source_indices = analysis['source_indices']
    projected_rings = np.asarray(rings)[source_indices]
    points = snapshot.points_xyz[source_indices]
    uv = analysis['distorted_uv']
    inside = analysis['inside']
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    for ring in np.unique(projected_rings):
        members = np.flatnonzero((projected_rings == ring) & inside)
        if len(members) < 2:
            continue
        order = members[np.argsort(azimuth[members])]
        for first, second in zip(order[:-1], order[1:]):
            if abs(float(azimuth[second] - azimuth[first])) > 0.08:
                continue
            cv2.line(
                output,
                tuple(np.round(uv[first]).astype(int)),
                tuple(np.round(uv[second]).astype(int)),
                (0, 210, 255),
                1,
                cv2.LINE_AA,
            )
    return output, True


def render_projection_overlay(
    snapshot: DiagnosticSnapshot,
    analysis: dict[str, Any],
    selected_index: int | None = None,
) -> np.ndarray:
    """Render current-D points, fold colors, and original ring topology."""
    overlay = _draw_points(
        snapshot.image_bgr,
        analysis['distorted_uv'],
        analysis['det_j'],
    )
    overlay, has_ring = _draw_ring_lines(overlay, snapshot, analysis)
    vector_candidates = np.flatnonzero(analysis['inside'])
    if len(vector_candidates):
        vector_candidates = vector_candidates[
            _sample_indices(len(vector_candidates), 80)
        ]
        for index in vector_candidates:
            ideal = tuple(np.round(analysis['ideal_uv'][index]).astype(int))
            distorted = tuple(
                np.round(analysis['distorted_uv'][index]).astype(int)
            )
            if (
                0 <= ideal[0] < overlay.shape[1]
                and 0 <= ideal[1] < overlay.shape[0]
            ):
                cv2.line(
                    overlay, ideal, distorted, (255, 160, 40), 1,
                    cv2.LINE_AA,
                )
    if selected_index is not None and 0 <= selected_index < len(
        analysis['distorted_uv']
    ):
        uv = analysis['distorted_uv'][selected_index]
        ideal = analysis['ideal_uv'][selected_index]
        point = analysis['points_camera'][
            analysis['source_indices'][selected_index]
        ]
        center = tuple(np.round(uv).astype(int))
        cv2.circle(overlay, center, 9, (0, 255, 255), 2, cv2.LINE_AA)
        detail_lines = (
            f'XYZc {point[0]:.2f} {point[1]:.2f} {point[2]:.2f} m',
            f'r {analysis["radius"][selected_index]:.4f} | scale '
            f'{analysis["radial_scale"][selected_index]:.4f} | detJ '
            f'{analysis["det_j"][selected_index]:.4f}',
            f'ideal ({ideal[0]:.1f},{ideal[1]:.1f}) -> '
            f'D ({uv[0]:.1f},{uv[1]:.1f})',
        )
        for line_index, line in enumerate(detail_lines):
            cv2.putText(
                overlay, line, (12, overlay.shape[0] - 60 + line_index * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1,
                cv2.LINE_AA,
            )
    cv2.putText(
        overlay,
        'current D | det(J) colors | ring lines' if has_ring
        else 'current D | det(J) colors | ring unavailable',
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def render_abc_comparison(
    snapshot: DiagnosticSnapshot,
    analysis: dict[str, Any],
) -> np.ndarray:
    """Compare ideal raw, current-D raw, and rectified-domain projections."""
    camera = analysis['camera']
    ideal = _draw_points(
        snapshot.image_bgr, analysis['ideal_uv'], analysis['det_j']
    )
    current = _draw_points(
        snapshot.image_bgr, analysis['distorted_uv'], analysis['det_j']
    )
    new_matrix, _roi = cv2.getOptimalNewCameraMatrix(
        camera.camera_matrix,
        camera.distortion,
        (camera.width, camera.height),
        0.0,
    )
    rectified = cv2.undistort(
        snapshot.image_bgr,
        camera.camera_matrix,
        camera.distortion,
        None,
        new_matrix,
    )
    rectified_camera = CameraModel(
        camera.width,
        camera.height,
        new_matrix,
        np.zeros((5, 1), dtype=np.float64),
    )
    rectified_uv = normalized_to_pixels(
        analysis['normalized'], rectified_camera
    )
    rectified = _draw_points(rectified, rectified_uv, analysis['det_j'])
    labels = ('A raw + D=0', 'B raw + current D', 'C rectified + D=0')
    panels = []
    for label, panel in zip(labels, (ideal, current, rectified)):
        resized = cv2.resize(panel, (400, 300))
        cv2.putText(
            resized, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2, cv2.LINE_AA,
        )
        panels.append(resized)
    return np.hstack(panels)


def _calibration_corner_support(
    snapshot: DiagnosticSnapshot,
) -> tuple[np.ndarray, np.ndarray]:
    """Load observed corner support from the bound intrinsic when available."""
    path = Path(str(snapshot.metadata.get('intrinsic_path', ''))).parent
    observation_path = path / 'observations.npz'
    if not observation_path.exists():
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )
    with np.load(observation_path) as observations:
        corners = np.asarray(observations['corners'], dtype=np.float64)
    return boundary_normalized_points(
        corners, (snapshot.camera.width, snapshot.camera.height)
    )


def render_support_comparison(
    snapshot: DiagnosticSnapshot,
    analysis: dict[str, Any],
    size: tuple[int, int] = (800, 600),
) -> np.ndarray:
    """Compare calibration corner support with current LiDAR projection use."""
    width, height = size
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    calibration, _calibration_sectors = _calibration_corner_support(snapshot)
    lidar, _sectors = boundary_normalized_points(
        analysis['distorted_uv'],
        (analysis['camera'].width, analysis['camera'].height),
    )
    bins = np.linspace(0.0, 1.2, 31)
    lidar_hist, _edges = np.histogram(lidar, bins=bins)
    calib_hist, _edges = np.histogram(calibration, bins=bins)
    maximum = max(int(lidar_hist.max()), int(calib_hist.max()), 1)
    left, right = 55, width - 25
    top, bottom = 70, height - 70
    for index in range(len(bins) - 1):
        x0 = int(left + index / (len(bins) - 1) * (right - left))
        x1 = int(left + (index + 1) / (len(bins) - 1) * (right - left))
        lidar_y = int(bottom - lidar_hist[index] / maximum * (bottom - top))
        calib_y = int(bottom - calib_hist[index] / maximum * (bottom - top))
        cv2.rectangle(canvas, (x0, lidar_y), (x1 - 1, bottom), (50, 80, 230), -1)
        cv2.rectangle(canvas, (x0, calib_y), (x1 - 1, bottom), (230, 160, 40), 2)
    cv2.putText(
        canvas,
        'boundary rho: LiDAR red fill / calibration corners blue outline',
        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
        (240, 240, 240), 1, cv2.LINE_AA,
    )
    note = (
        f'calibration corners {len(calibration)}'
        if len(calibration) else 'calibration observations unavailable for old run'
    )
    cv2.putText(
        canvas, note, (20, 54), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (0, 190, 255), 1, cv2.LINE_AA,
    )
    return canvas


def compose_diagnostic_view(
    snapshot: DiagnosticSnapshot,
    camera: CameraModel | None = None,
    selected_index: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the four-panel fixed-snapshot workbench."""
    analysis = analyze_snapshot(snapshot, camera)
    overlay = cv2.resize(
        render_projection_overlay(snapshot, analysis, selected_index), (600, 450)
    )
    abc = cv2.resize(render_abc_comparison(snapshot, analysis), (600, 450))
    grid = cv2.resize(
        render_distortion_grid(analysis['camera'], analysis['physical']),
        (300, 450),
    )
    jacobian = cv2.resize(
        render_jacobian_heatmap(analysis['camera'], analysis['physical']),
        (300, 450),
    )
    field = np.hstack((grid, jacobian))
    radial = cv2.resize(
        render_radial_diagnostics(analysis['camera'], analysis['physical']),
        (300, 450),
    )
    support = cv2.resize(
        render_support_comparison(snapshot, analysis), (300, 450)
    )
    diagnostics = np.hstack((radial, support))
    composite = np.vstack((np.hstack((overlay, abc)), np.hstack((field, diagnostics))))
    stats = analysis['stats']
    summary_lines = (
        f'image {snapshot.metadata["image"]["stamp_sec"]:.6f} | '
        f'cloud {snapshot.metadata["cloud"]["stamp_sec"]:.6f} | '
        f'dt {snapshot.metadata["stamp_delta_sec"] * 1000.0:.1f} ms',
        f'points total {stats["total_points"]} | visible '
        f'{stats["visible_points"]} | outside {stats["outside_image_points"]} | '
        f'Z invalid {stats["z_nonpositive_or_near"]} | fold '
        f'{stats["fold_region_points"]}',
        (
            'outside calibration support unavailable'
            if stats['outside_calibration_support_ratio'] is None else
            f'outside calibration support '
            f'{stats["outside_calibration_support_ratio"] * 100.0:.1f}% '
            f'({stats["outside_calibration_support_points"]} points)'
        ),
    )
    for index, line in enumerate(summary_lines):
        cv2.putText(
            composite, line, (20, 25 + index * 23),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2,
            cv2.LINE_AA,
        )
    warning = str(snapshot.metadata.get('warning', ''))
    if warning:
        cv2.putText(
            composite, warning, (20, composite.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 255), 2,
            cv2.LINE_AA,
        )
    return composite, analysis


def _report(snapshot: DiagnosticSnapshot, analysis: dict[str, Any]) -> dict[str, Any]:
    return {
        'kind': 'projection_diagnostic_report',
        'baseline_only': True,
        'image_stamp_sec': snapshot.metadata['image']['stamp_sec'],
        'cloud_stamp_sec': snapshot.metadata['cloud']['stamp_sec'],
        'stamp_delta_sec': snapshot.metadata['stamp_delta_sec'],
        'warning': snapshot.metadata.get('warning', ''),
        'deskew_applied': False,
        'stats': analysis['stats'],
        'physical_validity': analysis['physical'].as_yaml(),
        'ring_topology_available': 'ring' in snapshot.fields,
    }


def render_baseline_artifacts(snapshot: DiagnosticSnapshot) -> dict[str, Path]:
    """Persist only the immutable baseline K/D diagnostic renderings."""
    baseline = snapshot.directory / 'baseline'
    baseline.mkdir(parents=True, exist_ok=True)
    analysis = analyze_snapshot(snapshot)
    projection_overlay = render_projection_overlay(snapshot, analysis)
    images = {
        'projection_overlay.png': projection_overlay,
        'ring_topology.png': projection_overlay,
        'ideal_current_rectified.png': render_abc_comparison(snapshot, analysis),
        'distortion_grid.png': render_distortion_grid(
            snapshot.camera, analysis['physical']
        ),
        'jacobian_heatmap.png': render_jacobian_heatmap(
            snapshot.camera, analysis['physical']
        ),
        'radial_curve.png': render_radial_diagnostics(
            snapshot.camera, analysis['physical']
        ),
        'calibration_vs_lidar_support.png': render_support_comparison(
            snapshot, analysis
        ),
    }
    paths = {}
    for name, image in images.items():
        path = baseline / name
        if not cv2.imwrite(str(path), image):
            raise OSError(f'Failed to write {path}')
        paths[name] = path
    write_yaml(snapshot.directory / 'report.yaml', _report(snapshot, analysis))
    return paths


def _camera_from_trackbar(snapshot: DiagnosticSnapshot, values: tuple[int, ...]) -> CameraModel:
    baseline = snapshot.camera
    matrix = baseline.camera_matrix.copy()
    distortion = baseline.distortion.reshape(-1).copy()
    while len(distortion) < 5:
        distortion = np.append(distortion, 0.0)
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = values
    matrix[0, 0] *= 0.8 + fx / 1000.0 * 0.4
    matrix[1, 1] *= 0.8 + fy / 1000.0 * 0.4
    matrix[0, 2] += (cx - 500) / 500.0 * baseline.width * 0.10
    matrix[1, 2] += (cy - 500) / 500.0 * baseline.height * 0.10
    distortion[0] += (k1 - 500) / 500.0 * 0.5
    distortion[1] += (k2 - 500) / 500.0 * 0.5
    distortion[2] += (p1 - 500) / 500.0 * 0.02
    distortion[3] += (p2 - 500) / 500.0 * 0.02
    distortion[4] += (k3 - 500) / 500.0 * 0.5
    return CameraModel(
        baseline.width,
        baseline.height,
        matrix,
        distortion.reshape(-1, 1),
    )


def _show_open3d(
    snapshot: DiagnosticSnapshot,
    analysis: dict[str, Any],
    selected_index: int | None = None,
) -> None:
    """Show cloud, frustum, Z=1 distortion displacement, and a sample ray."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError('Open3D is not installed') from exc
    cloud = o3d.geometry.PointCloud()
    points = analysis['points_camera']
    selected = _sample_indices(len(points), 100000)
    cloud.points = o3d.utility.Vector3dVector(points[selected])
    depth = np.linalg.norm(points[selected], axis=1)
    depth_scale = max(float(np.percentile(depth, 95)), 1.0) if len(depth) else 1.0
    colors = np.zeros((len(selected), 3), dtype=np.float64)
    colors[:, 0] = np.clip(depth / depth_scale, 0.0, 1.0)
    colors[:, 1] = 1.0 - colors[:, 0]
    colors[:, 2] = 0.25
    cloud.colors = o3d.utility.Vector3dVector(colors)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    camera = analysis['camera']
    matrix = camera.camera_matrix
    boundary_pixels = np.array([
        [0.0, 0.0],
        [camera.width - 1.0, 0.0],
        [camera.width - 1.0, camera.height - 1.0],
        [0.0, camera.height - 1.0],
    ])
    boundary_xy = np.column_stack((
        (boundary_pixels[:, 0] - matrix[0, 2]) / matrix[0, 0],
        (boundary_pixels[:, 1] - matrix[1, 2]) / matrix[1, 1],
    ))
    plane_points = np.vstack((
        np.zeros((1, 3)),
        np.column_stack((boundary_xy, np.ones(4))),
    ))
    frustum_lines = np.array([
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1],
    ], dtype=np.int32)
    frustum = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(plane_points),
        lines=o3d.utility.Vector2iVector(frustum_lines),
    )
    frustum.colors = o3d.utility.Vector3dVector(
        np.tile(np.array([[0.1, 0.8, 1.0]]), (len(frustum_lines), 1))
    )

    grid_u, grid_v = np.meshgrid(
        np.linspace(0.0, camera.width - 1.0, 13),
        np.linspace(0.0, camera.height - 1.0, 9),
    )
    ideal_xy = np.column_stack((
        (grid_u.reshape(-1) - matrix[0, 2]) / matrix[0, 0],
        (grid_v.reshape(-1) - matrix[1, 2]) / matrix[1, 1],
    ))
    distorted_xy = distort_normalized(ideal_xy, camera.distortion)
    ideal_plane = np.column_stack((ideal_xy, np.ones(len(ideal_xy))))
    distorted_plane = np.column_stack((
        distorted_xy, np.ones(len(distorted_xy))
    ))
    displacement_points = np.vstack((ideal_plane, distorted_plane))
    count = len(ideal_plane)
    displacement_lines = np.column_stack((
        np.arange(count, dtype=np.int32),
        np.arange(count, dtype=np.int32) + count,
    ))
    displacement = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(displacement_points),
        lines=o3d.utility.Vector2iVector(displacement_lines),
    )
    displacement.colors = o3d.utility.Vector3dVector(
        np.tile(np.array([[1.0, 0.25, 0.15]]), (count, 1))
    )

    geometries = [cloud, axes, frustum, displacement]
    projectable = analysis['points_camera'][analysis['source_indices']]
    if len(projectable):
        ray_index = selected_index
        if ray_index is None or not 0 <= ray_index < len(projectable):
            ray_index = int(np.argmin(np.linalg.norm(
                analysis['normalized'], axis=1
            )))
        sample_point = projectable[ray_index]
        ray = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(np.vstack((
                np.zeros(3), sample_point
            ))),
            lines=o3d.utility.Vector2iVector(np.array([[0, 1]])),
        )
        ray.colors = o3d.utility.Vector3dVector(np.array([[1.0, 1.0, 0.0]]))
        geometries.append(ray)
    o3d.visualization.draw_geometries(
        geometries,
        window_name='the_calibrator diagnostic 3D (Z=1 is visualization)',
    )


def _temporary_camera_text(camera: CameraModel) -> tuple[str, str]:
    """Return compact K/D lines for the current non-persistent sliders."""
    matrix = camera.camera_matrix
    distortion = camera.distortion.reshape(-1)
    return (
        f'K fx={matrix[0, 0]:.2f} fy={matrix[1, 1]:.2f} '
        f'cx={matrix[0, 2]:.2f} cy={matrix[1, 2]:.2f}',
        'D ' + ' '.join(
            f'{name}={value:.5f}'
            for name, value in zip(
                ('k1', 'k2', 'p1', 'p2', 'k3'), distortion[:5]
            )
        ),
    )


def run_viewer(snapshot: DiagnosticSnapshot) -> None:
    """Run non-persistent K/D exploration on one fixed snapshot."""
    window = 'the_calibrator projection diagnostic'
    controls = 'the_calibrator temporary K/D controls'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.namedWindow(controls, cv2.WINDOW_NORMAL)
    names = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3')
    for name in names:
        cv2.createTrackbar(name, controls, 500, 1000, lambda _value: None)
    previous = None
    analysis = None
    state: dict[str, int | None] = {'selected_index': None}

    def select_point(event, x_pos, y_pos, _flags, _parameter) -> None:
        """Select the nearest visible projection in the top-left panel."""
        nonlocal previous
        if event != cv2.EVENT_LBUTTONDOWN or analysis is None:
            return
        if not (0 <= x_pos < 600 and 0 <= y_pos < 450):
            return
        uv = analysis['distorted_uv'].copy()
        uv[:, 0] *= 600.0 / snapshot.camera.width
        uv[:, 1] *= 450.0 / snapshot.camera.height
        visible = np.flatnonzero(analysis['inside'])
        if not len(visible):
            return
        distances = np.linalg.norm(
            uv[visible] - np.array([x_pos, y_pos], dtype=np.float64), axis=1
        )
        nearest = int(visible[int(np.argmin(distances))])
        if float(np.min(distances)) <= 18.0:
            state['selected_index'] = nearest
            previous = None

    cv2.setMouseCallback(window, select_point)
    while True:
        values = tuple(cv2.getTrackbarPos(name, controls) for name in names)
        if values != previous:
            camera = _camera_from_trackbar(snapshot, values)
            composite, analysis = compose_diagnostic_view(
                snapshot, camera, state['selected_index']
            )
            for index, line in enumerate(_temporary_camera_text(camera)):
                cv2.putText(
                    composite, line, (20, 98 + index * 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2,
                    cv2.LINE_AA,
                )
            if values != (500,) * len(names):
                cv2.putText(
                    composite,
                    'UNSAVED DIAGNOSTIC OVERRIDE',
                    (20, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (20, 20, 255), 2, cv2.LINE_AA,
                )
            cv2.imshow(window, composite)
            previous = values
        key = cv2.waitKeyEx(30)
        if key in (27, ord('q')):
            break
        if key == ord('r'):
            for name in names:
                cv2.setTrackbarPos(name, controls, 500)
        if key == ord('3') and analysis is not None:
            _show_open3d(snapshot, analysis, state['selected_index'])
    cv2.destroyWindow(window)
    cv2.destroyWindow(controls)


def main(argv: list[str] | None = None) -> int:
    """Capture or view a fixed projection diagnostic session."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command == 'capture':
        directory = capture_snapshot(args)
        print(directory)
        return 0
    snapshot = load_snapshot(args.session_dir)
    if args.no_gui:
        render_baseline_artifacts(snapshot)
        return 0
    run_viewer(snapshot)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
