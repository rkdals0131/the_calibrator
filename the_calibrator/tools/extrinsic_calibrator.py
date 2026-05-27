"""Solve camera-from-LiDAR extrinsics from picked correspondences."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from the_calibrator.calibration.extrinsic import (
    correspondence_from_dict,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel, reprojection_errors
from the_calibrator.config.loader import load_config_set
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--intrinsic', default=None)
    parser.add_argument('--correspondences', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--min-correspondences', type=int, default=6)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _current_dir(sensors_config: dict) -> Path:
    """Return the current calibration data directory."""
    storage = sensors_config.get('storage', {})
    return Path(storage.get('root_dir', 'calib_data')) / str(
        storage.get('current_dir_name', 'current')
    )


def _default_path(args: argparse.Namespace, sensors_config: dict,
                  suffix: str) -> Path:
    """Return a default current-session file path."""
    return _current_dir(sensors_config) / f'{args.camera}_{suffix}.yaml'


def _matrix_data(mapping: dict) -> np.ndarray:
    """Read a matrix from ROS camera-info style YAML."""
    rows = int(mapping.get('rows', 3))
    cols = int(mapping.get('cols', mapping.get('columns', 3)))
    return np.asarray(mapping['data'], dtype=np.float64).reshape(rows, cols)


def _camera_model(path: Path) -> CameraModel:
    """Load a CameraModel from intrinsic YAML."""
    data = read_yaml(path)
    width = int(data.get('image_width', data.get('image_size', {}).get('width', 0)))
    height = int(data.get('image_height', data.get('image_size', {}).get('height', 0)))
    matrix = _matrix_data(data['camera_matrix'])
    distortion = _matrix_data(data['distortion_coefficients']).reshape(-1, 1)
    return CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=distortion,
        distortion_model=str(data.get('distortion_model', 'plumb_bob')),
    )


def _load_correspondences(path: Path):
    """Load YAML or legacy CSV correspondences."""
    if path.suffix.lower() in {'.txt', '.csv'}:
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [float(value) for value in line.split(',')]
            if len(parts) == 5:
                rows.append({
                    'id': len(rows) + 1,
                    'image_uv': parts[:2],
                    'lidar_xyz': parts[2:],
                    'source': 'legacy_csv',
                })
        return [correspondence_from_dict(row) for row in rows]
    data = read_yaml(path)
    return [
        correspondence_from_dict(row)
        for row in data.get('correspondences', [])
    ]


def _transform_matrix(transform) -> np.ndarray:
    """Return a 4x4 homogeneous transform matrix."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = transform.rotation
    matrix[:3, 3] = transform.translation
    return matrix


def main(argv: list[str] | None = None) -> int:
    """Solve and save a camera optical frame from LiDAR transform."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(sensors_path=args.sensors_config)
    intrinsic = Path(args.intrinsic) if args.intrinsic else _default_path(
        args, configs.sensors, 'intrinsic'
    )
    correspondences_path = (
        Path(args.correspondences)
        if args.correspondences
        else _default_path(args, configs.sensors, 'correspondences')
    )
    output = Path(args.output) if args.output else _default_path(
        args, configs.sensors, 'extrinsic'
    )
    camera = _camera_model(intrinsic)
    correspondences = _load_correspondences(correspondences_path)
    transform = solve_camera_from_lidar(
        correspondences, camera, min_correspondences=args.min_correspondences
    )
    matrix = _transform_matrix(transform)
    image_uv = np.asarray([item.image_uv for item in correspondences], dtype=np.float64)
    lidar_xyz = np.asarray([item.lidar_xyz for item in correspondences],
                           dtype=np.float64)
    errors = reprojection_errors(image_uv, lidar_xyz, camera, transform)
    write_yaml(output, {
        'camera': args.camera,
        'source_frame': transform.source_frame,
        'target_frame': transform.target_frame,
        'T_camera_optical_from_lidar': matrix,
        'extrinsic_matrix': matrix,
        'correspondence_count': len(correspondences),
        'mean_reprojection_error_px': float(errors.mean()) if len(errors) else 0.0,
        'max_reprojection_error_px': float(errors.max()) if len(errors) else 0.0,
        'intrinsic_path': str(intrinsic),
        'correspondences_path': str(correspondences_path),
    })
    print(f'Extrinsic calibration saved to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
