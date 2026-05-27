"""Manual 2D/3D correspondence picker."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    correspondence_to_dict,
)
from the_calibrator.config.loader import load_config_set
from the_calibrator.pointcloud.pcd_io import read_pcd_ascii
from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.snapshot import snapshot_paths
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--sample-dir', default=None)
    parser.add_argument('--image-path', default=None)
    parser.add_argument('--cloud-path', default=None)
    parser.add_argument('--output', default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _paths_from_latest_sample(args: argparse.Namespace, sensors_config: dict):
    """Resolve image and cloud paths from the latest saved sample."""
    if args.sample_dir:
        sample_dir = Path(args.sample_dir)
        current_dir = (
            sample_dir if (sample_dir / 'index.yaml').exists()
            else SessionManager.from_config(
                sensors_config, base_dir=sample_dir
            ).current_dir
        )
    else:
        current_dir = SessionManager.from_config(sensors_config).current_dir
    index_path = current_dir / 'index.yaml'
    index = read_yaml(index_path).get('snapshots', [])
    if not index:
        raise FileNotFoundError(f'No snapshots found in {index_path}')
    paths = snapshot_paths(index[-1], current_dir)
    return paths[args.camera], paths['cloud'], current_dir


def _output_path(args: argparse.Namespace, current_dir: Path,
                 sensors_config: dict) -> Path:
    """Resolve correspondence output path."""
    if args.output:
        return Path(args.output)
    if current_dir:
        return current_dir / f'{args.camera}_correspondences.yaml'
    storage = sensors_config.get('storage', {})
    root = Path(storage.get('root_dir', 'calib_data'))
    current = storage.get('current_dir_name', 'current')
    return root / str(current) / f'{args.camera}_correspondences.yaml'


def _pick_image_points(image_path: Path) -> list[tuple[float, float]]:
    """Pick image points with OpenCV mouse clicks."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Failed to read image: {image_path}')
    points: list[tuple[float, float]] = []
    window = 'Pick image points: left click add, u undo, q/esc finish'

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((float(x), float(y)))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            display = image.copy()
            for idx, (u, v) in enumerate(points, start=1):
                cv2.circle(display, (int(u), int(v)), 5, (0, 0, 255), -1)
                cv2.putText(display, str(idx), (int(u) + 8, int(v) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(10) & 0xFF
            if key == ord('u') and points:
                points.pop()
            elif key in (27, ord('q'), 13):
                return points
    finally:
        cv2.destroyWindow(window)


def _pick_cloud_points(cloud_path: Path) -> list[tuple[float, float, float]]:
    """Pick point-cloud points with Open3D VisualizerWithEditing."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError('open3d is required for point-cloud picking') from exc
    pcd = o3d.io.read_point_cloud(str(cloud_path))
    if pcd.is_empty():
        points, _fields = read_pcd_ascii(cloud_path)
        pcd.points = o3d.utility.Vector3dVector(points)
    if pcd.is_empty():
        raise ValueError(f'Point cloud is empty: {cloud_path}')
    print('Open3D: shift + left click selects points, q/esc finishes.')
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window('Pick LiDAR points', width=1280, height=720)
    vis.add_geometry(pcd)
    render = vis.get_render_option()
    render.point_size = 2.0
    vis.run()
    vis.destroy_window()
    cloud = np.asarray(pcd.points)
    return [
        (float(cloud[idx, 0]), float(cloud[idx, 1]), float(cloud[idx, 2]))
        for idx in vis.get_picked_points()
    ]


def main(argv: list[str] | None = None) -> int:
    """Run manual image/cloud correspondence picking."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(sensors_path=args.sensors_config)
    current_dir = None
    if args.image_path and args.cloud_path:
        image_path = Path(args.image_path)
        cloud_path = Path(args.cloud_path)
    else:
        image_path, cloud_path, current_dir = _paths_from_latest_sample(
            args, configs.sensors
        )
    output = _output_path(args, current_dir, configs.sensors)
    image_points = _pick_image_points(image_path)
    cloud_points = _pick_cloud_points(cloud_path)
    count = min(len(image_points), len(cloud_points))
    correspondences = [
        Correspondence(
            id=idx + 1,
            image_uv=image_points[idx],
            lidar_xyz=cloud_points[idx],
            source='manual',
        )
        for idx in range(count)
    ]
    write_yaml(output, {
        'camera': args.camera,
        'image_path': str(image_path),
        'cloud_path': str(cloud_path),
        'correspondences': [
            correspondence_to_dict(item) for item in correspondences
        ],
    })
    print(f'Wrote {count} correspondences to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
