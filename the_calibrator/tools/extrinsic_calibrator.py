"""Solve camera-from-LiDAR extrinsics from picked correspondences."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    correspondence_from_dict,
    correspondence_to_dict,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel, reprojection_errors
from the_calibrator.config.loader import load_config_set
from the_calibrator.pointcloud.pcd_io import read_pcd_ascii
from the_calibrator.ros.ros_bridge import RosBridge
from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.snapshot import (
    save_snapshot,
    snapshot_paths,
    SnapshotInput,
)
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
    parser.add_argument('--timeout-sec', type=float, default=30.0)
    parser.add_argument('--new-session', action='store_true')
    parser.add_argument('--solve-only', action='store_true')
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


def _session(config: dict, new_session: bool) -> SessionManager:
    """Open or create the calibration data session."""
    session = SessionManager.from_config(config)
    if new_session:
        session.start()
        return session
    session.current_dir.mkdir(parents=True, exist_ok=True)
    if session.index_path.exists():
        session.load_existing()
    else:
        session.index = []
        write_yaml(session.index_path, {'snapshots': session.index})
    return session


def _snapshot_from_sample(sample) -> SnapshotInput:
    """Convert a synchronized ROS sample into persistent snapshot input."""
    if sample.left is None or sample.right is None or sample.cloud is None:
        raise ValueError('Need synchronized left, right, and cloud data')
    intensity = sample.cloud.fields.get('intensity')
    return SnapshotInput(
        left_image_bgr=sample.left.image_bgr,
        right_image_bgr=sample.right.image_bgr,
        cloud_xyz=sample.cloud.points_xyz,
        cloud_intensity=intensity,
        sync_stamp_sec=max(
            sample.left.stamp_sec,
            sample.right.stamp_sec,
            sample.cloud.stamp_sec,
        ),
        left_meta={
            'frame_id': sample.left.frame_id,
            'stamp_sec': sample.left.stamp_sec,
            'encoding': sample.left.encoding,
        },
        right_meta={
            'frame_id': sample.right.frame_id,
            'stamp_sec': sample.right.stamp_sec,
            'encoding': sample.right.encoding,
        },
        cloud_meta={
            'frame_id': sample.cloud.frame_id,
            'stamp_sec': sample.cloud.stamp_sec,
        },
    )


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


def _pick_image_points_from_image(image: np.ndarray,
                                  title: str = 'Pick image points'
                                  ) -> list[tuple[float, float]]:
    """Pick image points with zoom, pan, undo, and redo."""
    points: list[tuple[float, float]] = []
    redo: list[tuple[float, float]] = []
    zoom = 1.0
    origin = [0.0, 0.0]
    dragging = False
    last_mouse = (0, 0)
    max_w = min(1280, image.shape[1])
    max_h = min(720, image.shape[0])
    window = f'{title}: wheel zoom, drag pan, u undo, r redo, q finish'

    def clamp_origin() -> None:
        visible_w = max_w / zoom
        visible_h = max_h / zoom
        origin[0] = float(np.clip(origin[0], 0, max(0.0, image.shape[1] - visible_w)))
        origin[1] = float(np.clip(origin[1], 0, max(0.0, image.shape[0] - visible_h)))

    def screen_to_image(x: int, y: int) -> tuple[float, float]:
        return origin[0] + x / zoom, origin[1] + y / zoom

    def render() -> np.ndarray:
        clamp_origin()
        x0 = int(origin[0])
        y0 = int(origin[1])
        x1 = int(min(image.shape[1], origin[0] + max_w / zoom))
        y1 = int(min(image.shape[0], origin[1] + max_h / zoom))
        crop = image[y0:y1, x0:x1]
        display = cv2.resize(crop, (max_w, max_h), interpolation=cv2.INTER_AREA)
        for idx, (u, v) in enumerate(points, start=1):
            sx = int((u - origin[0]) * zoom)
            sy = int((v - origin[1]) * zoom)
            if 0 <= sx < max_w and 0 <= sy < max_h:
                cv2.circle(display, (sx, sy), 5, (0, 0, 255), -1)
                cv2.putText(display, str(idx), (sx + 8, sy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        help_text = 'left: add  wheel: zoom  drag: pan  u/r: undo/redo  q: done'
        cv2.putText(display, help_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, lineType=cv2.LINE_AA)
        return display

    def on_mouse(event, x, y, flags, _param):
        nonlocal dragging, last_mouse, zoom
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append(screen_to_image(x, y))
            redo.clear()
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            dragging = True
            last_mouse = (x, y)
        elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            dragging = False
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            dx = x - last_mouse[0]
            dy = y - last_mouse[1]
            origin[0] -= dx / zoom
            origin[1] -= dy / zoom
            last_mouse = (x, y)
            clamp_origin()
        elif event == cv2.EVENT_MOUSEWHEEL:
            before = screen_to_image(x, y)
            zoom *= 1.25 if cv2.getMouseWheelDelta(flags) > 0 else 0.8
            zoom = float(np.clip(zoom, 1.0, 12.0))
            origin[0] = before[0] - x / zoom
            origin[1] = before[1] - y / zoom
            clamp_origin()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, max_w, max_h)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            cv2.imshow(window, render())
            key = cv2.waitKey(10) & 0xFF
            if key == ord('u') and points:
                redo.append(points.pop())
            elif key == ord('r') and redo:
                points.append(redo.pop())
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
    print('Open3D: shift + left click selects; shift + right click undoes.')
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


def _read_correspondence_yaml(path: Path) -> dict:
    """Read an existing correspondence YAML or return an empty mapping."""
    if path.exists():
        return read_yaml(path)
    return {'captures': [], 'correspondences': []}


def _append_correspondences(path: Path, camera: str, record: dict,
                            image_path: Path, cloud_path: Path,
                            image_points: list[tuple[float, float]],
                            cloud_points: list[tuple[float, float, float]]) -> int:
    """Append one captured sample's correspondences to the YAML file."""
    data = _read_correspondence_yaml(path)
    rows = list(data.get('correspondences', []))
    next_id = len(rows) + 1
    count = min(len(image_points), len(cloud_points))
    for idx in range(count):
        item = correspondence_to_dict(Correspondence(
            id=next_id + idx,
            image_uv=image_points[idx],
            lidar_xyz=cloud_points[idx],
            source=f'snapshot_{record["id"]}',
        ))
        item['sample_id'] = int(record['id'])
        item['image_path'] = str(image_path)
        item['cloud_path'] = str(cloud_path)
        rows.append(item)
    captures = list(data.get('captures', []))
    captures.append({
        'sample_id': int(record['id']),
        'sync_stamp_sec': float(record['sync_stamp_sec']),
        'image_path': str(image_path),
        'cloud_path': str(cloud_path),
        'added_correspondences': int(count),
    })
    write_yaml(path, {
        'camera': camera,
        'captures': captures,
        'correspondences': rows,
    })
    return count


def _transform_matrix(transform) -> np.ndarray:
    """Return a 4x4 homogeneous transform matrix."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = transform.rotation
    matrix[:3, 3] = transform.translation
    return matrix


def _solve(args: argparse.Namespace, sensors_config: dict) -> Path:
    """Solve and save a camera optical frame from LiDAR correspondences."""
    intrinsic = Path(args.intrinsic) if args.intrinsic else _default_path(
        args, sensors_config, 'intrinsic'
    )
    correspondences_path = (
        Path(args.correspondences)
        if args.correspondences
        else _default_path(args, sensors_config, 'correspondences')
    )
    output = Path(args.output) if args.output else _default_path(
        args, sensors_config, 'extrinsic'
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
    return output


def _overlay(image: np.ndarray, camera: str, saved_count: int,
             sync_ready: bool) -> np.ndarray:
    """Draw live extrinsic capture instructions."""
    output = image.copy()
    lines = [
        f'{camera} extrinsic: {"SYNC READY" if sync_ready else "waiting sync"}',
        f'correspondences saved: {saved_count}',
        'space/c: capture+pick  s: solve current yaml  q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return output


def _interactive(args: argparse.Namespace, sensors_config: dict) -> int:
    """Run live capture, correspondence picking, and optional solving."""
    session = _session(sensors_config, bool(args.new_session))
    correspondences_path = (
        Path(args.correspondences)
        if args.correspondences
        else _default_path(args, sensors_config, 'correspondences')
    )
    existing = _read_correspondence_yaml(correspondences_path)
    saved_count = len(existing.get('correspondences', []))
    rclpy.init(args=None)
    bridge = RosBridge(sensors_config)
    window = f'the_calibrator {args.camera} extrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    last_stamp = None
    try:
        while rclpy.ok():
            rclpy.spin_once(bridge, timeout_sec=0.01)
            sample = bridge.latest_sample()
            image_msg = sample.left if args.camera == 'left' else sample.right
            synced = bridge.latest_synced_sample()
            if image_msg is not None:
                cv2.imshow(window, _overlay(image_msg.image_bgr, args.camera,
                                            saved_count, synced is not None))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
            if key == ord('s'):
                try:
                    path = _solve(args, sensors_config)
                    bridge.get_logger().info(f'Extrinsic calibration saved to {path}')
                except Exception as exc:
                    bridge.get_logger().error(str(exc))
                continue
            if key not in (ord(' '), ord('c'), 13):
                continue
            deadline = time.monotonic() + float(args.timeout_sec)
            while synced is None and time.monotonic() < deadline:
                rclpy.spin_once(bridge, timeout_sec=0.05)
                synced = bridge.latest_synced_sample()
            if synced is None:
                bridge.get_logger().error('Timed out waiting for synchronized sample')
                continue
            snapshot = _snapshot_from_sample(synced)
            if snapshot.sync_stamp_sec == last_stamp:
                bridge.get_logger().warn('Skipping duplicate synchronized sample')
                continue
            record = save_snapshot(session, snapshot)
            last_stamp = snapshot.sync_stamp_sec
            paths = snapshot_paths(record, session.current_dir)
            image_path = paths[args.camera]
            cloud_path = paths['cloud']
            image = (
                snapshot.left_image_bgr
                if args.camera == 'left'
                else snapshot.right_image_bgr
            )
            bridge.get_logger().info(
                f'Captured sample {record["id"]}; pick image points'
            )
            image_points = _pick_image_points_from_image(
                image, f'Pick {args.camera} pixels for sample {record["id"]}'
            )
            bridge.get_logger().info(
                'Pick matching LiDAR points in the same order. '
                'Open3D uses shift+left click and shift+right click undo.'
            )
            cloud_points = _pick_cloud_points(cloud_path)
            added = _append_correspondences(
                correspondences_path, args.camera, record, image_path, cloud_path,
                image_points, cloud_points,
            )
            saved_count += added
            bridge.get_logger().info(
                f'Appended {added} correspondences to {correspondences_path}'
            )
    finally:
        cv2.destroyAllWindows()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    """Run integrated extrinsic capture/pick workflow or solve-only mode."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(sensors_path=args.sensors_config)
    if not args.solve_only:
        return _interactive(args, configs.sensors)
    output = _solve(args, configs.sensors)
    print(f'Extrinsic calibration saved to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
