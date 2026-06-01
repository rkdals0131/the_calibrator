"""Solve camera-from-LiDAR extrinsics from picked correspondences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time

FONT_DIR_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu',
    '/usr/share/fonts/truetype/liberation2',
    '/usr/share/fonts',
)
OPEN3D_PICK_POINT_SIZE = 5.0
OPEN3D_PICK_RADIUS_PX = 12.0
OPEN3D_PICK_MARKER_SCALE = 0.0015
OPEN3D_PICK_MARKER_MIN_M = 0.03
OPEN3D_PICK_MARKER_MAX_M = 0.25
GLFW_RELEASE = 0
GLFW_PRESS = 1
GLFW_MOUSE_LEFT = 0
GLFW_MOUSE_RIGHT = 1
GLFW_MOUSE_MIDDLE = 2
GLFW_MOD_SHIFT = 0x0001


def _configure_qt_fonts() -> None:
    """Point OpenCV Qt at an existing font directory when one is available."""
    current = os.environ.get('QT_QPA_FONTDIR')
    if current and Path(current).exists():
        return
    for font_path in FONT_DIR_CANDIDATES:
        if Path(font_path).exists():
            os.environ['QT_QPA_FONTDIR'] = font_path
            break


_configure_qt_fonts()
os.environ.setdefault('QT_LOGGING_RULES', 'qt.qpa.fonts=false')

import cv2

_configure_qt_fonts()

import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image, PointCloud2

from the_calibrator.calibration.extrinsic import (
    Correspondence,
    correspondence_from_dict,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel, reprojection_errors
from the_calibrator.config.loader import load_config_set
from the_calibrator.pointcloud.pointcloud2_decode import decode_pointcloud2
from the_calibrator.ros.image_subscriber import (
    decode_compressed_image,
    decode_raw_image,
)
from the_calibrator.ros.qos import qos_profile
from the_calibrator.storage.calibration_paths import (
    latest_calibration_path,
    latest_correspondence_path,
    timestamped_calibration_path,
)
from the_calibrator.storage.yaml_io import read_yaml, write_yaml
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


@dataclass(frozen=True)
class RawSyncSample:
    """Synchronized raw ROS messages, decoded only when the operator captures."""

    left_msg: object
    right_msg: object
    cloud_msg: PointCloud2


class ExtrinsicCaptureNode(Node):
    """Lightweight live preview subscription for the selected camera."""

    def __init__(self, sensors_config: dict, camera: str) -> None:
        """Subscribe to the selected camera image stream."""
        super().__init__('the_calibrator_extrinsic_capture')
        self.camera = camera
        self.latest_image = None
        images = sensors_config.get('images', {})
        transport = str(images.get('image_transport', 'raw')).lower()
        msg_type = CompressedImage if transport == 'compressed' else Image
        topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
        left_cfg = images.get('left', {})
        right_cfg = images.get('right', {})
        selected_cfg = left_cfg if camera == 'left' else right_cfg
        selected_topic = selected_cfg.get(
            topic_key,
            f'/perception/camera/{camera}/source/image_raw',
        )
        self.create_subscription(
            msg_type,
            selected_topic,
            self._live_image_callback,
            qos_profile(selected_cfg.get('qos', {})),
        )

    def _decode_image(self, msg):
        if isinstance(msg, CompressedImage):
            return decode_compressed_image(msg)
        return decode_raw_image(msg)

    def _live_image_callback(self, msg) -> None:
        """Decode only the selected camera for preview."""
        self.latest_image = self._decode_image(msg)


class OneShotSyncNode(Node):
    """Temporary synchronizer used only when the operator captures."""

    def __init__(self, sensors_config: dict) -> None:
        """Subscribe to left/right/cloud until one synchronized triple arrives."""
        super().__init__('the_calibrator_extrinsic_sync')
        self.latest_sync: RawSyncSample | None = None
        images = sensors_config.get('images', {})
        lidar = sensors_config.get('lidar', {})
        transport = str(images.get('image_transport', 'raw')).lower()
        msg_type = CompressedImage if transport == 'compressed' else Image
        topic_key = 'compressed_topic' if transport == 'compressed' else 'raw_topic'
        left_cfg = images.get('left', {})
        right_cfg = images.get('right', {})
        left_topic = left_cfg.get(
            topic_key, '/perception/camera/left/source/image_raw'
        )
        right_topic = right_cfg.get(
            topic_key, '/perception/camera/right/source/image_raw'
        )
        lidar_topic = lidar.get('points_topic', '/ouster/points')
        self.left_sub = message_filters.Subscriber(
            self, msg_type, left_topic, qos_profile=qos_profile(left_cfg.get('qos', {}))
        )
        self.right_sub = message_filters.Subscriber(
            self, msg_type, right_topic, qos_profile=qos_profile(right_cfg.get('qos', {}))
        )
        self.cloud_sub = message_filters.Subscriber(
            self, PointCloud2, lidar_topic, qos_profile=qos_profile(lidar.get('qos', {}))
        )
        sync = sensors_config.get('sync', {})
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.left_sub, self.right_sub, self.cloud_sub],
            queue_size=int(sync.get('queue_size', 20)),
            slop=float(sync.get('slop_sec', 0.05)),
        )
        self.synchronizer.registerCallback(self._sync_callback)

    def _sync_callback(self, left_msg, right_msg, cloud_msg) -> None:
        """Store synchronized raw messages without decoding the cloud."""
        self.latest_sync = RawSyncSample(left_msg, right_msg, cloud_msg)

    def decoded_sync(self):
        """Decode the synchronized sample after it has been captured."""
        if self.latest_sync is None:
            return None
        return _DecodedSync(
            _decode_image_message(self.latest_sync.left_msg),
            _decode_image_message(self.latest_sync.right_msg),
            decode_pointcloud2(self.latest_sync.cloud_msg),
        )


@dataclass(frozen=True)
class _DecodedSync:
    left: object
    right: object
    cloud: object


class LatestCloudNode(Node):
    """Store the latest LiDAR cloud for V4L2 camera capture mode."""

    def __init__(self, sensors_config: dict) -> None:
        """Subscribe to the configured point cloud topic."""
        super().__init__('the_calibrator_extrinsic_cloud')
        lidar = sensors_config.get('lidar', {})
        self.latest_cloud_msg = None
        self.create_subscription(
            PointCloud2,
            lidar.get('points_topic', '/ouster/points'),
            self._cloud_callback,
            qos_profile(lidar.get('qos', {})),
        )

    def _cloud_callback(self, msg: PointCloud2) -> None:
        """Store the latest raw point cloud message."""
        self.latest_cloud_msg = msg

    def decoded_cloud(self):
        """Decode the latest cloud only when the operator captures."""
        if self.latest_cloud_msg is None:
            return None
        return decode_pointcloud2(self.latest_cloud_msg)


def _decode_image_message(msg):
    if isinstance(msg, CompressedImage):
        return decode_compressed_image(msg)
    return decode_raw_image(msg)


def _wait_for_synced_sample(sensors_config: dict, timeout_sec: float):
    """Wait for one synchronized left/right/cloud sample and decode it once."""
    node = OneShotSyncNode(sensors_config)
    try:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.latest_sync is not None:
                return node.decoded_sync()
        return None
    finally:
        node.destroy_node()


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--source', choices=['ros', 'v4l2'], default='ros')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--intrinsic', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--min-correspondences', type=int, default=6)
    parser.add_argument('--timeout-sec', type=float, default=30.0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--fps', type=float, default=None)
    parser.add_argument('--fourcc', default=None)
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--gain', type=int, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _v4l2_overrides(args: argparse.Namespace) -> dict[str, object]:
    """Return V4L2 setting overrides from command-line args."""
    return {
        'device': args.device,
        'width': args.width,
        'height': args.height,
        'fps': args.fps,
        'fourcc': args.fourcc,
        'exposure': args.exposure,
        'gain': args.gain,
    }


def _sync_stamp(sample) -> float:
    """Return the synchronized sample stamp used for duplicate capture checks."""
    if sample.left is None or sample.right is None or sample.cloud is None:
        raise ValueError('Need synchronized left, right, and cloud data')
    return max(
        sample.left.stamp_sec,
        sample.right.stamp_sec,
        sample.cloud.stamp_sec,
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


def _row_to_correspondence(index: int, row: object) -> Correspondence:
    """Convert one [x, y, z, u, v] row into a correspondence."""
    values = [float(value) for value in row]
    if len(values) != 5:
        raise ValueError('Each correspondence row must be [x, y, z, u, v]')
    return Correspondence(
        id=index,
        lidar_xyz=(values[0], values[1], values[2]),
        image_uv=(values[3], values[4]),
    )


def _load_correspondences(path: Path) -> list[Correspondence]:
    """Load simple YAML rows, legacy YAML, or legacy CSV correspondences."""
    if path.suffix.lower() in {'.txt', '.csv'}:
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [float(value) for value in line.split(',')]
            if len(parts) == 5:
                rows.append([parts[2], parts[3], parts[4], parts[0], parts[1]])
        return [
            _row_to_correspondence(index, row)
            for index, row in enumerate(rows, start=1)
        ]
    data = read_yaml(path)
    if 'points' in data:
        return [
            _row_to_correspondence(index, row)
            for index, row in enumerate(data.get('points', []), start=1)
        ]
    return [
        correspondence_from_dict(row)
        for row in data.get('correspondences', [])
    ]


def _make_correspondences(
    image_points: list[tuple[float, float]],
    cloud_points: list[tuple[float, float, float]],
) -> list[Correspondence]:
    """Pair picked image/cloud points in click order."""
    count = min(len(image_points), len(cloud_points))
    return [
        Correspondence(
            id=index + 1,
            lidar_xyz=cloud_points[index],
            image_uv=image_points[index],
        )
        for index in range(count)
    ]


def _write_correspondences(
    path: Path,
    correspondences: list[Correspondence],
) -> Path:
    """Write latest correspondences as [x, y, z, u, v] rows."""
    rows = [
        [
            item.lidar_xyz[0],
            item.lidar_xyz[1],
            item.lidar_xyz[2],
            item.image_uv[0],
            item.image_uv[1],
        ]
        for item in correspondences
    ]
    return write_yaml(path, {'columns': ['x', 'y', 'z', 'u', 'v'], 'points': rows})


def _pick_image_points_from_image(image: np.ndarray,
                                  title: str = 'Pick image points'
                                  ) -> list[tuple[float, float]]:
    """Pick image points with zoom, pan, undo, and redo."""
    points: list[tuple[float, float]] = []
    redo: list[tuple[float, float]] = []
    window_w = min(1280, image.shape[1])
    window_h = min(720, image.shape[0])
    base_scale = min(window_w / image.shape[1], window_h / image.shape[0])
    zoom = base_scale
    min_zoom = base_scale
    origin = [0.0, 0.0]
    dragging = False
    last_mouse = (0, 0)
    window = f'{title}: wheel zoom, drag pan, u undo, r redo, q finish'

    def clamp_origin() -> None:
        visible_w = min(image.shape[1], window_w / zoom)
        visible_h = min(image.shape[0], window_h / zoom)
        origin[0] = float(np.clip(origin[0], 0, max(0.0, image.shape[1] - visible_w)))
        origin[1] = float(np.clip(origin[1], 0, max(0.0, image.shape[0] - visible_h)))

    def view_geometry() -> tuple[float, float, float, float, int, int]:
        visible_w = min(image.shape[1], window_w / zoom)
        visible_h = min(image.shape[0], window_h / zoom)
        display_w = int(round(visible_w * zoom))
        display_h = int(round(visible_h * zoom))
        pad_x = max(0, (window_w - display_w) // 2)
        pad_y = max(0, (window_h - display_h) // 2)
        return visible_w, visible_h, display_w, display_h, pad_x, pad_y

    def screen_to_image(x: int, y: int) -> tuple[float, float] | None:
        _visible_w, _visible_h, display_w, display_h, pad_x, pad_y = view_geometry()
        if not (pad_x <= x < pad_x + display_w and pad_y <= y < pad_y + display_h):
            return None
        return origin[0] + (x - pad_x) / zoom, origin[1] + (y - pad_y) / zoom

    def render() -> np.ndarray:
        clamp_origin()
        visible_w, visible_h, display_w, display_h, pad_x, pad_y = view_geometry()
        x0 = int(round(origin[0]))
        y0 = int(round(origin[1]))
        x1 = int(min(image.shape[1], round(origin[0] + visible_w)))
        y1 = int(min(image.shape[0], round(origin[1] + visible_h)))
        crop = image[y0:y1, x0:x1]
        display = np.zeros((window_h, window_w, 3), dtype=np.uint8)
        resized = cv2.resize(
            crop,
            (display_w, display_h),
            interpolation=cv2.INTER_AREA if zoom <= 1.0 else cv2.INTER_LINEAR,
        )
        display[pad_y:pad_y + display_h, pad_x:pad_x + display_w] = resized
        for idx, (u, v) in enumerate(points, start=1):
            sx = pad_x + int((u - origin[0]) * zoom)
            sy = pad_y + int((v - origin[1]) * zoom)
            if pad_x <= sx < pad_x + display_w and pad_y <= sy < pad_y + display_h:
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
            point = screen_to_image(x, y)
            if point is not None:
                points.append(point)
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
            if before is None:
                return
            zoom *= 1.25 if _mouse_wheel_delta(flags) > 0 else 0.8
            zoom = float(np.clip(zoom, min_zoom, 12.0))
            _visible_w, _visible_h, display_w, display_h, pad_x, pad_y = view_geometry()
            origin[0] = before[0] - (x - pad_x) / zoom
            origin[1] = before[1] - (y - pad_y) / zoom
            clamp_origin()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, window_w, window_h)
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


def _mouse_wheel_delta(flags: int) -> int:
    """Return the OpenCV mouse-wheel delta from callback flags."""
    if hasattr(cv2, 'getMouseWheelDelta'):
        return int(cv2.getMouseWheelDelta(flags))
    delta = (int(flags) >> 16) & 0xFFFF
    return delta - 0x10000 if delta & 0x8000 else delta


def _project_points_to_pixels(points: np.ndarray, camera_params) -> tuple[np.ndarray, np.ndarray]:
    """Project world points into the current Open3D viewport."""
    matrix = np.asarray(camera_params.intrinsic.intrinsic_matrix, dtype=np.float64)
    extrinsic = np.asarray(camera_params.extrinsic, dtype=np.float64)
    homogeneous = np.c_[points, np.ones(len(points), dtype=np.float64)]
    camera_points = (extrinsic @ homogeneous.T).T[:, :3]
    z = camera_points[:, 2]
    valid = z > 1e-9
    pixels = np.empty((len(points), 2), dtype=np.float64)
    pixels[:, 0] = matrix[0, 0] * camera_points[:, 0] / z + matrix[0, 2]
    pixels[:, 1] = matrix[1, 1] * camera_points[:, 1] / z + matrix[1, 2]
    valid &= np.isfinite(pixels).all(axis=1)
    valid &= pixels[:, 0] >= 0.0
    valid &= pixels[:, 0] < float(camera_params.intrinsic.width)
    valid &= pixels[:, 1] >= 0.0
    valid &= pixels[:, 1] < float(camera_params.intrinsic.height)
    return pixels, valid


def _nearest_projected_point(points: np.ndarray, camera_params,
                             x: float, y: float,
                             radius_px: float = OPEN3D_PICK_RADIUS_PX) -> int | None:
    """Return the nearest visible point to a viewport pixel."""
    pixels, valid = _project_points_to_pixels(points, camera_params)
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) == 0:
        return None
    deltas = pixels[valid_indices] - np.array([x, y], dtype=np.float64)
    distances = np.linalg.norm(deltas, axis=1)
    best = int(np.argmin(distances))
    if float(distances[best]) > radius_px:
        return None
    return int(valid_indices[best])


def _selection_marker(points: np.ndarray, selected_indices: list[int]):
    """Create a small red cross marker for selected points."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError('open3d is required for point-cloud picking') from exc
    marker = o3d.geometry.LineSet()
    if not selected_indices:
        return marker
    extent = points.max(axis=0) - points.min(axis=0)
    size = float(np.clip(
        np.linalg.norm(extent) * OPEN3D_PICK_MARKER_SCALE,
        OPEN3D_PICK_MARKER_MIN_M,
        OPEN3D_PICK_MARKER_MAX_M,
    ))
    marker_points = []
    lines = []
    colors = []
    for index in selected_indices:
        center = points[index]
        base = len(marker_points)
        marker_points.extend([
            center + [-size, 0.0, 0.0],
            center + [size, 0.0, 0.0],
            center + [0.0, -size, 0.0],
            center + [0.0, size, 0.0],
            center + [0.0, 0.0, -size],
            center + [0.0, 0.0, size],
        ])
        lines.extend([[base, base + 1], [base + 2, base + 3], [base + 4, base + 5]])
        colors.extend([[1.0, 0.0, 0.0]] * 3)
    marker.points = o3d.utility.Vector3dVector(np.asarray(marker_points))
    marker.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    marker.colors = o3d.utility.Vector3dVector(np.asarray(colors))
    return marker


def _pick_cloud_points(points_xyz: np.ndarray) -> list[tuple[float, float, float]]:
    """Pick point-cloud points with a small-marker Open3D custom picker."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError('open3d is required for point-cloud picking') from exc
    original_cloud = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3).copy()
    if len(original_cloud) == 0:
        raise ValueError('Point cloud is empty')
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(original_cloud)
    print(
        'Open3D: shift + left click selects; shift + right click undoes; '
        'left drag rotates; middle/right drag pans; wheel zooms; u undoes; q/esc closes.'
    )
    selected: list[int] = []
    mouse_xy = [None, None]
    drag_mode = [None]
    drag_last = [None, None]
    marker = _selection_marker(original_cloud, selected)
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window('Pick LiDAR points', width=1280, height=720)
    vis.add_geometry(pcd)
    vis.add_geometry(marker)
    render = vis.get_render_option()
    render.point_size = OPEN3D_PICK_POINT_SIZE
    render.line_width = 2.0

    def refresh_marker() -> bool:
        nonlocal marker
        vis.remove_geometry(marker, reset_bounding_box=False)
        marker = _selection_marker(original_cloud, selected)
        vis.add_geometry(marker, reset_bounding_box=False)
        return True

    def on_mouse_move(_vis, x, y) -> bool:
        previous_x = mouse_xy[0]
        previous_y = mouse_xy[1]
        mouse_xy[0] = float(x)
        mouse_xy[1] = float(y)
        if drag_mode[0] is None or previous_x is None or previous_y is None:
            return False
        dx = float(x) - float(drag_last[0])
        dy = float(y) - float(drag_last[1])
        drag_last[0] = float(x)
        drag_last[1] = float(y)
        view = vis.get_view_control()
        if drag_mode[0] == 'rotate':
            view.rotate(dx, dy, previous_x, previous_y)
        elif drag_mode[0] == 'translate':
            view.translate(dx, dy, previous_x, previous_y)
        return True

    def start_drag(mode: str) -> bool:
        if mouse_xy[0] is None:
            return False
        drag_mode[0] = mode
        drag_last[0] = mouse_xy[0]
        drag_last[1] = mouse_xy[1]
        return False

    def on_mouse_button(_vis, button, action, mods) -> bool:
        if action == GLFW_RELEASE:
            drag_mode[0] = None
            drag_last[0] = None
            drag_last[1] = None
            return False
        if action != GLFW_PRESS:
            return False
        if not (mods & GLFW_MOD_SHIFT):
            if button == GLFW_MOUSE_LEFT:
                return start_drag('rotate')
            if button in (GLFW_MOUSE_RIGHT, GLFW_MOUSE_MIDDLE):
                return start_drag('translate')
            return False
        if button == GLFW_MOUSE_RIGHT:
            if selected:
                selected.pop()
                return refresh_marker()
            return False
        if button != GLFW_MOUSE_LEFT or mouse_xy[0] is None:
            return False
        params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        index = _nearest_projected_point(
            original_cloud, params, mouse_xy[0], mouse_xy[1]
        )
        if index is None:
            return False
        selected.append(index)
        return refresh_marker()

    def on_undo(_vis) -> bool:
        if selected:
            selected.pop()
            return refresh_marker()
        return False

    def on_close(_vis) -> bool:
        vis.close()
        return False

    vis.register_mouse_move_callback(on_mouse_move)
    vis.register_mouse_button_callback(on_mouse_button)
    vis.register_key_callback(ord('U'), on_undo)
    vis.register_key_callback(ord('u'), on_undo)
    vis.register_key_callback(ord('Q'), on_close)
    vis.register_key_callback(ord('q'), on_close)
    vis.register_key_callback(256, on_close)
    vis.run()
    vis.destroy_window()
    return [
        (float(original_cloud[idx, 0]),
         float(original_cloud[idx, 1]),
         float(original_cloud[idx, 2]))
        for idx in selected
    ]


def _transform_matrix(transform) -> np.ndarray:
    """Return a 4x4 homogeneous transform matrix."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = transform.rotation
    matrix[:3, 3] = transform.translation
    return matrix


def _solve(
    args: argparse.Namespace,
    sensors_config: dict,
    correspondences: list[Correspondence] | None = None,
) -> Path:
    """Solve and save a camera optical frame from LiDAR correspondences."""
    intrinsic = Path(args.intrinsic) if args.intrinsic else latest_calibration_path(
        sensors_config, args.camera, 'intrinsic'
    )
    output = Path(args.output) if args.output else timestamped_calibration_path(
        sensors_config, args.camera, 'extrinsic'
    )
    camera = _camera_model(intrinsic)
    correspondences_path = latest_correspondence_path(sensors_config, args.camera)
    if correspondences is None:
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


def _overlay(image: np.ndarray, camera: str, correspondence_count: int) -> np.ndarray:
    """Draw live extrinsic capture instructions."""
    output = image.copy()
    lines = [
        f'{camera} extrinsic: live preview',
        f'correspondences: {correspondence_count}',
        'space/c: wait synced sample+pick  s: save+solve  q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return output


def _interactive(args: argparse.Namespace, sensors_config: dict) -> int:
    """Run ROS live capture, correspondence picking, and optional solving."""
    correspondences_path = latest_correspondence_path(sensors_config, args.camera)
    correspondences: list[Correspondence] = []
    rclpy.init(args=None)
    node = ExtrinsicCaptureNode(sensors_config, args.camera)
    window = f'the_calibrator {args.camera} extrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    last_stamp = None
    cached_display = None
    cached_image_stamp = None
    cached_correspondence_count = None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            image_msg = node.latest_image
            if image_msg is not None:
                should_redraw = (
                    cached_display is None
                    or cached_image_stamp != image_msg.stamp_sec
                    or cached_correspondence_count != len(correspondences)
                )
                if should_redraw:
                    cached_display = _overlay(
                        image_msg.image_bgr,
                        args.camera,
                        len(correspondences),
                    )
                    cached_image_stamp = image_msg.stamp_sec
                    cached_correspondence_count = len(correspondences)
                cv2.imshow(window, cached_display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
            if key == ord('s'):
                try:
                    _write_correspondences(correspondences_path, correspondences)
                    path = _solve(args, sensors_config, correspondences)
                    node.get_logger().info(f'Extrinsic calibration saved to {path}')
                    node.get_logger().info(
                        f'Correspondences saved to {correspondences_path}'
                    )
                except Exception as exc:
                    node.get_logger().error(str(exc))
                continue
            if key not in (ord(' '), ord('c'), 13):
                continue
            node.get_logger().info('Waiting for synchronized left/right/cloud sample')
            synced = _wait_for_synced_sample(sensors_config, float(args.timeout_sec))
            if synced is None:
                node.get_logger().error('Timed out waiting for synchronized sample')
                continue
            sync_stamp = _sync_stamp(synced)
            if sync_stamp == last_stamp:
                node.get_logger().warn('Skipping duplicate synchronized sample')
                continue
            last_stamp = sync_stamp
            image = (
                synced.left.image_bgr
                if args.camera == 'left'
                else synced.right.image_bgr
            )
            node.get_logger().info('Captured synchronized sample; pick image points')
            image_points = _pick_image_points_from_image(
                image, f'Pick {args.camera} pixels'
            )
            if not image_points:
                node.get_logger().warn(
                    'No image points selected; skipping LiDAR picking for this sample'
                )
                continue
            node.get_logger().info(
                'Pick matching LiDAR points in the same order. '
                'Open3D uses shift+left click and shift+right click undo.'
            )
            cloud_points = _pick_cloud_points(synced.cloud.points_xyz)
            if not cloud_points:
                node.get_logger().warn(
                    'No LiDAR points selected; correspondences were not appended'
                )
                continue
            new_correspondences = _make_correspondences(image_points, cloud_points)
            if not new_correspondences:
                node.get_logger().warn(
                    'Image/LiDAR point counts did not overlap; no correspondences appended'
                )
                continue
            start_id = len(correspondences) + 1
            correspondences.extend(
                Correspondence(
                    id=start_id + index,
                    lidar_xyz=item.lidar_xyz,
                    image_uv=item.image_uv,
                )
                for index, item in enumerate(new_correspondences)
            )
            node.get_logger().info(
                f'Added {len(new_correspondences)} correspondences'
            )
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _interactive_v4l2(args: argparse.Namespace, sensors_config: dict) -> int:
    """Run direct V4L2 image capture with the latest ROS LiDAR cloud."""
    correspondences_path = latest_correspondence_path(sensors_config, args.camera)
    correspondences: list[Correspondence] = []
    settings = settings_from_config(
        sensors_config, args.camera, _v4l2_overrides(args)
    )
    camera = OpenCvV4L2Camera(settings)
    negotiated = camera.negotiated
    print(
        f'Opened {negotiated.device}: {negotiated.width}x{negotiated.height} '
        f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
        flush=True,
    )
    rclpy.init(args=None)
    node = LatestCloudNode(sensors_config)
    window = f'the_calibrator {args.camera} extrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    last_cloud_stamp = None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            frame = camera.read()
            if frame is None:
                node.get_logger().error('Camera read failed')
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    return 1
                continue
            cv2.imshow(window, _overlay(frame, args.camera, len(correspondences)))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
            if key == ord('s'):
                try:
                    _write_correspondences(correspondences_path, correspondences)
                    path = _solve(args, sensors_config, correspondences)
                    node.get_logger().info(f'Extrinsic calibration saved to {path}')
                    node.get_logger().info(
                        f'Correspondences saved to {correspondences_path}'
                    )
                except Exception as exc:
                    node.get_logger().error(str(exc))
                continue
            if key not in (ord(' '), ord('c'), 13):
                continue
            cloud = node.decoded_cloud()
            if cloud is None:
                node.get_logger().error('No LiDAR cloud received yet')
                continue
            if cloud.stamp_sec == last_cloud_stamp:
                node.get_logger().warn('Using a duplicate LiDAR cloud stamp')
            last_cloud_stamp = cloud.stamp_sec
            image = frame.copy()
            node.get_logger().info('Captured V4L2 image; pick image points')
            image_points = _pick_image_points_from_image(
                image, f'Pick {args.camera} pixels'
            )
            if not image_points:
                node.get_logger().warn(
                    'No image points selected; skipping LiDAR picking for this sample'
                )
                continue
            node.get_logger().info(
                'Pick matching LiDAR points in the same order. '
                'Open3D uses shift+left click and shift+right click undo.'
            )
            cloud_points = _pick_cloud_points(cloud.points_xyz)
            if not cloud_points:
                node.get_logger().warn(
                    'No LiDAR points selected; correspondences were not appended'
                )
                continue
            new_correspondences = _make_correspondences(image_points, cloud_points)
            if not new_correspondences:
                node.get_logger().warn(
                    'Image/LiDAR point counts did not overlap; no correspondences appended'
                )
                continue
            start_id = len(correspondences) + 1
            correspondences.extend(
                Correspondence(
                    id=start_id + index,
                    lidar_xyz=item.lidar_xyz,
                    image_uv=item.image_uv,
                )
                for index, item in enumerate(new_correspondences)
            )
            node.get_logger().info(
                f'Added {len(new_correspondences)} correspondences'
            )
    finally:
        camera.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    """Run integrated extrinsic capture, pick, and solve workflow."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(sensors_path=args.sensors_config)
    try:
        if args.source == 'v4l2':
            return _interactive_v4l2(args, configs.sensors)
        return _interactive(args, configs.sensors)
    except KeyboardInterrupt:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
