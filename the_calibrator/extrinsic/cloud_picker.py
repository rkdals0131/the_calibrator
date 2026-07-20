"""Interactive Open3D point-cloud picker and operator ROI filtering."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from the_calibrator.pointcloud.pointcloud2_decode import DecodedCloud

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


def rainbow_bgr(index: int, total: int) -> tuple[int, int, int]:
    """Return a stable vivid color for one correspondence identifier."""
    red, green, blue = colorsys.hsv_to_rgb(
        float(index - 1) / float(max(total, 1)), 1.0, 1.0
    )
    return int(blue * 255), int(green * 255), int(red * 255)


def picker_cloud(cloud: DecodedCloud, args) -> DecodedCloud:
    """Apply the configured operator ROI once before opening the cloud picker."""
    points = cloud.points_xyz
    mask = np.ones(len(points), dtype=bool)
    for axis, name in enumerate(('x', 'y', 'z')):
        minimum = getattr(args, f'roi_{name}_min')
        maximum = getattr(args, f'roi_{name}_max')
        if minimum is not None:
            mask &= points[:, axis] >= float(minimum)
        if maximum is not None:
            mask &= points[:, axis] <= float(maximum)
    return DecodedCloud(
        points_xyz=points[mask],
        fields={name: values[mask] for name, values in cloud.fields.items()},
        frame_id=cloud.frame_id,
        stamp_sec=cloud.stamp_sec,
    )


def project_points_to_pixels(
    points: np.ndarray,
    camera_params,
) -> tuple[np.ndarray, np.ndarray]:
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


def nearest_projected_point(
    points: np.ndarray,
    camera_params,
    x: float,
    y: float,
    radius_px: float = OPEN3D_PICK_RADIUS_PX,
) -> int | None:
    """Return the nearest visible point to a viewport pixel."""
    pixels, valid = project_points_to_pixels(points, camera_params)
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) == 0:
        return None
    deltas = pixels[valid_indices] - np.array([x, y], dtype=np.float64)
    distances = np.linalg.norm(deltas, axis=1)
    best = int(np.argmin(distances))
    if float(distances[best]) > radius_px:
        return None
    return int(valid_indices[best])


def selection_marker(points: np.ndarray, selected_indices: list[int]):
    """Create a small colored cross marker for selected points."""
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
    for marker_number, index in enumerate(selected_indices, start=1):
        center = points[index]
        blue, green, red = rainbow_bgr(marker_number, len(selected_indices))
        marker_color = [red / 255.0, green / 255.0, blue / 255.0]
        base = len(marker_points)
        marker_points.extend([
            center + [-size, 0.0, 0.0],
            center + [size, 0.0, 0.0],
            center + [0.0, -size, 0.0],
            center + [0.0, size, 0.0],
            center + [0.0, 0.0, -size],
            center + [0.0, 0.0, size],
        ])
        lines.extend([
            [base, base + 1],
            [base + 2, base + 3],
            [base + 4, base + 5],
        ])
        colors.extend([marker_color] * 3)
    marker.points = o3d.utility.Vector3dVector(np.asarray(marker_points))
    marker.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
    marker.colors = o3d.utility.Vector3dVector(np.asarray(colors))
    return marker


def pick_cloud_points(
    points_xyz: np.ndarray,
    point_values: np.ndarray | None = None,
) -> list[tuple[float, float, float]]:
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
    if point_values is not None and len(point_values) == len(original_cloud):
        values = np.asarray(point_values, dtype=np.float64).reshape(-1)
        finite = np.isfinite(values)
        if finite.any():
            lower, upper = np.percentile(values[finite], [2.0, 98.0])
            normalized = np.clip(
                (values - lower) / max(float(upper - lower), 1e-9), 0.0, 1.0
            )
            colors_bgr = cv2.applyColorMap(
                np.rint(normalized * 255.0).astype(np.uint8).reshape(-1, 1),
                cv2.COLORMAP_TURBO,
            ).reshape(-1, 3)
            pcd.colors = o3d.utility.Vector3dVector(
                colors_bgr[:, ::-1].astype(np.float64) / 255.0
            )
    print(
        'Open3D: shift + left click selects; shift + right click undoes; '
        'left drag rotates; middle/right drag pans; wheel zooms; u undoes; q/esc closes.'
    )
    selected: list[int] = []
    mouse_xy = [None, None]
    drag_mode = [None]
    drag_last = [None, None]
    marker = selection_marker(original_cloud, selected)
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
        marker = selection_marker(original_cloud, selected)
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
        index = nearest_projected_point(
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
        (
            float(original_cloud[idx, 0]),
            float(original_cloud[idx, 1]),
            float(original_cloud[idx, 2]),
        )
        for idx in selected
    ]
