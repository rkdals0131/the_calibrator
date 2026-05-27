"""Open3D point picking adapter."""

from __future__ import annotations

import numpy as np


def pick_points(points_xyz: np.ndarray, point_size: float = 3.0) -> list[int]:
    """Open an Open3D visualizer and return picked point indices."""
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    )
    visualizer = o3d.visualization.VisualizerWithEditing()
    visualizer.create_window(window_name='the_calibrator LiDAR picker')
    visualizer.add_geometry(cloud)
    visualizer.get_render_option().point_size = float(point_size)
    visualizer.run()
    indices = list(visualizer.get_picked_points())
    visualizer.destroy_window()
    return indices
