"""Manual extrinsic correspondence tab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from the_calibrator.app.app_state import AppState
from the_calibrator.calibration.extrinsic import (
    Correspondence,
    correspondence_from_dict,
    correspondence_to_dict,
    solve_camera_from_lidar,
)
from the_calibrator.calibration.projection import CameraModel
from the_calibrator.gui.open3d_picker import pick_points
from the_calibrator.gui.widgets.point_table import PointTable
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


class ExtrinsicPickerTab(QWidget):
    """Manage correspondence rows and persist them for solvePnP."""

    def __init__(self, state: AppState) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        self.correspondences: list[Correspondence] = []
        self.redo_stack: list[Correspondence] = []
        self.point_size = 3.0
        self.table = PointTable()
        self.status = QLabel('Click an image point or type values, then add a pair.')
        self.u = self._spin(0.0, 10000.0, 1)
        self.v = self._spin(0.0, 10000.0, 1)
        self.x = self._spin(-1000.0, 1000.0, 3)
        self.y = self._spin(-1000.0, 1000.0, 3)
        self.z = self._spin(-1000.0, 1000.0, 3)
        add = QPushButton('Add pair')
        add.clicked.connect(self.add_pair)
        undo = QPushButton('Undo')
        undo.clicked.connect(self.undo)
        redo = QPushButton('Redo')
        redo.clicked.connect(self.redo)
        delete = QPushButton('Delete selected')
        delete.clicked.connect(self.delete_selected)
        pick_cloud = QPushButton('Open3D pick cloud point')
        pick_cloud.clicked.connect(self.pick_cloud_point)
        bigger = QPushButton('+ point size')
        bigger.clicked.connect(lambda: self.adjust_point_size(1.0))
        smaller = QPushButton('- point size')
        smaller.clicked.connect(lambda: self.adjust_point_size(-1.0))
        save = QPushButton('Save correspondence YAML')
        save.clicked.connect(self.save_correspondences)
        load = QPushButton('Load correspondence YAML')
        load.clicked.connect(self.load_correspondences)
        solve = QPushButton('Solve left extrinsic')
        solve.clicked.connect(self.solve_left)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow('image u', self.u)
        form.addRow('image v', self.v)
        form.addRow('lidar x', self.x)
        form.addRow('lidar y', self.y)
        form.addRow('lidar z', self.z)
        buttons = QHBoxLayout()
        for button in (
            add, undo, redo, delete, pick_cloud, smaller, bigger, save, load, solve
        ):
            buttons.addWidget(button)
        layout.addLayout(form)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.status)

    def _spin(self, minimum: float, maximum: float, decimals: int) -> QDoubleSpinBox:
        """Create a configured numeric input."""
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setSingleStep(0.1 if decimals else 1.0)
        return widget

    def set_image_point(self, u_value: float, v_value: float) -> None:
        """Set the image point fields from an image click."""
        self.u.setValue(float(u_value))
        self.v.setValue(float(v_value))

    def add_pair(self) -> None:
        """Add a manually selected correspondence pair."""
        next_id = len(self.correspondences)
        self.correspondences.append(
            Correspondence(
                next_id,
                (self.u.value(), self.v.value()),
                (self.x.value(), self.y.value(), self.z.value()),
                'manual',
            )
        )
        self.redo_stack.clear()
        self.table.set_correspondences(self.correspondences)

    def undo(self) -> None:
        """Undo the last correspondence insertion."""
        if self.correspondences:
            self.redo_stack.append(self.correspondences.pop())
            self.table.set_correspondences(self.correspondences)

    def redo(self) -> None:
        """Redo the last undone correspondence insertion."""
        if self.redo_stack:
            self.correspondences.append(self.redo_stack.pop())
            self.table.set_correspondences(self.correspondences)

    def delete_selected(self) -> None:
        """Delete the selected table row and renumber remaining pairs."""
        row = self.table.currentRow()
        if row < 0 or row >= len(self.correspondences):
            self.status.setText('Select a correspondence row to delete')
            return
        self.redo_stack.append(self.correspondences.pop(row))
        self.correspondences = [
            Correspondence(idx, item.image_uv, item.lidar_xyz, item.source)
            for idx, item in enumerate(self.correspondences)
        ]
        self.table.set_correspondences(self.correspondences)

    def adjust_point_size(self, delta: float) -> None:
        """Adjust Open3D point size for the next picker launch."""
        self.point_size = max(1.0, self.point_size + float(delta))
        self.status.setText(f'Open3D point size: {self.point_size:.0f}')

    def pick_cloud_point(self) -> None:
        """Open the latest cloud in Open3D and copy the selected point."""
        if self.state.last_cloud is None:
            self.status.setText('No cloud available to pick')
            return
        try:
            indices = pick_points(self.state.last_cloud.points_xyz, self.point_size)
        except Exception as exc:
            self.status.setText(f'Open3D picker failed: {exc}')
            return
        if not indices:
            self.status.setText('No cloud point selected')
            return
        point = self.state.last_cloud.points_xyz[int(indices[-1])]
        self.x.setValue(float(point[0]))
        self.y.setValue(float(point[1]))
        self.z.setValue(float(point[2]))
        self.status.setText(f'Selected cloud point index {indices[-1]}')

    def save_correspondences(self) -> None:
        """Save correspondence rows under outputs/extrinsics."""
        output = write_yaml(
            'outputs/extrinsics/correspondence_left.yaml',
            {'correspondences': [correspondence_to_dict(c)
                                 for c in self.correspondences]},
        )
        self.status.setText(f'Saved {len(self.correspondences)} pairs to {output}')

    def load_correspondences(self) -> None:
        """Load correspondence rows from outputs/extrinsics."""
        path = Path('outputs/extrinsics/correspondence_left.yaml')
        if not path.exists():
            self.status.setText(f'Missing {path}')
            return
        data = read_yaml(path)
        self.correspondences = [
            correspondence_from_dict(item)
            for item in data.get('correspondences', [])
        ]
        self.redo_stack.clear()
        self.table.set_correspondences(self.correspondences)
        self.status.setText(f'Loaded {len(self.correspondences)} pairs from {path}')

    def solve_left(self) -> None:
        """Solve and save left camera extrinsic from saved/manual pairs."""
        intrinsic_path = Path('outputs/intrinsics/left_camera_intrinsic.yaml')
        if not intrinsic_path.exists():
            self.status.setText(f'Missing intrinsic YAML: {intrinsic_path}')
            return
        if len(self.correspondences) < 6:
            self.status.setText('Need at least 6 correspondence pairs')
            return
        data = read_yaml(intrinsic_path)
        matrix = np.asarray(data['camera_matrix']['data'],
                            dtype=np.float64).reshape(3, 3)
        dist = np.asarray(data['distortion_coefficients']['data'],
                          dtype=np.float64).reshape(-1, 1)
        camera = CameraModel(width=int(data['image_width']),
                             height=int(data['image_height']),
                             camera_matrix=matrix,
                             distortion=dist)
        try:
            transform = solve_camera_from_lidar(self.correspondences, camera)
        except Exception as exc:
            self.status.setText(f'solvePnP failed: {exc}')
            return
        output = write_yaml(
            'outputs/extrinsics/left_cam_from_os_lidar.yaml',
            {
                'transform': 'T_left_cam_optical_frame_from_os_lidar',
                'source_frame': transform.source_frame,
                'target_frame': transform.target_frame,
                'rotation_matrix': transform.rotation,
                'translation_xyz': transform.translation,
                'correspondence_count': len(self.correspondences),
            },
        )
        self.status.setText(f'Saved extrinsic to {output}')
