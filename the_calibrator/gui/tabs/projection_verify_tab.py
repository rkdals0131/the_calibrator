"""Projection verification tab."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.calibration.extrinsic import correspondence_from_dict
from the_calibrator.calibration.projection import (
    CameraModel,
    draw_projection_overlay,
    reprojection_errors,
    Transform,
)
from the_calibrator.gui.widgets.image_view import ImageView
from the_calibrator.ros.projection_publisher import ProjectionPublisher
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


class ProjectionVerifyTab(QWidget):
    """Create and save a projection overlay from the latest sample."""

    def __init__(self, state: AppState, node=None) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        topics = state.calibration_config.get('projection', {}).get('debug_topics', {})
        self.publisher = None
        if node is not None:
            self.publisher = ProjectionPublisher(
                node, topics.get('left', '/the_calibrator/projection/left/image')
            )
        self.view = ImageView('No projection overlay')
        self.status = QLabel('No overlay generated yet')
        button = QPushButton('Generate projection overlay')
        button.clicked.connect(self.generate_overlay)
        layout = QVBoxLayout(self)
        layout.addWidget(self.view)
        layout.addWidget(button)
        layout.addWidget(self.status)

    def generate_overlay(self) -> None:
        """Generate an overlay using saved intrinsics/extrinsics when available."""
        if self.state.last_left is None or self.state.last_cloud is None:
            self.status.setText('Waiting for left image and cloud')
            return
        image = self.state.last_left.image_bgr
        camera = self._load_camera(image.shape[1], image.shape[0])
        transform = self._load_transform()
        overlay, count = draw_projection_overlay(
            image, self.state.last_cloud.points_xyz, camera, transform
        )
        error_summary = self._correspondence_error_summary(camera, transform)
        Path('outputs/verification').mkdir(parents=True, exist_ok=True)
        output = Path('outputs/verification/left_projection_latest.png')
        cv2.imwrite(str(output), overlay)
        summary = write_yaml(
            'outputs/verification/left_projection_latest.yaml',
            {
                'overlay': str(output),
                'projected_point_count': count,
                'intrinsic': 'outputs/intrinsics/left_camera_intrinsic.yaml',
                'extrinsic': 'outputs/extrinsics/left_cam_from_os_lidar.yaml',
                'selected_point_reprojection_error_px': error_summary,
            },
        )
        if self.publisher is not None:
            self.publisher.publish(overlay, self.state.last_left.frame_id)
        self.view.set_image(overlay)
        self.status.setText(f'Saved {output} and {summary} with {count} points')

    def _load_camera(self, width: int, height: int) -> CameraModel:
        """Load left intrinsic YAML or return a documented fallback model."""
        path = Path('outputs/intrinsics/left_camera_intrinsic.yaml')
        if not path.exists():
            return CameraModel.from_values(width, height, 600.0, 600.0,
                                           width / 2.0, height / 2.0)
        data = read_yaml(path)
        matrix = np.asarray(data['camera_matrix']['data'],
                            dtype=np.float64).reshape(3, 3)
        dist = np.asarray(data['distortion_coefficients']['data'],
                          dtype=np.float64).reshape(-1, 1)
        return CameraModel(width=int(data['image_width']),
                           height=int(data['image_height']),
                           camera_matrix=matrix,
                           distortion=dist)

    def _load_transform(self) -> Transform:
        """Load left extrinsic YAML or return identity for first-run checks."""
        path = Path('outputs/extrinsics/left_cam_from_os_lidar.yaml')
        if not path.exists():
            return Transform.identity()
        data = read_yaml(path)
        return Transform(
            rotation=np.asarray(data['rotation_matrix'],
                                dtype=np.float64).reshape(3, 3),
            translation=np.asarray(data['translation_xyz'],
                                   dtype=np.float64).reshape(3),
            source_frame=str(data.get('source_frame', 'os_lidar')),
            target_frame=str(data.get('target_frame', 'left_cam_optical_frame')),
        )

    def _correspondence_error_summary(self, camera: CameraModel,
                                      transform: Transform) -> dict[str, object]:
        """Return reprojection error statistics for saved selected pairs."""
        path = Path('outputs/extrinsics/correspondence_left.yaml')
        if not path.exists():
            return {'available': False, 'reason': 'missing correspondence YAML'}
        data = read_yaml(path)
        correspondences = [
            correspondence_from_dict(item)
            for item in data.get('correspondences', [])
        ]
        if not correspondences:
            return {'available': False, 'reason': 'no correspondences'}
        image_uv = np.asarray([item.image_uv for item in correspondences],
                              dtype=np.float64)
        lidar_xyz = np.asarray([item.lidar_xyz for item in correspondences],
                               dtype=np.float64)
        errors = reprojection_errors(image_uv, lidar_xyz, camera, transform)
        return {
            'available': True,
            'count': int(len(errors)),
            'mean': float(np.mean(errors)),
            'median': float(np.median(errors)),
            'max': float(np.max(errors)),
            'per_pair': errors.tolist(),
        }
