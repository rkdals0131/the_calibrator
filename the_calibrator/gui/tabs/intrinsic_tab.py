"""Intrinsic calibration tab shell."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.calibration.fisheye_candidate import (
    calibrate_charuco_fisheye_candidate,
    report_to_dict,
)
from the_calibrator.calibration.intrinsic import (
    calibrate_charuco_pinhole,
    camera_info_yaml,
    corner_coverage_heatmap,
)
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.gui.widgets.image_view import ImageView
from the_calibrator.gui.widgets.status_panel import StatusPanel
from the_calibrator.storage.yaml_io import write_yaml


class IntrinsicTab(QWidget):
    """Collect live observations and show intrinsic calibration status."""

    def __init__(self, state: AppState) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        board_config = config_from_mapping(state.calibration_config)
        self.board = create_board(board_config)
        self.detector = CharucoDetector(self.board)
        self.left_corners = []
        self.left_ids = []
        self.right_corners = []
        self.right_ids = []
        self.left_view = ImageView('No captured left frame')
        self.right_view = ImageView('No captured right frame')
        self.status = StatusPanel()
        capture = QPushButton('Capture observation')
        capture.clicked.connect(self.capture)
        solve_left = QPushButton('Solve left intrinsic')
        solve_left.clicked.connect(lambda: self.solve('left'))
        solve_right = QPushButton('Solve right intrinsic')
        solve_right.clicked.connect(lambda: self.solve('right'))
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(self.left_view)
        row.addWidget(self.right_view)
        layout.addWidget(QLabel('ChArUco observations are captured from live frames.'))
        layout.addLayout(row)
        layout.addWidget(capture)
        layout.addWidget(solve_left)
        layout.addWidget(solve_right)
        layout.addWidget(self.status)

    def capture(self) -> None:
        """Capture currently visible ChArUco observations."""
        if self.state.last_left is not None:
            detection = self.detector.detect(self.state.last_left.image_bgr)
            self.left_view.set_image(
                self.detector.draw(self.state.last_left.image_bgr, detection)
            )
            if detection.visible:
                self.left_corners.append(detection.charuco_corners)
                self.left_ids.append(detection.charuco_ids)
        if self.state.last_right is not None:
            detection = self.detector.detect(self.state.last_right.image_bgr)
            self.right_view.set_image(
                self.detector.draw(self.state.last_right.image_bgr, detection)
            )
            if detection.visible:
                self.right_corners.append(detection.charuco_corners)
                self.right_ids.append(detection.charuco_ids)
        self.status.set_status('Left valid image count', len(self.left_corners))
        self.status.set_status('Right valid image count', len(self.right_corners))
        self.status.set_status('Primary model', 'pinhole + plumb_bob')
        self.status.set_status('Fisheye candidate', 'available after solve')

    def solve(self, side: str) -> None:
        """Solve and save a camera_info-compatible intrinsic YAML."""
        corners = self.left_corners if side == 'left' else self.right_corners
        ids = self.left_ids if side == 'left' else self.right_ids
        latest = self.state.last_left if side == 'left' else self.state.last_right
        if latest is None or len(corners) == 0:
            self.status.set_status(f'{side} solve', 'no valid observations')
            return
        height, width = latest.image_bgr.shape[:2]
        try:
            result = calibrate_charuco_pinhole(corners, ids, self.board,
                                               (width, height))
        except Exception as exc:
            self.status.set_status(f'{side} solve', f'failed: {exc}')
            return
        output = Path('outputs/intrinsics') / f'{side}_camera_intrinsic.yaml'
        write_yaml(output, camera_info_yaml(result, f'{side}_camera'))
        heatmap = corner_coverage_heatmap(corners, (width, height))
        write_yaml(
            Path('outputs/intrinsics') / f'{side}_corner_coverage_heatmap.yaml',
            heatmap,
        )
        fisheye_report = calibrate_charuco_fisheye_candidate(
            corners, ids, self.board, (width, height)
        )
        write_yaml(
            Path('outputs/intrinsics')
            / f'{side}_camera_intrinsic_fisheye_candidate.yaml',
            report_to_dict(fisheye_report),
        )
        self.status.set_status(f'{side} RMS', f'{result.rms_px:.4f}px')
        self.status.set_status(f'{side} quality', result.quality_label)
        self.status.set_status(f'{side} fisheye', fisheye_report.note)
        self.status.set_status(f'{side} YAML', output)
