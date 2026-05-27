"""Live V4L2 focus and capture-status tab."""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import charuco_quality_metrics
from the_calibrator.focus.scorer import FocusScorer
from the_calibrator.gui.widgets.image_view import ImageView
from the_calibrator.gui.widgets.plot_widget import PlotWidget
from the_calibrator.gui.widgets.status_panel import StatusPanel
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


class FocusFovTab(QWidget):
    """Show live V4L2 images, focus scores, and negotiated capture settings."""

    def __init__(self, state: AppState) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        weights = state.calibration_config.get('focus', {}).get('weights')
        self.left_scorer = FocusScorer(weights=weights)
        self.right_scorer = FocusScorer(weights=weights)
        self.left_camera = self._open_camera('left')
        self.right_camera = self._open_camera('right')
        self.left_last_detection_at = 0.0
        self.right_last_detection_at = 0.0
        self.left_last_metrics: dict[str, float] = {}
        self.right_last_metrics: dict[str, float] = {}
        self.left_last_visible = False
        self.right_last_visible = False
        board_config = config_from_mapping(state.calibration_config)
        self.expected_corners = (board_config.squares_x - 1) * (
            board_config.squares_y - 1
        )
        self.detector = CharucoDetector(create_board(board_config))
        self.left_view = ImageView('No left image')
        self.right_view = ImageView('No right image')
        self.left_plot = PlotWidget()
        self.right_plot = PlotWidget()
        self.status = StatusPanel()
        layout = QGridLayout(self)
        layout.addWidget(QLabel('Left camera'), 0, 0)
        layout.addWidget(QLabel('Right camera'), 0, 1)
        layout.addWidget(self.left_view, 1, 0)
        layout.addWidget(self.right_view, 1, 1)
        layout.addWidget(self.left_plot, 2, 0)
        layout.addWidget(self.right_plot, 2, 1)
        layout.addWidget(self.status, 3, 0, 1, 2)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(15)

    def _open_camera(self, side: str) -> OpenCvV4L2Camera | None:
        """Open a configured V4L2 camera and report failures in the status panel."""
        try:
            return OpenCvV4L2Camera(settings_from_config(self.state.sensors_config, side))
        except RuntimeError as exc:
            self.state.status[f'{side}_camera'] = str(exc)
            return None

    def refresh(self) -> None:
        """Refresh display from V4L2 capture devices."""
        self._refresh_side('left')
        self._refresh_side('right')
        self.status.set_status('Internal format', 'bgr8')

    def _refresh_side(self, side: str) -> None:
        """Read and score one camera side."""
        camera = self.left_camera if side == 'left' else self.right_camera
        view = self.left_view if side == 'left' else self.right_view
        plot = self.left_plot if side == 'left' else self.right_plot
        scorer = self.left_scorer if side == 'left' else self.right_scorer
        if camera is None:
            self.status.set_status(f'{side.title()} camera',
                                   self.state.status.get(f'{side}_camera', 'not open'))
            return
        image = camera.read()
        if image is None:
            self.status.set_status(f'{side.title()} camera', 'read failed')
            return
        now = time.monotonic()
        last_at_name = f'{side}_last_detection_at'
        metrics_name = f'{side}_last_metrics'
        visible_name = f'{side}_last_visible'
        if now - getattr(self, last_at_name) >= 0.125:
            detection = self.detector.detect(image)
            setattr(self, metrics_name,
                    charuco_quality_metrics(detection, self.expected_corners))
            setattr(self, visible_name, detection.visible)
            setattr(self, last_at_name, now)
            display = self.detector.draw(image, detection)
        else:
            display = image
        score = scorer.score(image, getattr(self, metrics_name))
        plot.add_value(score.score)
        view.set_image(display)
        setattr(self.state, f'{side}_focus', score)
        negotiated = camera.negotiated
        self.status.set_status(f'{side.title()} focus', f'{score.score:.3f}')
        self.status.set_status(
            f'{side.title()} capture',
            f'{negotiated.device} {negotiated.width}x{negotiated.height} '
            f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
        )
        self.status.set_status(
            f'{side.title()} ChArUco',
            'visible' if getattr(self, visible_name) else 'not visible',
        )

    def close(self) -> None:
        """Release camera handles."""
        self.timer.stop()
        for camera in (self.left_camera, self.right_camera):
            if camera is not None:
                camera.release()
