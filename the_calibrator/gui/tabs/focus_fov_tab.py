"""Live focus and approximate FOV tab."""

from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.calibration.focal_fov_estimator import fov_from_focal
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import charuco_quality_metrics
from the_calibrator.focus.scorer import FocusScorer
from the_calibrator.gui.widgets.image_view import ImageView
from the_calibrator.gui.widgets.plot_widget import PlotWidget
from the_calibrator.gui.widgets.status_panel import StatusPanel


class FocusFovTab(QWidget):
    """Show live images, focus scores, and FOV status."""

    def __init__(self, state: AppState) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        weights = state.calibration_config.get('focus', {}).get('weights')
        self.left_scorer = FocusScorer(weights=weights)
        self.right_scorer = FocusScorer(weights=weights)
        self.left_last_fov = None
        self.right_last_fov = None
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

    def refresh(self) -> None:
        """Refresh display from shared state."""
        if self.state.last_left is not None:
            left_image = self.state.last_left.image_bgr
            detection = self.detector.detect(left_image)
            metrics = charuco_quality_metrics(detection, self.expected_corners)
            display = self.detector.draw(left_image, detection)
            self.left_view.set_image(display)
            score = self.left_scorer.score(left_image, metrics)
            self.state.left_focus = score
            self.left_plot.add_value(score.score)
            self.status.set_status('Left focus', f'{score.score:.3f}')
            self.status.set_status('Left ChArUco',
                                   'visible' if detection.visible else 'not visible')
            self.status.set_status('Left input encoding',
                                   self.state.last_left.encoding)
        if self.state.last_right is not None:
            right_image = self.state.last_right.image_bgr
            detection = self.detector.detect(right_image)
            metrics = charuco_quality_metrics(detection, self.expected_corners)
            display = self.detector.draw(right_image, detection)
            self.right_view.set_image(display)
            score = self.right_scorer.score(right_image, metrics)
            self.state.right_focus = score
            self.right_plot.add_value(score.score)
            self.status.set_status('Right focus', f'{score.score:.3f}')
            self.status.set_status('Right ChArUco',
                                   'visible' if detection.visible else 'not visible')
            self.status.set_status('Right input encoding',
                                   self.state.last_right.encoding)
        self.status.set_status('Internal format', 'bgr8')
        self._refresh_fov_status()
        if self.state.last_cloud is not None:
            count = len(self.state.last_cloud.points_xyz)
            self.status.set_status('Cloud', f'{count} pts in {self.state.last_cloud.frame_id}')

    def _refresh_fov_status(self) -> None:
        """Show FOV from CameraInfo when present, otherwise hold last values."""
        self.left_last_fov = self._camera_info_fov(
            self.state.left_info, self.state.last_left, self.left_last_fov
        )
        self.right_last_fov = self._camera_info_fov(
            self.state.right_info, self.state.last_right, self.right_last_fov
        )
        if self.left_last_fov is not None:
            estimate = self.left_last_fov
            self.status.set_status('Left fx/fy',
                                   f'{estimate.fx_px:.1f}/{estimate.fy_px:.1f}')
            self.status.set_status('Left HFOV/VFOV/DFOV',
                                   f'{estimate.hfov_deg:.1f}/'
                                   f'{estimate.vfov_deg:.1f}/'
                                   f'{estimate.dfov_deg:.1f}')
            self.status.set_status('Left FOV status', estimate.status)
        if self.right_last_fov is not None:
            estimate = self.right_last_fov
            self.status.set_status('Right fx/fy',
                                   f'{estimate.fx_px:.1f}/{estimate.fy_px:.1f}')
            self.status.set_status('Right HFOV/VFOV/DFOV',
                                   f'{estimate.hfov_deg:.1f}/'
                                   f'{estimate.vfov_deg:.1f}/'
                                   f'{estimate.dfov_deg:.1f}')
            self.status.set_status('Right FOV status', estimate.status)

    def _camera_info_fov(self, camera_info, image, last_estimate):
        """Return live FOV from CameraInfo or a LAST_VALID held value."""
        if camera_info is not None and len(camera_info.k) >= 6:
            width = int(camera_info.width or (image.image_bgr.shape[1] if image else 800))
            height = int(camera_info.height or (image.image_bgr.shape[0] if image else 600))
            fx = float(camera_info.k[0])
            fy = float(camera_info.k[4])
            if fx > 0.0 and fy > 0.0:
                return fov_from_focal(width, height, fx, fy, 'LIVE_CAMERA_INFO')
        if last_estimate is not None:
            return fov_from_focal(
                int(image.image_bgr.shape[1] if image else 800),
                int(image.image_bgr.shape[0] if image else 600),
                last_estimate.fx_px,
                last_estimate.fy_px,
                'LAST_VALID',
            )
        return None
