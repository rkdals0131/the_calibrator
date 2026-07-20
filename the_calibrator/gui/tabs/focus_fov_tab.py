"""Live V4L2 focus and capture-status tab."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.focus.pipeline import (
    CameraCaptureWorker,
    draw_detection,
    FocusAnalysisConfig,
    FocusAnalysisResult,
    FocusAnalyzer,
    LatestFrameAnalyzer,
    RateMeter,
)
from the_calibrator.focus.scorer import FocusScorer
from the_calibrator.gui.widgets.image_view import ImageView
from the_calibrator.gui.widgets.plot_widget import PlotWidget
from the_calibrator.gui.widgets.status_panel import StatusPanel
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


class _AnalysisSignals(QObject):
    """Queue worker results onto the Qt GUI thread."""

    result_ready = Signal(str, object)
    failed = Signal(str, str)


class FocusFovTab(QWidget):
    """Show live V4L2 images, focus scores, and negotiated capture settings."""

    def __init__(self, state: AppState) -> None:
        """Create the tab and its per-camera capture/analysis workers."""
        super().__init__()
        self.state = state
        self._closed = False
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

        board_config = config_from_mapping(state.calibration_config)
        expected_corners = (board_config.squares_x - 1) * (
            board_config.squares_y - 1
        )
        analysis_config = FocusAnalysisConfig.from_mapping(
            state.calibration_config
        )
        weights = state.calibration_config.get('focus', {}).get('weights')
        self._signals = _AnalysisSignals(self)
        self._signals.result_ready.connect(self._on_analysis_result)
        self._signals.failed.connect(self._on_analysis_error)
        self._analysis_results: dict[str, FocusAnalysisResult] = {}
        self._display_sequences = {'left': -1, 'right': -1}
        self._display_rates = {'left': RateMeter(), 'right': RateMeter()}
        self._capture_workers = {
            side: CameraCaptureWorker(
                self._camera_factory(side)
            )
            for side in ('left', 'right')
        }
        self._analysis_workers = {
            side: LatestFrameAnalyzer(
                FocusAnalyzer(
                    CharucoDetector(create_board(board_config)),
                    expected_corners,
                    FocusScorer(weights=weights),
                    analysis_config,
                ),
                lambda result, side=side: self._signals.result_ready.emit(
                    side, result
                ),
                lambda exc, side=side: self._signals.failed.emit(
                    side, str(exc)
                ),
            )
            for side in ('left', 'right')
        }
        for worker in self._capture_workers.values():
            worker.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(15)

    def _camera_factory(self, side: str):
        """Create a callback that opens and owns one camera in its worker."""
        settings = settings_from_config(self.state.sensors_config, side)
        return lambda: OpenCvV4L2Camera(settings)

    def refresh(self) -> None:
        """Render the newest frames without running capture or analysis here."""
        self._refresh_side('left')
        self._refresh_side('right')
        self.status.set_status('Internal format', 'bgr8')

    def _refresh_side(self, side: str) -> None:
        """Render the newest captured frame for one camera."""
        worker = self._capture_workers[side]
        captured = worker.latest(self._display_sequences[side])
        if captured is None:
            if worker.error:
                self.status.set_status(f'{side.title()} camera', worker.error)
            return
        self._display_sequences[side] = captured.sequence
        self._analysis_workers[side].submit(captured.sequence, captured.image)
        result = self._analysis_results.get(side)
        display = draw_detection(
            captured.image,
            None if result is None else result.detection,
        )
        view = self.left_view if side == 'left' else self.right_view
        view.set_image(display)
        display_fps = self._display_rates[side].tick()
        negotiated = captured.negotiated
        self.status.set_status(
            f'{side.title()} capture',
            f'{negotiated.device} {negotiated.width}x{negotiated.height} '
            f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
        )
        self.status.set_status(
            f'{side.title()} display FPS', f'{display_fps:.1f}'
        )

    def _on_analysis_result(
        self,
        side: str,
        result: FocusAnalysisResult,
    ) -> None:
        """Consume one queued worker result on the Qt GUI thread."""
        if self._closed:
            return
        previous = self._analysis_results.get(side)
        if previous is not None and result.sequence <= previous.sequence:
            return
        self._analysis_results[side] = result
        plot = self.left_plot if side == 'left' else self.right_plot
        plot.add_value(result.score.score)
        setattr(self.state, f'{side}_focus', result.score)
        self.status.set_status(
            f'{side.title()} focus', f'{result.score.score:.3f}'
        )
        self.status.set_status(
            f'{side.title()} analysis FPS', f'{result.analysis_fps:.1f}'
        )
        self.status.set_status(
            f'{side.title()} analysis size',
            f'{result.analysis_size[0]}x{result.analysis_size[1]}',
        )
        self.status.set_status(
            f'{side.title()} ChArUco',
            'visible' if result.visible else 'not visible',
        )

    def _on_analysis_error(self, side: str, message: str) -> None:
        """Show an analysis-worker failure on the Qt GUI thread."""
        if not self._closed:
            self.status.set_status(f'{side.title()} analysis', message)

    def close(self) -> None:
        """Stop workers and release their camera handles."""
        self._closed = True
        self.timer.stop()
        for worker in self._capture_workers.values():
            worker.stop()
        for worker in self._analysis_workers.values():
            worker.stop()
