"""PySide6 GUI entry point for the calibration workstation."""

from __future__ import annotations

import argparse
import sys
from threading import Thread

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

from the_calibrator.app.app_state import AppState
from the_calibrator.app.theme import stylesheet
from the_calibrator.config.loader import load_config_set
from the_calibrator.gui.tabs.extrinsic_picker_tab import ExtrinsicPickerTab
from the_calibrator.gui.tabs.focus_fov_tab import FocusFovTab
from the_calibrator.gui.tabs.fov_simulator_tab import FovSimulatorTab
from the_calibrator.gui.tabs.intrinsic_tab import IntrinsicTab
from the_calibrator.gui.tabs.projection_verify_tab import ProjectionVerifyTab
from the_calibrator.gui.tabs.snapshot_tab import SnapshotTab
from the_calibrator.ros.ros_bridge import init_ros_if_needed, RosBridge
from the_calibrator.storage.session import SessionManager


class MainWindow(QMainWindow):
    """Main GUI window containing the documented calibration tabs."""

    def __init__(self, state: AppState, bridge: RosBridge,
                 session: SessionManager) -> None:
        """Create the main window."""
        super().__init__()
        self.state = state
        self.bridge = bridge
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.bridge)
        self.ros_thread = Thread(target=self._spin_ros, daemon=True)
        self.ros_thread.start()
        self.setWindowTitle('the_calibrator')
        tabs = QTabWidget()
        self.focus_tab = FocusFovTab(state)
        tabs.addTab(self.focus_tab, 'Live Focus / FOV')
        tabs.addTab(IntrinsicTab(state), 'Intrinsic')
        tabs.addTab(SnapshotTab(state, session), 'Snapshot')
        tabs.addTab(ExtrinsicPickerTab(state), 'Extrinsic Picker')
        tabs.addTab(ProjectionVerifyTab(state, bridge), 'Projection Verify')
        tabs.addTab(FovSimulatorTab(state.vehicle_view_config), 'FOV Simulator')
        self.setCentralWidget(tabs)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh_from_bridge)
        self.timer.start(30)

    def _spin_ros(self) -> None:
        """Spin ROS callbacks in a background worker so the GUI stays live."""
        while rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.1)
            except ExternalShutdownException:
                return

    def refresh_from_bridge(self) -> None:
        """Copy latest ROS data into GUI state and refresh live widgets."""
        sample = self.bridge.latest_sample()
        if sample.left is not None:
            self.state.last_left = sample.left
        if sample.right is not None:
            self.state.last_right = sample.right
        if sample.cloud is not None:
            self.state.last_cloud = sample.cloud
        self.state.last_synced_sample = self.bridge.latest_synced_sample()
        self.state.left_info = self.bridge.left_info
        self.state.right_info = self.bridge.right_info
        self.focus_tab.refresh()

    def closeEvent(self, event) -> None:
        """Stop the background ROS executor during GUI shutdown."""
        self.executor.shutdown()
        super().closeEvent(event)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse GUI command-line arguments while tolerating ROS args."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--vehicle-view-config', default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the GUI application."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(args.sensors_config, args.calibration_config,
                              args.vehicle_view_config)
    session = SessionManager.from_config(configs.sensors)
    session.start()
    state = AppState(configs.sensors, configs.calibration, configs.vehicle_view,
                     session_dir=session.current_dir)
    init_ros_if_needed()
    bridge = RosBridge(configs.sensors)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(stylesheet())
    window = MainWindow(state, bridge, session)
    window.resize(1280, 820)
    window.show()
    result = app.exec()
    bridge.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return int(result)


if __name__ == '__main__':
    raise SystemExit(main())
