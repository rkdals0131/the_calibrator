"""PySide6 GUI entry point for focus/FOV utilities."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.app.theme import stylesheet
from the_calibrator.config.loader import load_config_set
from the_calibrator.gui.tabs.focus_fov_tab import FocusFovTab
from the_calibrator.gui.tabs.fov_simulator_tab import FovSimulatorTab


class MainWindow(QMainWindow):
    """Main GUI window containing only live focus/FOV and FOV simulation."""

    def __init__(self, state: AppState) -> None:
        """Create the main window."""
        super().__init__()
        self.state = state
        self.setWindowTitle('the_calibrator')
        tabs = QTabWidget()
        self.focus_tab = FocusFovTab(state)
        tabs.addTab(self.focus_tab, 'Live Focus / FOV')
        tabs.addTab(FovSimulatorTab(state.vehicle_view_config), 'FOV Simulator')
        self.setCentralWidget(tabs)

    def closeEvent(self, event) -> None:
        """Release camera handles during GUI shutdown."""
        self.focus_tab.close()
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
    state = AppState(configs.sensors, configs.calibration, configs.vehicle_view,
                     session_dir=None)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(stylesheet())
    window = MainWindow(state)
    window.resize(1280, 820)
    window.show()
    return int(app.exec())


if __name__ == '__main__':
    raise SystemExit(main())
