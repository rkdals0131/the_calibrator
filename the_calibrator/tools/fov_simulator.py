"""Standalone FOV simulator launcher."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget

from the_calibrator.app.theme import stylesheet
from the_calibrator.config.loader import load_config_set
from the_calibrator.gui.tabs.fov_simulator_tab import FovSimulatorTab


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--vehicle-view-config', default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the FOV simulator as a standalone Python GUI."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(vehicle_view_path=args.vehicle_view_config)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(stylesheet())
    window = QWidget()
    window.setWindowTitle('the_calibrator FOV simulator')
    layout = QHBoxLayout(window)
    layout.addWidget(FovSimulatorTab(configs.vehicle_view))
    window.resize(920, 640)
    window.show()
    return int(app.exec())


if __name__ == '__main__':
    raise SystemExit(main())
