"""FOV simulator tab."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QWidget

from the_calibrator.gui.widgets.top_view_widget import (
    FovSimulatorControls,
    TopViewWidget,
)


class FovSimulatorTab(QWidget):
    """Host the top-view simulator and controls."""

    def __init__(self, vehicle_view_config: dict[str, object]) -> None:
        """Create the tab."""
        super().__init__()
        top_view = TopViewWidget(vehicle_view_config)
        controls = FovSimulatorControls(top_view)
        layout = QHBoxLayout(self)
        layout.addWidget(top_view, 1)
        layout.addWidget(controls)
