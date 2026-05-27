"""Status label panel for ROS and calibration state."""

from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel, QWidget


class StatusPanel(QWidget):
    """Small key/value status panel."""

    def __init__(self) -> None:
        """Create the panel."""
        super().__init__()
        self._labels: dict[str, QLabel] = {}
        self._layout = QFormLayout(self)

    def set_status(self, key: str, value: object) -> None:
        """Set or update a status field."""
        if key not in self._labels:
            label = QLabel('')
            label.setObjectName('statusValue')
            self._labels[key] = label
            self._layout.addRow(key, label)
        self._labels[key].setText(str(value))
