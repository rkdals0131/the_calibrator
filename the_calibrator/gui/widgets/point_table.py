"""Correspondence table widget."""

from __future__ import annotations

from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

from the_calibrator.calibration.extrinsic import Correspondence


class PointTable(QTableWidget):
    """Display manually selected correspondence pairs."""

    HEADERS = ['id', 'u', 'v', 'x', 'y', 'z', 'source']

    def __init__(self) -> None:
        """Create the table."""
        super().__init__(0, len(self.HEADERS))
        self.setHorizontalHeaderLabels(self.HEADERS)

    def set_correspondences(self, correspondences: list[Correspondence]) -> None:
        """Replace table contents with correspondence rows."""
        self.setRowCount(len(correspondences))
        for row, item in enumerate(correspondences):
            values = [
                item.id,
                item.image_uv[0],
                item.image_uv[1],
                item.lidar_xyz[0],
                item.lidar_xyz[1],
                item.lidar_xyz[2],
                item.source,
            ]
            for col, value in enumerate(values):
                self.setItem(row, col, QTableWidgetItem(str(value)))
        self.resizeColumnsToContents()
