"""Lightweight focus time-series plot widget."""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class PlotWidget(QWidget):
    """Draw a rolling normalized score plot."""

    def __init__(self, max_points: int = 180) -> None:
        """Create the plot widget."""
        super().__init__()
        self.values: deque[float] = deque(maxlen=max_points)
        self.setMinimumHeight(120)

    def add_value(self, value: float) -> None:
        """Append a score and repaint."""
        self.values.append(float(value))
        self.update()

    def paintEvent(self, event) -> None:
        """Paint the plot."""
        del event
        painter = QPainter(self)
        rect = self.rect().adjusted(8, 8, -8, -8)
        painter.fillRect(self.rect(), QColor('#ffffff'))
        painter.setPen(QPen(QColor('#d0d0d0'), 1))
        painter.drawRect(rect)
        if len(self.values) < 2:
            return
        points = []
        vals = list(self.values)
        for idx, value in enumerate(vals):
            x = rect.left() + idx * rect.width() / max(len(vals) - 1, 1)
            y = rect.bottom() - max(0.0, min(1.0, value)) * rect.height()
            points.append(QPointF(x, y))
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#0a7f68'), 2))
        for start, end in zip(points, points[1:]):
            painter.drawLine(start, end)
        painter.setPen(QPen(QColor('#555'), 1))
        painter.drawText(rect.adjusted(4, 4, -4, -4), Qt.AlignTop, 'Focus score')
