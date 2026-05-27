"""Image display widget with BGR conversion."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel


class ImageView(QLabel):
    """A QLabel-based OpenCV BGR image viewer."""

    clicked_image = Signal(float, float)

    def __init__(self, text: str = 'No image') -> None:
        """Create the image view."""
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setStyleSheet('background: #222; color: #ddd;')
        self._image_bgr: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._last_pan_pos = None
        self._crosshair = None

    def set_image(self, image_bgr: np.ndarray | None) -> None:
        """Update the displayed image."""
        self._image_bgr = None if image_bgr is None else image_bgr.copy()
        if image_bgr is None:
            self._pixmap = None
            self.setText('No image')
            self.update()
            return
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        qimage = QImage(rgb.data, w, h, channels * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimage.copy())
        self.setText('')
        self.update()

    def paintEvent(self, event) -> None:
        """Paint the image, pan/zoom transform, and crosshair."""
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#222222'))
        if self._pixmap is None or self._image_bgr is None:
            painter.setPen(QColor('#dddddd'))
            painter.drawText(self.rect(), Qt.AlignCenter, self.text() or 'No image')
            return
        target = self._target_rect()
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        if self._crosshair is not None:
            painter.setPen(QPen(QColor('#00ff88'), 1))
            x = self._crosshair.x()
            y = self._crosshair.y()
            painter.drawLine(QPointF(x, target.top()), QPointF(x, target.bottom()))
            painter.drawLine(QPointF(target.left(), y), QPointF(target.right(), y))

    def mousePressEvent(self, event) -> None:
        """Emit image pixel coordinates for left-clicks or begin right-drag pan."""
        super().mousePressEvent(event)
        if self._image_bgr is None:
            return
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._last_pan_pos = event.position()
            return
        if event.button() != Qt.LeftButton:
            return
        image_point = self._widget_to_image(event.position())
        if image_point is None:
            return
        self._crosshair = event.position()
        self.clicked_image.emit(image_point.x(), image_point.y())
        self.update()

    def mouseMoveEvent(self, event) -> None:
        """Update crosshair or pan while dragging."""
        super().mouseMoveEvent(event)
        if self._last_pan_pos is not None:
            delta = event.position() - self._last_pan_pos
            self._pan += delta
            self._last_pan_pos = event.position()
            self.update()
            return
        if self._widget_to_image(event.position()) is not None:
            self._crosshair = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        """End right/middle-button panning."""
        super().mouseReleaseEvent(event)
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self._last_pan_pos = None

    def wheelEvent(self, event) -> None:
        """Zoom the image around the current view center."""
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self._zoom = max(0.2, min(8.0, self._zoom * factor))
        self.update()

    def _target_rect(self) -> QRectF:
        """Return the current transformed image rectangle."""
        if self._image_bgr is None:
            return QRectF()
        h, w = self._image_bgr.shape[:2]
        base = min(self.width() / max(w, 1), self.height() / max(h, 1))
        width = w * base * self._zoom
        height = h * base * self._zoom
        left = (self.width() - width) / 2.0 + self._pan.x()
        top = (self.height() - height) / 2.0 + self._pan.y()
        return QRectF(left, top, width, height)

    def _widget_to_image(self, point: QPointF) -> QPointF | None:
        """Map widget coordinates to image pixel coordinates."""
        if self._image_bgr is None:
            return None
        target = self._target_rect()
        if not target.contains(point):
            return None
        h, w = self._image_bgr.shape[:2]
        u = (point.x() - target.left()) * w / target.width()
        v = (point.y() - target.top()) * h / target.height()
        return QPointF(u, v)
