"""Formula Student top-view FOV simulator widget."""

from __future__ import annotations

from math import cos, radians, sin

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel, QSlider, QVBoxLayout, QWidget

from the_calibrator.calibration.focal_fov_estimator import traffic_light_pixels


class TopViewWidget(QWidget):
    """Draw lanes, vehicle footprint, camera sectors, and signal estimate."""

    def __init__(self, config: dict[str, object]) -> None:
        """Create the simulator widget."""
        super().__init__()
        self.config = config
        simulator = config.get('simulator', {})
        sliders = simulator.get('sliders', {})
        self.left_hfov = float(sliders.get('hfov_default_deg', 80))
        self.right_hfov = float(sliders.get('hfov_default_deg', 80))
        self.left_yaw = float(sliders.get('left_yaw_default_deg', 20))
        self.right_yaw = float(sliders.get('right_yaw_default_deg', -20))
        self.pixel_label = QLabel('')
        self._refresh_label()

    def _refresh_label(self) -> None:
        """Refresh the traffic light pixel estimate label."""
        simulator = self.config.get('simulator', {})
        light = self.config.get('traffic_light', {})
        px = traffic_light_pixels(
            int(simulator.get('image_width_px', 800)),
            self.left_hfov,
            float(light.get('lamp_diameter_m', 0.3)),
            float(light.get('distance_m', 30.0)),
        )
        self.pixel_label.setText(f'30m traffic light lamp: {px:.1f}px')

    def paintEvent(self, event) -> None:
        """Paint the top-view simulator."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor('#fbfbfb'))
        center = QPointF(self.width() / 2.0, self.height() * 0.80)
        scale = max(8.0, self.height() / 36.0)
        road = self.config.get('road', {})
        lane_width = float(road.get('lane_width_m', 3.5)) * scale
        painter.setPen(QPen(QColor('#bbbbbb'), 1, Qt.DashLine))
        for offset in (-lane_width, 0, lane_width):
            painter.drawLine(QPointF(center.x() + offset, 0),
                             QPointF(center.x() + offset, self.height()))
        painter.setPen(QPen(QColor('#dddddd'), 1))
        for distance in self.config.get('simulator', {}).get('range_arcs_m', [10, 20, 30]):
            radius = float(distance) * scale
            painter.drawArc(QRectF(center.x() - radius, center.y() - radius,
                                   radius * 2, radius * 2), 0, 180 * 16)
        vehicle = self.config.get('vehicle', {})
        painter.setPen(QPen(QColor('#222'), 2))
        painter.setBrush(QColor('#e8f0f2'))
        painter.drawRect(QRectF(center.x() - float(vehicle.get('width_m', 1.4)) * scale / 2,
                                center.y() - float(vehicle.get('length_m', 2.8)) * scale,
                                float(vehicle.get('width_m', 1.4)) * scale,
                                float(vehicle.get('length_m', 2.8)) * scale))
        self._draw_sector(painter, center, self.left_yaw, self.left_hfov,
                          QColor(0, 128, 255, 80), scale)
        self._draw_sector(painter, center, self.right_yaw, self.right_hfov,
                          QColor(255, 128, 0, 80), scale)
        self._draw_camera_plane(painter)

    def _draw_sector(self, painter: QPainter, origin: QPointF, yaw_deg: float,
                     hfov_deg: float, color: QColor, scale: float) -> None:
        """Draw a camera field-of-view sector."""
        length = 30.0 * scale
        left = radians(90.0 - yaw_deg - hfov_deg / 2.0)
        right = radians(90.0 - yaw_deg + hfov_deg / 2.0)
        p1 = QPointF(
            origin.x() + cos(left) * length,
            origin.y() - sin(left) * length,
        )
        p2 = QPointF(
            origin.x() + cos(right) * length,
            origin.y() - sin(right) * length,
        )
        painter.setPen(QPen(color.darker(), 1))
        painter.setBrush(color)
        painter.drawPolygon([origin, p1, p2])

    def _draw_camera_plane(self, painter: QPainter) -> None:
        """Draw a mini 800x600 camera plane and traffic-light footprint."""
        simulator = self.config.get('simulator', {})
        light = self.config.get('traffic_light', {})
        image_w = int(simulator.get('image_width_px', 800))
        image_h = int(simulator.get('image_height_px', 600))
        plane_w = min(180.0, self.width() * 0.28)
        plane_h = plane_w * image_h / max(image_w, 1)
        rect = QRectF(self.width() - plane_w - 16.0, 16.0, plane_w, plane_h)
        painter.setPen(QPen(QColor('#333333'), 1))
        painter.setBrush(QColor('#f7f7f7'))
        painter.drawRect(rect)
        lamp_px = traffic_light_pixels(
            image_w,
            self.left_hfov,
            float(light.get('lamp_diameter_m', 0.3)),
            float(light.get('distance_m', 30.0)),
        )
        lamp_size = max(2.0, lamp_px * rect.width() / image_w)
        center = rect.center()
        painter.setBrush(QColor('#2ecc71'))
        painter.drawEllipse(center, lamp_size / 2.0, lamp_size / 2.0)
        painter.setPen(QPen(QColor('#555555'), 1))
        painter.drawText(rect.adjusted(4, 4, -4, -4),
                         Qt.AlignLeft | Qt.AlignBottom,
                         f'{image_w}x{image_h}')


class FovSimulatorControls(QWidget):
    """Slider controls around the top-view simulator."""

    def __init__(self, top_view: TopViewWidget) -> None:
        """Create simulator controls."""
        super().__init__()
        self.top_view = top_view
        layout = QVBoxLayout(self)
        layout.addWidget(top_view.pixel_label)
        self._add_slider(layout, 'Left HFOV', 40, 120, int(top_view.left_hfov),
                         lambda value: setattr(top_view, 'left_hfov', value))
        self._add_slider(layout, 'Right HFOV', 40, 120, int(top_view.right_hfov),
                         lambda value: setattr(top_view, 'right_hfov', value))
        self._add_slider(layout, 'Left yaw', -60, 60, int(top_view.left_yaw),
                         lambda value: setattr(top_view, 'left_yaw', value))
        self._add_slider(layout, 'Right yaw', -60, 60, int(top_view.right_yaw),
                         lambda value: setattr(top_view, 'right_yaw', value))

    def _add_slider(self, layout: QVBoxLayout, name: str, min_value: int,
                    max_value: int, value: int, setter) -> None:
        """Add a labeled horizontal slider."""
        label = QLabel(f'{name}: {value}')
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_value, max_value)
        slider.setValue(value)

        def changed(new_value: int) -> None:
            setter(new_value)
            label.setText(f'{name}: {new_value}')
            self.top_view._refresh_label()
            self.top_view.update()

        slider.valueChanged.connect(changed)
        layout.addWidget(label)
        layout.addWidget(slider)
