"""Interactive OpenCV image-point picker."""

from __future__ import annotations

import cv2
import numpy as np


def pick_image_points(
    image: np.ndarray,
    title: str = 'Pick image points',
) -> list[tuple[float, float]]:
    """Pick image points with zoom, pan, undo, and redo."""
    points: list[tuple[float, float]] = []
    redo: list[tuple[float, float]] = []
    window_w = min(1280, image.shape[1])
    window_h = min(720, image.shape[0])
    base_scale = min(window_w / image.shape[1], window_h / image.shape[0])
    zoom = base_scale
    min_zoom = base_scale
    origin = [0.0, 0.0]
    dragging = False
    last_mouse = (0, 0)
    window = f'{title}: wheel zoom, drag pan, u undo, r redo, q finish'

    def clamp_origin() -> None:
        visible_w = min(image.shape[1], window_w / zoom)
        visible_h = min(image.shape[0], window_h / zoom)
        origin[0] = float(np.clip(origin[0], 0, max(0.0, image.shape[1] - visible_w)))
        origin[1] = float(np.clip(origin[1], 0, max(0.0, image.shape[0] - visible_h)))

    def view_geometry() -> tuple[float, float, int, int, int, int]:
        visible_w = min(image.shape[1], window_w / zoom)
        visible_h = min(image.shape[0], window_h / zoom)
        display_w = int(round(visible_w * zoom))
        display_h = int(round(visible_h * zoom))
        pad_x = max(0, (window_w - display_w) // 2)
        pad_y = max(0, (window_h - display_h) // 2)
        return visible_w, visible_h, display_w, display_h, pad_x, pad_y

    def screen_to_image(x: int, y: int) -> tuple[float, float] | None:
        _visible_w, _visible_h, display_w, display_h, pad_x, pad_y = view_geometry()
        if not (pad_x <= x < pad_x + display_w and pad_y <= y < pad_y + display_h):
            return None
        return origin[0] + (x - pad_x) / zoom, origin[1] + (y - pad_y) / zoom

    def render() -> np.ndarray:
        clamp_origin()
        visible_w, visible_h, display_w, display_h, pad_x, pad_y = view_geometry()
        x0 = int(round(origin[0]))
        y0 = int(round(origin[1]))
        x1 = int(min(image.shape[1], round(origin[0] + visible_w)))
        y1 = int(min(image.shape[0], round(origin[1] + visible_h)))
        crop = image[y0:y1, x0:x1]
        display = np.zeros((window_h, window_w, 3), dtype=np.uint8)
        resized = cv2.resize(
            crop,
            (display_w, display_h),
            interpolation=cv2.INTER_AREA if zoom <= 1.0 else cv2.INTER_LINEAR,
        )
        display[pad_y:pad_y + display_h, pad_x:pad_x + display_w] = resized
        for idx, (u, v) in enumerate(points, start=1):
            sx = pad_x + int((u - origin[0]) * zoom)
            sy = pad_y + int((v - origin[1]) * zoom)
            if pad_x <= sx < pad_x + display_w and pad_y <= sy < pad_y + display_h:
                cv2.circle(display, (sx, sy), 5, (0, 0, 255), -1)
                cv2.putText(
                    display,
                    str(idx),
                    (sx + 8, sy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
        help_text = 'left: add  wheel: zoom  drag: pan  u/r: undo/redo  q: done'
        cv2.putText(
            display,
            help_text,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            lineType=cv2.LINE_AA,
        )
        return display

    def on_mouse(event, x, y, flags, _param):
        nonlocal dragging, last_mouse, zoom
        if event == cv2.EVENT_LBUTTONDOWN:
            point = screen_to_image(x, y)
            if point is not None:
                points.append(point)
                redo.clear()
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            dragging = True
            last_mouse = (x, y)
        elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            dragging = False
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            dx = x - last_mouse[0]
            dy = y - last_mouse[1]
            origin[0] -= dx / zoom
            origin[1] -= dy / zoom
            last_mouse = (x, y)
            clamp_origin()
        elif event == cv2.EVENT_MOUSEWHEEL:
            before = screen_to_image(x, y)
            if before is None:
                return
            zoom *= 1.25 if mouse_wheel_delta(flags) > 0 else 0.8
            zoom = float(np.clip(zoom, min_zoom, 12.0))
            _visible_w, _visible_h, _display_w, _display_h, pad_x, pad_y = (
                view_geometry()
            )
            origin[0] = before[0] - (x - pad_x) / zoom
            origin[1] = before[1] - (y - pad_y) / zoom
            clamp_origin()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, window_w, window_h)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            cv2.imshow(window, render())
            key = cv2.waitKey(10) & 0xFF
            if key == ord('u') and points:
                redo.append(points.pop())
            elif key == ord('r') and redo:
                points.append(redo.pop())
            elif key in (27, ord('q'), 13):
                return points
    finally:
        cv2.destroyWindow(window)


def mouse_wheel_delta(flags: int) -> int:
    """Return the OpenCV mouse-wheel delta from callback flags."""
    if hasattr(cv2, 'getMouseWheelDelta'):
        return int(cv2.getMouseWheelDelta(flags))
    delta = (int(flags) >> 16) & 0xFFFF
    return delta - 0x10000 if delta & 0x8000 else delta
