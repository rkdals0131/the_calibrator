"""Standalone OpenCV/V4L2 live focus tool."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.charuco.quality import charuco_quality_metrics
from the_calibrator.config.loader import load_config_set
from the_calibrator.focus.scorer import FocusScorer
from the_calibrator.video.v4l2_capture import (
    OpenCvV4L2Camera,
    settings_from_config,
)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--left-device', default=None)
    parser.add_argument('--right-device', default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--fps', type=float, default=None)
    parser.add_argument('--fourcc', default=None)
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--gain', type=int, default=None)
    parser.add_argument('--gamma', type=float, default=1.6)
    parser.add_argument('--detect-hz', type=float, default=8.0)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _camera(config, side: str, args: argparse.Namespace) -> OpenCvV4L2Camera | None:
    """Open one configured camera side."""
    overrides = {
        'device': args.left_device if side == 'left' else args.right_device,
        'width': args.width,
        'height': args.height,
        'fps': args.fps,
        'fourcc': args.fourcc,
        'exposure': args.exposure,
        'gain': args.gain,
    }
    try:
        return OpenCvV4L2Camera(settings_from_config(config, side, overrides))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return None


def _draw_overlay(image, side: str, score: float, visible: bool,
                  negotiated, fps: float):
    """Draw focus information on a frame."""
    output = image.copy()
    lines = [
        f'{side}: focus {score * 100.0:5.1f}',
        f'{negotiated.device} {negotiated.width}x{negotiated.height} '
        f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
        f'display fps {fps:4.1f}',
        f'ChArUco: {"visible" if visible else "not visible"}',
        'q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return output


def main(argv: list[str] | None = None) -> int:
    """Run the OpenCV live focus tool."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(args.sensors_config, args.calibration_config)
    board_config = config_from_mapping(configs.calibration)
    expected = (board_config.squares_x - 1) * (board_config.squares_y - 1)
    detector = CharucoDetector(create_board(board_config))
    cameras = {
        'left': _camera(configs.sensors, 'left', args),
        'right': _camera(configs.sensors, 'right', args),
    }
    cameras = {side: camera for side, camera in cameras.items() if camera is not None}
    if not cameras:
        return 1
    scorers = {
        side: FocusScorer(
            weights=configs.calibration.get('focus', {}).get('weights'),
            gamma=args.gamma,
        )
        for side in cameras
    }
    metrics = {side: {} for side in cameras}
    visible = {side: False for side in cameras}
    last_detection = {side: 0.0 for side in cameras}
    frame_count = {side: 0 for side in cameras}
    fps_start = {side: time.monotonic() for side in cameras}
    fps_value = {side: 0.0 for side in cameras}
    detect_interval = 1.0 / max(float(args.detect_hz), 0.1)
    try:
        while True:
            for side, camera in cameras.items():
                frame = camera.read()
                if frame is None:
                    continue
                now = time.monotonic()
                if now - last_detection[side] >= detect_interval:
                    detection = detector.detect(frame)
                    metrics[side] = charuco_quality_metrics(detection, expected)
                    visible[side] = detection.visible
                    last_detection[side] = now
                    display = detector.draw(frame, detection)
                else:
                    display = frame
                score = scorers[side].score(frame, metrics[side])
                frame_count[side] += 1
                elapsed = now - fps_start[side]
                if elapsed >= 1.0:
                    fps_value[side] = frame_count[side] / elapsed
                    frame_count[side] = 0
                    fps_start[side] = now
                cv2.imshow(
                    f'the_calibrator {side}',
                    _draw_overlay(display, side, score.score, visible[side],
                                  camera.negotiated, fps_value[side]),
                )
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
    finally:
        for camera in cameras.values():
            camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
