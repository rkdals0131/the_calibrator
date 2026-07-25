"""ROS image-topic live focus tool with an OpenCV HUD."""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
import threading

import cv2

from the_calibrator.charuco.board import config_from_mapping, create_board
from the_calibrator.charuco.detector import CharucoDetector
from the_calibrator.config.loader import load_config_set
from the_calibrator.focus.pipeline import (
    draw_detection,
    FocusAnalysisConfig,
    FocusAnalysisResult,
    FocusAnalyzer,
    LatestFrameAnalyzer,
    RateMeter,
)
from the_calibrator.focus.scorer import FocusScorer


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--gamma', type=float, default=1.6)
    parser.add_argument('--detect-hz', type=float, default=8.0)
    parser.add_argument('--analysis-scale', type=float, default=None)
    parser.add_argument('--fft-hz', type=float, default=None)
    parser.add_argument(
        '--roi-mode', choices=('full_image', 'center', 'charuco'), default=None
    )
    parser.add_argument('--roi-fraction', type=float, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _draw_overlay(image, side: str, score: float, visible: bool,
                  source, receive_fps: float,
                  display_fps: float, analysis_fps: float,
                  analysis_size: tuple[int, int] | None):
    """Draw focus information on a frame."""
    output = image.copy()
    lines = [
        f'{side}: focus {score * 100.0:5.1f}',
        f'{source.topic} [{source.transport}]',
        f'{source.width}x{source.height} {source.encoding} '
        f'@ {receive_fps:.1f} Hz',
        f'header: {source.frame_id or "(no frame_id)"} '
        f'{source.stamp_sec:.6f}',
        f'display fps {display_fps:4.1f}  analysis fps {analysis_fps:4.1f}',
        (
            'analysis: pending'
            if analysis_size is None
            else f'analysis: {analysis_size[0]}x{analysis_size[1]}'
        ),
        f'ChArUco: {"visible" if visible else "not visible"}',
        'q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return output


def _analysis_config(
    calibration: dict,
    args: argparse.Namespace,
) -> FocusAnalysisConfig:
    """Combine config defaults with explicit CLI analysis overrides."""
    config = FocusAnalysisConfig.from_mapping(calibration)
    overrides = {
        'scale': args.analysis_scale,
        'fft_hz': args.fft_hz,
        'roi_mode': args.roi_mode,
        'roi_fraction': args.roi_fraction,
    }
    values = {name: value for name, value in overrides.items() if value is not None}
    values['detect_hz'] = args.detect_hz
    return replace(config, **values)


def main(argv: list[str] | None = None) -> int:
    """Run the ROS-backed OpenCV live focus tool."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    from the_calibrator.ros.focus_image_source import RosFocusImageNode

    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(args.sensors_config, args.calibration_config)
    board_config = config_from_mapping(configs.calibration)
    expected = (board_config.squares_x - 1) * (board_config.squares_y - 1)
    analysis_config = _analysis_config(configs.calibration, args)
    sides = ('left', 'right')
    results: dict[str, FocusAnalysisResult] = {}
    results_lock = threading.Lock()

    def store_result(side: str, result: FocusAnalysisResult) -> None:
        with results_lock:
            results[side] = result

    def report_analysis_error(side: str, exc: Exception) -> None:
        print(f'{side} focus analysis failed: {exc}', file=sys.stderr)

    analysis_workers = {}
    display_rates = {side: RateMeter() for side in sides}
    displayed_sequence = {side: -1 for side in sides}
    reported_errors: dict[str, str | None] = {side: None for side in sides}
    owns_ros_context = not rclpy.ok()
    image_node = None
    executor = None
    spin_thread = None
    try:
        if owns_ros_context:
            rclpy.init(args=None)
        image_node = RosFocusImageNode(configs.sensors)
        executor = SingleThreadedExecutor()
        executor.add_node(image_node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        analysis_workers = {
            side: LatestFrameAnalyzer(
                FocusAnalyzer(
                    CharucoDetector(create_board(board_config)),
                    expected,
                    FocusScorer(
                        weights=configs.calibration.get('focus', {}).get('weights'),
                        gamma=args.gamma,
                    ),
                    analysis_config,
                ),
                lambda result, side=side: store_result(side, result),
                lambda exc, side=side: report_analysis_error(side, exc),
            )
            for side in sides
        }
        while rclpy.ok():
            for side in sides:
                captured = image_node.latest(side, displayed_sequence[side])
                if captured is None:
                    error = image_node.error(side)
                    if error and error != reported_errors[side]:
                        print(f'{side} ROS image: {error}', file=sys.stderr)
                        reported_errors[side] = error
                    continue
                displayed_sequence[side] = captured.sequence
                analysis_workers[side].submit(captured.sequence, captured.image)
                display_fps = display_rates[side].tick()
                with results_lock:
                    result = results.get(side)
                display = draw_detection(
                    captured.image,
                    None if result is None else result.detection,
                )
                cv2.imshow(
                    f'the_calibrator {side}',
                    _draw_overlay(
                        display,
                        side,
                        0.0 if result is None else result.score.score,
                        False if result is None else result.visible,
                        captured.source,
                        captured.capture_fps,
                        display_fps,
                        0.0 if result is None else result.analysis_fps,
                        None if result is None else result.analysis_size,
                    ),
                )
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                return 0
        return 1
    finally:
        for worker in analysis_workers.values():
            worker.stop()
        if executor is not None:
            executor.shutdown(timeout_sec=2.0)
        if spin_thread is not None:
            spin_thread.join(timeout=2.0)
        if image_node is not None:
            image_node.destroy_node()
        if owns_ros_context and rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
