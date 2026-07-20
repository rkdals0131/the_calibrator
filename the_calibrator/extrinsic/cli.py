"""Command-line orchestration for camera-from-LiDAR extrinsic calibration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

FONT_DIR_CANDIDATES = (
    '/usr/share/fonts/truetype/dejavu',
    '/usr/share/fonts/truetype/liberation2',
    '/usr/share/fonts',
)


def _configure_qt_fonts() -> None:
    """Point OpenCV Qt at an existing font directory when one is available."""
    current = os.environ.get('QT_QPA_FONTDIR')
    if current and Path(current).exists():
        return
    for font_path in FONT_DIR_CANDIDATES:
        if Path(font_path).exists():
            os.environ['QT_QPA_FONTDIR'] = font_path
            break


_configure_qt_fonts()
os.environ.setdefault('QT_LOGGING_RULES', 'qt.qpa.fonts=false')

import cv2  # noqa: E402

_configure_qt_fonts()

import numpy as np  # noqa: E402
import rclpy  # noqa: E402

from the_calibrator.calibration.extrinsic import (  # noqa: E402
    Correspondence,
    correspondence_from_dict,
)
from the_calibrator.calibration.projection import (  # noqa: E402
    CameraModel,
    project_camera_points,
)
from the_calibrator.config.loader import load_config_set  # noqa: E402
from the_calibrator.extrinsic.artifact_writer import (  # noqa: E402
    publish_solution as _publish_solution,
)
from the_calibrator.extrinsic.capture_ros import (  # noqa: E402
    ExtrinsicCaptureNode,
    wait_for_synced_sample as _wait_for_synced_sample,
)
from the_calibrator.extrinsic.capture_v4l2 import (  # noqa: E402
    LatestCloudNode,
    v4l2_overrides as _v4l2_overrides,
)
from the_calibrator.extrinsic.cloud_picker import (  # noqa: E402
    pick_cloud_points as _pick_cloud_points,
    picker_cloud as _picker_cloud,
    rainbow_bgr as _rainbow_bgr,
)
from the_calibrator.extrinsic.image_picker import (  # noqa: E402
    pick_image_points as _pick_image_points_from_image,
)
from the_calibrator.extrinsic.session import ExtrinsicSession  # noqa: E402
from the_calibrator.extrinsic.solver_service import (  # noqa: E402
    prepare_extrinsic,
    PreparedExtrinsic,
    QualityThresholds,
)
from the_calibrator.storage.calibration_paths import (  # noqa: E402
    latest_calibration_path,
)
from the_calibrator.storage.yaml_io import read_yaml, write_yaml  # noqa: E402
from the_calibrator.video.v4l2_capture import (  # noqa: E402
    OpenCvV4L2Camera,
    settings_from_config,
)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', choices=['left', 'right'], default='left')
    parser.add_argument('--source', choices=['ros', 'v4l2'], default='ros')
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--intrinsic', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--min-correspondences', type=int, default=None)
    parser.add_argument('--timeout-sec', type=float, default=30.0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--height', type=int, default=None)
    parser.add_argument('--fps', type=float, default=None)
    parser.add_argument('--fourcc', default=None)
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--gain', type=int, default=None)
    parser.add_argument('--resume-correspondences', default=None)
    parser.add_argument('--cloud-accumulation-frames', type=int, default=1)
    parser.add_argument('--roi-x-min', type=float, default=None)
    parser.add_argument('--roi-x-max', type=float, default=None)
    parser.add_argument('--roi-y-min', type=float, default=None)
    parser.add_argument('--roi-y-max', type=float, default=None)
    parser.add_argument('--roi-z-min', type=float, default=None)
    parser.add_argument('--roi-z-max', type=float, default=None)
    args, _unknown = parser.parse_known_args(argv)
    return args


def _sync_stamp(sample) -> float:
    """Return the synchronized sample stamp used for duplicate capture checks."""
    if sample.image is None or sample.cloud is None:
        raise ValueError('Need synchronized image and cloud data')
    return max(sample.image.stamp_sec, sample.cloud.stamp_sec)


def _matrix_data(mapping: dict) -> np.ndarray:
    """Read a matrix from ROS camera-info style YAML."""
    rows = int(mapping.get('rows', 3))
    cols = int(mapping.get('cols', mapping.get('columns', 3)))
    return np.asarray(mapping['data'], dtype=np.float64).reshape(rows, cols)


def _camera_model(path: Path) -> CameraModel:
    """Load a CameraModel from intrinsic YAML."""
    data = read_yaml(path)
    width = int(data.get('image_width', data.get('image_size', {}).get('width', 0)))
    height = int(data.get('image_height', data.get('image_size', {}).get('height', 0)))
    matrix = _matrix_data(data['camera_matrix'])
    distortion = _matrix_data(data['distortion_coefficients']).reshape(-1, 1)
    return CameraModel(
        width=width,
        height=height,
        camera_matrix=matrix,
        distortion=distortion,
        distortion_model=str(data.get('distortion_model', 'plumb_bob')),
    )


def _row_to_correspondence(index: int, row: object) -> Correspondence:
    """Convert one [x, y, z, u, v] row into a correspondence."""
    values = [float(value) for value in row]
    if len(values) not in {5, 6}:
        raise ValueError('Each row must be [x, y, z, u, v] or [id, x, y, z, u, v]')
    if len(values) == 6:
        index = int(values.pop(0))
    return Correspondence(
        id=index,
        lidar_xyz=(values[0], values[1], values[2]),
        image_uv=(values[3], values[4]),
    )


def _load_correspondences(path: Path) -> list[Correspondence]:
    """Load simple YAML rows, legacy YAML, or legacy CSV correspondences."""
    if path.suffix.lower() in {'.txt', '.csv'}:
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [float(value) for value in line.split(',')]
            if len(parts) == 5:
                rows.append([parts[2], parts[3], parts[4], parts[0], parts[1]])
        return [
            _row_to_correspondence(index, row)
            for index, row in enumerate(rows, start=1)
        ]
    data = read_yaml(path)
    if 'points' in data:
        return [
            _row_to_correspondence(index, row)
            for index, row in enumerate(data.get('points', []), start=1)
        ]
    return [
        correspondence_from_dict(row)
        for row in data.get('correspondences', [])
    ]


def _make_correspondences(
    image_points: list[tuple[float, float]],
    cloud_points: list[tuple[float, float, float]],
) -> list[Correspondence]:
    """Pair picked image/cloud points in click order."""
    if len(image_points) != len(cloud_points):
        raise ValueError(
            f'Image/LiDAR selection count mismatch: '
            f'{len(image_points)} != {len(cloud_points)}; sample discarded'
        )
    count = len(image_points)
    return [
        Correspondence(
            id=index + 1,
            lidar_xyz=cloud_points[index],
            image_uv=image_points[index],
        )
        for index in range(count)
    ]


def _write_correspondences(
    path: Path,
    correspondences: list[Correspondence],
) -> Path:
    """Write latest correspondences as [x, y, z, u, v] rows."""
    rows = [
        [
            item.lidar_xyz[0],
            item.lidar_xyz[1],
            item.lidar_xyz[2],
            item.image_uv[0],
            item.image_uv[1],
        ]
        for item in correspondences
    ]
    return write_yaml(path, {'columns': ['x', 'y', 'z', 'u', 'v'], 'points': rows})


def _quality_thresholds(calibration_config: dict) -> QualityThresholds:
    """Load the one canonical set of extrinsic promotion thresholds."""
    config = calibration_config.get('extrinsic', {}).get('quality', {})
    return QualityThresholds(
        max_mean_error_px=float(config.get('max_mean_error_px', 5.0)),
        max_p95_error_px=float(config.get('max_p95_error_px', 8.0)),
        min_inlier_ratio=float(config.get('min_inlier_ratio', 0.7)),
        min_positive_depth_ratio=float(
            config.get('min_positive_depth_ratio', 1.0)
        ),
    )


def _prepare_solution(
    args: argparse.Namespace,
    sensors_config: dict,
    calibration_config: dict,
    session: ExtrinsicSession,
) -> tuple[PreparedExtrinsic, Path, CameraModel]:
    """Validate and solve a session without writing any artifacts."""
    intrinsic = Path(args.intrinsic) if args.intrinsic else latest_calibration_path(
        sensors_config, args.camera, 'intrinsic'
    )
    camera = _camera_model(intrinsic)
    if (camera.width, camera.height) != session.intrinsic_image_size:
        raise ValueError('Session intrinsic size changed during capture')
    extrinsic_config = calibration_config.get('extrinsic', {})
    minimum = (
        int(args.min_correspondences)
        if args.min_correspondences is not None
        else int(extrinsic_config.get('min_correspondences', 6))
    )
    prepared = prepare_extrinsic(
        session.correspondences,
        camera,
        source_frame=session.source_frame,
        target_frame=session.target_frame,
        min_correspondences=minimum,
        thresholds=_quality_thresholds(calibration_config),
        ransac_reprojection_error_px=float(
            extrinsic_config.get('ransac_reprojection_error_px', 5.0)
        ),
    )
    return prepared, intrinsic, camera


def _review_solution(
    image: np.ndarray,
    camera: CameraModel,
    session: ExtrinsicSession,
    prepared: PreparedExtrinsic,
) -> str:
    """Show residuals immediately and return accept, retry, or keep-candidate."""
    solution = prepared.solution
    observed = np.asarray(
        [item.image_uv for item in session.correspondences], dtype=np.float64
    )
    lidar = np.asarray(
        [item.lidar_xyz for item in session.correspondences], dtype=np.float64
    )
    projected = project_camera_points(
        solution.transform.transform_points(lidar), camera
    )
    overlay = image.copy()
    print('ID | observed u,v | lidar x,y,z | residual px', flush=True)
    for item, expected_uv, projected_uv, error in zip(
        session.correspondences, observed, projected, solution.errors_px
    ):
        observed_xy = tuple(np.rint(expected_uv).astype(int))
        projected_xy = tuple(np.rint(projected_uv).astype(int))
        color = _rainbow_bgr(item.id, max(len(session.correspondences), 1))
        cv2.circle(overlay, observed_xy, 5, color, 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(
            overlay, projected_xy, color, cv2.MARKER_CROSS, 12, 2,
            line_type=cv2.LINE_AA,
        )
        cv2.line(overlay, observed_xy, projected_xy, color, 1, cv2.LINE_AA)
        cv2.putText(
            overlay, f'{item.id}:{error:.1f}px',
            (observed_xy[0] + 7, observed_xy[1] - 7),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
        print(
            f'{item.id:2d} | {expected_uv[0]:7.1f},{expected_uv[1]:7.1f} | '
            f'{item.lidar_xyz[0]:7.3f},{item.lidar_xyz[1]:7.3f},'
            f'{item.lidar_xyz[2]:7.3f} | {error:7.2f}',
            flush=True,
        )
    quality = solution.quality
    verdict = 'PASS' if prepared.passes_quality else 'REJECTED'
    lines = [
        f'{verdict}: mean {quality.mean_error_px:.2f}px  '
        f'p95 {quality.p95_error_px:.2f}px  max {quality.max_error_px:.2f}px',
        f'inliers {quality.inlier_count}/{quality.total_count} '
        f'({quality.inlier_ratio:.0%})',
        'a: accept+promote  x: delete worst+resolve  q: keep candidate',
    ]
    if prepared.rejection_reasons:
        lines.append('; '.join(prepared.rejection_reasons))
    for index, line in enumerate(lines):
        cv2.putText(
            overlay, line, (12, 28 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0) if prepared.passes_quality else (0, 0, 255),
            2, cv2.LINE_AA,
        )
    window = 'Extrinsic solve review'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.imshow(window, overlay)
    try:
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('a') and prepared.passes_quality:
                return 'accept'
            if key == ord('x'):
                worst = int(np.argmax(solution.errors_px))
                session.remove_correspondence(session.correspondences[worst].id)
                return 'retry'
            if key in (27, ord('q'), 13):
                return 'candidate'
    finally:
        cv2.destroyWindow(window)


def _solve_review_publish(
    args: argparse.Namespace,
    sensors_config: dict,
    calibration_config: dict,
    session: ExtrinsicSession,
    image: np.ndarray,
) -> Path:
    """Solve in memory, review visually, then publish one immutable outcome."""
    while True:
        prepared, intrinsic, camera = _prepare_solution(
            args, sensors_config, calibration_config, session
        )
        action = _review_solution(image, camera, session, prepared)
        if action == 'retry':
            continue
        return _publish_solution(
            args,
            sensors_config,
            session,
            prepared,
            intrinsic,
            accept=action == 'accept',
        )


def _overlay(image: np.ndarray, camera: str, correspondence_count: int) -> np.ndarray:
    """Draw live extrinsic capture instructions."""
    output = image.copy()
    lines = [
        f'{camera} extrinsic: live preview',
        f'correspondences: {correspondence_count}',
        'space/c: capture+pick  u: undo sample  s: solve/review  q/esc: quit',
    ]
    for idx, line in enumerate(lines):
        cv2.putText(output, line, (12, 28 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
                    lineType=cv2.LINE_AA)
    return output


def _new_session(
    args: argparse.Namespace,
    sensors_config: dict,
) -> ExtrinsicSession:
    """Create canonical session state from configured frame and intrinsic inputs."""
    intrinsic = Path(args.intrinsic) if args.intrinsic else latest_calibration_path(
        sensors_config, args.camera, 'intrinsic'
    )
    camera = _camera_model(intrinsic)
    image_config = sensors_config.get('images', {}).get(args.camera, {})
    lidar_config = sensors_config.get('lidar', {})
    session = ExtrinsicSession(
        camera=args.camera,
        intrinsic_image_size=(camera.width, camera.height),
        source_frame=str(lidar_config.get('expected_cloud_frame', '')).strip(),
        target_frame=str(image_config.get('optical_frame', '')).strip(),
        max_sync_delta_sec=float(
            sensors_config.get('sync', {}).get('slop_sec', 0.05)
        ),
        capture_mode=(
            'v4l2_stationary'
            if args.source == 'v4l2'
            else 'ros_synchronized'
        ),
    )
    if args.resume_correspondences:
        session.correspondences.extend(
            _load_correspondences(Path(args.resume_correspondences))
        )
    return session


class _RosCaptureSource:
    """Live preview and synchronized capture from ROS topics."""

    extra_banner = None

    def __init__(self, args: argparse.Namespace, sensors_config: dict) -> None:
        self._args = args
        self._sensors = sensors_config
        self.node = ExtrinsicCaptureNode(sensors_config, args.camera)
        self._last_stamp = None

    def poll_preview(self):
        """Return (frame, redraw stamp) or None while spinning the node."""
        rclpy.spin_once(self.node, timeout_sec=0.01)
        image_msg = self.node.latest_image
        if image_msg is None:
            return None
        return image_msg.image_bgr, image_msg.stamp_sec

    def capture(self):
        """Return one synchronized (image, frame_id, stamp, cloud) or None."""
        log = self.node.get_logger()
        log.info('Waiting for synchronized selected-camera/cloud sample')
        synced = _wait_for_synced_sample(
            self._sensors, self._args.camera, float(self._args.timeout_sec)
        )
        if synced is None:
            log.error('Timed out waiting for synchronized sample')
            return None
        sync_stamp = _sync_stamp(synced)
        if sync_stamp == self._last_stamp:
            log.warn('Skipping duplicate synchronized sample')
            return None
        self._last_stamp = sync_stamp
        return (
            synced.image.image_bgr,
            synced.image.frame_id,
            synced.image.stamp_sec,
            synced.cloud,
        )

    def close(self) -> None:
        self.node.destroy_node()


class _V4l2CaptureSource:
    """Direct V4L2 preview paired with the latest ROS LiDAR cloud."""

    extra_banner = 'V4L2 + latest cloud: STATIONARY SCENE ONLY'

    def __init__(self, args: argparse.Namespace, sensors_config: dict) -> None:
        settings = settings_from_config(
            sensors_config, args.camera, _v4l2_overrides(args)
        )
        self.camera = OpenCvV4L2Camera(settings)
        negotiated = self.camera.negotiated
        print(
            f'Opened {negotiated.device}: {negotiated.width}x{negotiated.height} '
            f'@ {negotiated.fps:.1f} {negotiated.fourcc}',
            flush=True,
        )
        self.node = LatestCloudNode(sensors_config, args.cloud_accumulation_frames)
        self._last_cloud_stamp = None
        self._frame = None
        self.read_failed = False

    def poll_preview(self):
        """Return (frame, None) or None; a None stamp forces a redraw."""
        rclpy.spin_once(self.node, timeout_sec=0.001)
        frame = self.camera.read()
        if frame is None:
            self.node.get_logger().error('Camera read failed')
            self.read_failed = True
            return None
        self.read_failed = False
        self._frame = frame
        return frame, None

    def capture(self):
        """Pair the displayed frame with the latest cloud; no image header exists."""
        log = self.node.get_logger()
        if self._frame is None:
            log.error('No camera frame available yet')
            return None
        cloud = self.node.decoded_cloud()
        if cloud is None:
            log.error('No LiDAR cloud received yet')
            return None
        if cloud.stamp_sec == self._last_cloud_stamp:
            log.warn('Using a duplicate LiDAR cloud stamp')
        self._last_cloud_stamp = cloud.stamp_sec
        return self._frame.copy(), None, None, cloud

    def close(self) -> None:
        self.camera.release()
        self.node.destroy_node()


def _run_capture_loop(
    args: argparse.Namespace,
    sensors_config: dict,
    calibration_config: dict,
    source,
) -> int:
    """Run capture, correspondence picking, and solving for one frame source."""
    session = _new_session(args, sensors_config)
    log = source.node.get_logger()
    window = f'the_calibrator {args.camera} extrinsic'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cached_display = None
    cached_redraw_key = None
    latest_capture_image = None
    while rclpy.ok():
        preview = source.poll_preview()
        if preview is not None:
            frame, stamp = preview
            redraw_key = (stamp, len(session.correspondences))
            if (
                cached_display is None
                or stamp is None
                or cached_redraw_key != redraw_key
            ):
                cached_display = _overlay(
                    frame, args.camera, len(session.correspondences)
                )
                if source.extra_banner:
                    cv2.putText(
                        cached_display, source.extra_banner, (12, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2,
                        cv2.LINE_AA,
                    )
                cached_redraw_key = redraw_key
            cv2.imshow(window, cached_display)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            return 1 if getattr(source, 'read_failed', False) else 0
        if key == ord('s'):
            try:
                if latest_capture_image is None:
                    raise ValueError(
                        'Capture at least one complete sample before solve'
                    )
                path = _solve_review_publish(
                    args, sensors_config, calibration_config,
                    session, latest_capture_image,
                )
                log.info(f'Extrinsic run saved to {path.parent}')
            except Exception as exc:
                log.error(str(exc))
            continue
        if key == ord('u'):
            removed = session.undo_last_sample()
            log.info(f'Undo removed {removed} correspondences')
            continue
        if key not in (ord(' '), ord('c'), 13):
            continue
        captured = source.capture()
        if captured is None:
            continue
        image, image_frame, image_stamp_sec, cloud = captured
        log.info('Captured sample; pick image points')
        image_points = _pick_image_points_from_image(
            image, f'Pick {args.camera} pixels'
        )
        if not image_points:
            log.warn(
                'No image points selected; skipping LiDAR picking for this sample'
            )
            continue
        log.info(
            'Pick matching LiDAR points in the same order. '
            'Open3D uses shift+left click and shift+right click undo.'
        )
        picker_cloud = _picker_cloud(cloud, args)
        coloring = picker_cloud.fields.get(
            'reflectivity', picker_cloud.fields.get('intensity')
        )
        cloud_points = _pick_cloud_points(picker_cloud.points_xyz, coloring)
        if not cloud_points:
            log.warn('No LiDAR points selected; correspondences were not appended')
            continue
        try:
            new_items = session.append_sample(
                image_points=image_points,
                cloud_points=cloud_points,
                image_size=(image.shape[1], image.shape[0]),
                image_frame=image_frame,
                cloud_frame=cloud.frame_id,
                image_stamp_sec=image_stamp_sec,
                cloud_stamp_sec=cloud.stamp_sec,
            )
        except ValueError as exc:
            log.warn(str(exc))
            continue
        latest_capture_image = image.copy()
        log.info(f'Added {len(new_items)} correspondences')
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run integrated extrinsic capture, pick, and solve workflow."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(
        sensors_path=args.sensors_config,
        calibration_path=args.calibration_config,
        calib_dir=args.calib_dir,
    )
    rclpy.init(args=None)
    source = None
    try:
        source_class = (
            _V4l2CaptureSource if args.source == 'v4l2' else _RosCaptureSource
        )
        source = source_class(args, configs.sensors)
        return _run_capture_loop(
            args, configs.sensors, configs.calibration, source
        )
    except KeyboardInterrupt:
        return 0
    finally:
        cv2.destroyAllWindows()
        if source is not None:
            source.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
