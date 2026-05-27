"""CLI synchronized image/cloud sample capture."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import rclpy

from the_calibrator.config.loader import load_config_set
from the_calibrator.ros.ros_bridge import RosBridge
from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.snapshot import save_snapshot, SnapshotInput
from the_calibrator.storage.yaml_io import write_yaml


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--timeout-sec', type=float, default=30.0)
    parser.add_argument('--new-session', action='store_true')
    args, _unknown = parser.parse_known_args(argv)
    return args


def _session(config: dict, new_session: bool) -> SessionManager:
    """Open or create the calibration data session."""
    session = SessionManager.from_config(config)
    if new_session:
        session.start()
        return session
    session.current_dir.mkdir(parents=True, exist_ok=True)
    if session.index_path.exists():
        session.load_existing()
    else:
        session.index = []
        write_yaml(session.index_path, {'snapshots': session.index})
    return session


def _snapshot_from_sample(sample) -> SnapshotInput:
    """Convert a synchronized ROS sample into persistent snapshot input."""
    if sample.left is None or sample.right is None or sample.cloud is None:
        raise ValueError('Need synchronized left, right, and cloud data')
    intensity = sample.cloud.fields.get('intensity')
    return SnapshotInput(
        left_image_bgr=sample.left.image_bgr,
        right_image_bgr=sample.right.image_bgr,
        cloud_xyz=sample.cloud.points_xyz,
        cloud_intensity=intensity,
        sync_stamp_sec=max(
            sample.left.stamp_sec,
            sample.right.stamp_sec,
            sample.cloud.stamp_sec,
        ),
        left_meta={
            'frame_id': sample.left.frame_id,
            'stamp_sec': sample.left.stamp_sec,
            'encoding': sample.left.encoding,
        },
        right_meta={
            'frame_id': sample.right.frame_id,
            'stamp_sec': sample.right.stamp_sec,
            'encoding': sample.right.encoding,
        },
        cloud_meta={
            'frame_id': sample.cloud.frame_id,
            'stamp_sec': sample.cloud.stamp_sec,
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Capture synchronized samples from configured ROS topics."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    configs = load_config_set(sensors_path=args.sensors_config)
    session = _session(configs.sensors, bool(args.new_session))
    rclpy.init(args=None)
    bridge = RosBridge(configs.sensors)
    saved = 0
    deadline = time.monotonic() + float(args.timeout_sec)
    last_stamp = None
    try:
        while rclpy.ok() and saved < int(args.count):
            if time.monotonic() > deadline:
                bridge.get_logger().error('Timed out waiting for synchronized samples')
                return 1
            rclpy.spin_once(bridge, timeout_sec=0.05)
            sample = bridge.latest_synced_sample()
            if sample is None:
                continue
            snapshot = _snapshot_from_sample(sample)
            if snapshot.sync_stamp_sec == last_stamp:
                continue
            record = save_snapshot(session, snapshot)
            last_stamp = snapshot.sync_stamp_sec
            saved += 1
            bridge.get_logger().info(
                f'Saved sample {record["id"]} to {Path(session.current_dir)}'
            )
        return 0
    finally:
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
