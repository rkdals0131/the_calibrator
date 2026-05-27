"""Synchronized image and cloud snapshot storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from the_calibrator.pointcloud.pcd_io import read_pcd_ascii, write_pcd_ascii
from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.yaml_io import read_yaml, write_yaml


@dataclass(frozen=True)
class SnapshotInput:
    """Data needed to persist a synchronized snapshot."""

    left_image_bgr: np.ndarray
    right_image_bgr: np.ndarray
    cloud_xyz: np.ndarray
    sync_stamp_sec: float
    left_meta: dict[str, Any]
    right_meta: dict[str, Any]
    cloud_meta: dict[str, Any]
    cloud_intensity: np.ndarray | None = None


def _stamp_token(stamp_sec: float) -> str:
    """Return the timestamp token used in snapshot filenames."""
    return f'{float(stamp_sec):.6f}'


def save_snapshot(session: SessionManager, snapshot: SnapshotInput,
                  image_format: str = 'png') -> dict[str, Any]:
    """Save images, PCD, per-snapshot metadata, and update the index."""
    next_id = len(session.index) + 1
    token = f'{next_id:06d}_{_stamp_token(snapshot.sync_stamp_sec)}'
    left_name = f'{token}_left.{image_format}'
    right_name = f'{token}_right.{image_format}'
    cloud_name = f'{token}_cloud.pcd'
    meta_name = f'{token}_meta.yaml'
    cv2.imwrite(str(session.current_dir / left_name), snapshot.left_image_bgr)
    cv2.imwrite(str(session.current_dir / right_name), snapshot.right_image_bgr)
    write_pcd_ascii(session.current_dir / cloud_name, snapshot.cloud_xyz,
                    snapshot.cloud_intensity)
    record = {
        'id': next_id,
        'sync_stamp_sec': float(snapshot.sync_stamp_sec),
        'left': {'path': left_name, **snapshot.left_meta},
        'right': {'path': right_name, **snapshot.right_meta},
        'cloud': {'path': cloud_name, **snapshot.cloud_meta},
        'meta_path': meta_name,
    }
    write_yaml(session.current_dir / meta_name, record)
    session.add_record(record)
    return record


def snapshot_paths(record: dict[str, Any], current_dir: str | Path) -> dict[str, Path]:
    """Resolve saved snapshot paths from an index record."""
    base = Path(current_dir)
    return {
        'left': base / str(record['left']['path']),
        'right': base / str(record['right']['path']),
        'cloud': base / str(record['cloud']['path']),
        'meta': base / str(record['meta_path']),
    }


def load_snapshot(record: dict[str, Any],
                  current_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reload left image, right image, and cloud points from a saved record."""
    paths = snapshot_paths(record, current_dir)
    left = cv2.imread(str(paths['left']), cv2.IMREAD_COLOR)
    right = cv2.imread(str(paths['right']), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise ValueError('Failed to reload snapshot images')
    cloud, _fields = read_pcd_ascii(paths['cloud'])
    return left, right, cloud


def load_snapshot_meta(path: str | Path) -> dict[str, Any]:
    """Load a per-snapshot metadata YAML file."""
    return read_yaml(path)
