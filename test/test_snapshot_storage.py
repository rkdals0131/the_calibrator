"""Tests for synchronized snapshot storage."""

import cv2
import numpy as np

from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.snapshot import (
    load_snapshot,
    save_snapshot,
    snapshot_paths,
    SnapshotInput,
)
from the_calibrator.storage.yaml_io import read_yaml


def _snapshot() -> SnapshotInput:
    """Create a small deterministic snapshot input."""
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    cloud = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    return SnapshotInput(
        left_image_bgr=image,
        right_image_bgr=image + 10,
        cloud_xyz=cloud,
        sync_stamp_sec=12.25,
        left_meta={'topic': '/left/image_raw', 'frame_id': 'left', 'stamp_sec': 12.2},
        right_meta={'topic': '/right/image_raw', 'frame_id': 'right', 'stamp_sec': 12.21},
        cloud_meta={'topic': '/ouster/points', 'frame_id': 'os_lidar', 'stamp_sec': 12.25},
    )


def test_save_snapshot_writes_images_cloud_meta_and_index(tmp_path):
    """Snapshot storage writes all documented flat-session artifacts."""
    session = SessionManager(root_dir=tmp_path)
    session.start()
    record = save_snapshot(session, _snapshot())
    paths = snapshot_paths(record, session.current_dir)
    assert paths['left'].exists()
    assert paths['right'].exists()
    assert paths['cloud'].exists()
    assert paths['meta'].exists()
    assert cv2.imread(str(paths['left'])).shape == (4, 5, 3)
    assert 'FIELDS x y z' in paths['cloud'].read_text(encoding='utf-8')
    assert read_yaml(paths['meta'])['cloud']['frame_id'] == 'os_lidar'
    assert read_yaml(session.index_path)['snapshots'][0]['id'] == 1
    left, right, cloud = load_snapshot(record, session.current_dir)
    assert left.shape == (4, 5, 3)
    assert right.shape == (4, 5, 3)
    np.testing.assert_allclose(cloud, _snapshot().cloud_xyz)


def test_session_start_archives_existing_current(tmp_path):
    """Existing current sessions are moved under archive on startup."""
    session = SessionManager(root_dir=tmp_path)
    session.start()
    (session.current_dir / 'old.txt').write_text('old', encoding='utf-8')
    session.start()
    archives = list((tmp_path / 'archive').iterdir())
    assert len(archives) == 1
    assert (archives[0] / 'old.txt').read_text(encoding='utf-8') == 'old'
    assert session.index_path.exists()
