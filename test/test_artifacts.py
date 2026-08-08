"""Tests for immutable calibration artifact publication."""

import shutil

import numpy as np
import pytest

from the_calibrator.storage.artifacts import (
    bound_artifact,
    load_latest_run,
    publish_extrinsic_run,
    publish_intrinsic_run,
)
from the_calibrator.storage.yaml_io import read_yaml


def _intrinsic_data():
    return {
        'image_width': 800,
        'image_height': 600,
        'calibration_rms_px': 0.4,
        'valid_image_count': 20,
        'quality_label': 'GOOD',
        'camera_matrix': {'rows': 3, 'cols': 3, 'data': np.eye(3)},
    }


def _extrinsic_data():
    return {
        'source_frame': 'os_lidar',
        'target_frame': 'left_cam_optical_frame',
        'image_size': [800, 600],
        'correspondence_count': 6,
        'T_camera_optical_from_lidar': np.eye(4),
        'quality': {
            'mean_error_px': 1.0,
            'p95_error_px': 2.0,
        },
    }


def test_only_accepted_run_advances_latest(tmp_path):
    """Rejected and unreviewed candidate runs never become latest."""
    intrinsic = publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=_intrinsic_data(), status='accepted'
    )
    intrinsic_path = bound_artifact(
        intrinsic, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    for status in ('rejected', 'candidate'):
        publish_extrinsic_run(
            tmp_path,
            camera='left',
            intrinsic_path=intrinsic_path,
            correspondences_data={'points': []},
            extrinsic_data=_extrinsic_data(),
            status=status,
        )
        assert not (tmp_path / 'latest' / 'left_extrinsic.yaml').exists()
    accepted = publish_extrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_path=intrinsic_path,
        correspondences_data={'points': []},
        extrinsic_data=_extrinsic_data(),
        status='accepted',
    )
    assert load_latest_run(tmp_path, 'left', 'extrinsic').directory == accepted.directory


def test_run_is_self_contained_and_checksum_bound(tmp_path):
    """A run keeps exact intrinsic/correspondence/extrinsic artifacts together."""
    intrinsic = publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=_intrinsic_data(), status='accepted'
    )
    source = bound_artifact(intrinsic, 'intrinsic_artifact', 'intrinsic_sha256')
    run = publish_extrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_path=source,
        correspondences_data={'points': [[1, 2, 3, 4, 5]]},
        extrinsic_data=_extrinsic_data(),
        status='accepted',
    )
    assert read_yaml(run.directory / 'intrinsic.yaml')['image_width'] == 800
    assert read_yaml(run.directory / 'correspondences.yaml')['points']
    assert read_yaml(run.directory / 'extrinsic.yaml')['source_frame'] == 'os_lidar'
    path = bound_artifact(run, 'extrinsic_artifact', 'extrinsic_sha256')
    path.write_text('tampered', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum mismatch'):
        bound_artifact(run, 'extrinsic_artifact', 'extrinsic_sha256')


def test_intrinsic_capture_frames_publish_inside_atomic_run(tmp_path):
    """Optional source frames are checksum-bound before the run becomes visible."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic_data(),
        status='accepted',
        extra_artifacts={'captures/001.png': b'png bytes'},
    )
    capture_path = run.directory / 'captures' / '001.png'
    assert capture_path.read_bytes() == b'png bytes'
    assert run.manifest['capture_artifacts']['captures/001.png']


def test_latest_run_is_found_by_manifest_id_after_directory_rename(tmp_path):
    """A user-renamed run folder does not invalidate the accepted pointer."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic_data(),
        status='accepted',
        run_id='stable-left-run',
    )
    renamed = tmp_path / 'runs' / '수동정리' / '노란테이프_왼쪽'
    renamed.parent.mkdir()
    run.directory.rename(renamed)

    loaded = load_latest_run(tmp_path, 'left', 'intrinsic')

    assert loaded.directory == renamed
    assert loaded.manifest['run_id'] == 'stable-left-run'
    assert bound_artifact(
        loaded, 'intrinsic_artifact', 'intrinsic_sha256'
    ).parent == renamed


def test_duplicate_manifest_run_id_is_rejected_after_manual_copy(tmp_path):
    """Manifest run_id remains a unique identity after folder changes."""
    run = publish_intrinsic_run(
        tmp_path,
        camera='left',
        intrinsic_data=_intrinsic_data(),
        status='accepted',
        run_id='stable-left-run',
    )
    shutil.copytree(run.directory, tmp_path / 'runs' / 'manual-copy')

    with pytest.raises(ValueError, match='Duplicate calibration run ID'):
        load_latest_run(tmp_path, 'left', 'intrinsic')
    with pytest.raises(FileExistsError, match='run ID already exists'):
        publish_intrinsic_run(
            tmp_path,
            camera='left',
            intrinsic_data=_intrinsic_data(),
            status='rejected',
            run_id='stable-left-run',
        )
