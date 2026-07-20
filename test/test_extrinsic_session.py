"""Tests for all-or-nothing extrinsic session capture."""

import pytest

from the_calibrator.extrinsic.session import ExtrinsicSession


def _session():
    return ExtrinsicSession(
        camera='left',
        intrinsic_image_size=(1600, 1200),
        source_frame='os_lidar',
        target_frame='left_cam_optical_frame',
        max_sync_delta_sec=0.05,
    )


def test_count_mismatch_discards_entire_sample():
    """Click-order pairing never silently truncates a mismatched sample."""
    session = _session()
    with pytest.raises(ValueError, match='count mismatch'):
        session.append_sample(
            image_points=[(1.0, 2.0), (3.0, 4.0)],
            cloud_points=[(1.0, 2.0, 3.0)],
            image_size=(1600, 1200),
            image_frame='left_cam_optical_frame',
            cloud_frame='os_lidar',
            image_stamp_sec=10.0,
            cloud_stamp_sec=10.0,
        )
    assert session.correspondences == []
    assert session.samples == []


@pytest.mark.parametrize(
    ('field', 'value', 'message'),
    [
        ('image_size', (1280, 720), 'solve aborted'),
        ('cloud_frame', 'os_sensor', 'does not match expected'),
        ('image_frame', 'camera_link', 'does not match target'),
        ('cloud_frame', '', 'frame_id is empty'),
    ],
)
def test_capture_boundary_rejects_contract_mismatch(field, value, message):
    """Frame and resolution contracts are checked once before session append."""
    values = {
        'image_points': [(1.0, 2.0)],
        'cloud_points': [(1.0, 2.0, 3.0)],
        'image_size': (1600, 1200),
        'image_frame': 'left_cam_optical_frame',
        'cloud_frame': 'os_lidar',
        'image_stamp_sec': 10.0,
        'cloud_stamp_sec': 10.0,
    }
    values[field] = value
    session = _session()
    with pytest.raises(ValueError, match=message):
        session.append_sample(**values)
    assert session.correspondences == []


def test_v4l2_mode_records_missing_image_header_as_null():
    """V4L2 samples record no fabricated frame_id, stamp, or sync delta."""
    session = ExtrinsicSession(
        camera='left',
        intrinsic_image_size=(1600, 1200),
        source_frame='os_lidar',
        target_frame='left_cam_optical_frame',
        max_sync_delta_sec=0.05,
        capture_mode='v4l2_stationary',
    )
    session.append_sample(
        image_points=[(1.0, 2.0)],
        cloud_points=[(1.0, 2.0, 3.0)],
        image_size=(1600, 1200),
        image_frame=None,
        cloud_frame='os_lidar',
        image_stamp_sec=None,
        cloud_stamp_sec=10.0,
    )
    sample = session.samples[0].as_dict()
    assert sample['image_frame'] is None
    assert sample['image_stamp_sec'] is None
    assert sample['stamp_delta_sec'] is None
    assert sample['cloud_stamp_sec'] == 10.0


def test_ros_mode_still_requires_image_header():
    """Synchronized captures may not omit the image frame_id or stamp."""
    session = _session()
    with pytest.raises(ValueError, match='must report an image frame_id'):
        session.append_sample(
            image_points=[(1.0, 2.0)],
            cloud_points=[(1.0, 2.0, 3.0)],
            image_size=(1600, 1200),
            image_frame=None,
            cloud_frame='os_lidar',
            image_stamp_sec=10.0,
            cloud_stamp_sec=10.0,
        )
    with pytest.raises(ValueError, match='must report an image timestamp'):
        session.append_sample(
            image_points=[(1.0, 2.0)],
            cloud_points=[(1.0, 2.0, 3.0)],
            image_size=(1600, 1200),
            image_frame='left_cam_optical_frame',
            cloud_frame='os_lidar',
            image_stamp_sec=None,
            cloud_stamp_sec=10.0,
        )
    assert session.correspondences == []


def test_session_preserves_sample_identity_and_group_undo():
    """Multi-sample metadata stays aligned and undo removes one whole sample."""
    session = _session()
    session.append_sample(
        image_points=[(1.0, 2.0), (3.0, 4.0)],
        cloud_points=[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
        image_size=(1600, 1200),
        image_frame='left_cam_optical_frame',
        cloud_frame='os_lidar',
        image_stamp_sec=10.01,
        cloud_stamp_sec=10.0,
    )
    session.append_sample(
        image_points=[(5.0, 6.0)],
        cloud_points=[(7.0, 8.0, 9.0)],
        image_size=(1600, 1200),
        image_frame='left_cam_optical_frame',
        cloud_frame='os_lidar',
        image_stamp_sec=11.0,
        cloud_stamp_sec=11.0,
    )
    assert session.samples[0].correspondence_ids == (1, 2)
    assert session.samples[1].correspondence_ids == (3,)
    assert session.undo_last_sample() == 1
    assert [item.id for item in session.correspondences] == [1, 2]
