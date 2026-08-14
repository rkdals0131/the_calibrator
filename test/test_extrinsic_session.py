"""Tests for all-or-nothing extrinsic session capture."""

import numpy as np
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


def test_session_requires_synchronized_image_header():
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


def test_session_owns_each_shot_image_until_sample_removal():
    """Shot images stay bound to their sample and leave with undo."""
    session = _session()
    image = np.full((2, 3, 3), 17, dtype=np.uint8)
    session.append_sample(
        image_points=[(1.0, 2.0)],
        cloud_points=[(1.0, 2.0, 3.0)],
        image_size=(1600, 1200),
        image_frame='left_cam_optical_frame',
        cloud_frame='os_lidar',
        image_stamp_sec=10.0,
        cloud_stamp_sec=10.0,
        image=image,
    )
    image[:] = 99
    np.testing.assert_array_equal(
        session.sample_images[1], np.full((2, 3, 3), 17, dtype=np.uint8)
    )
    assert session.undo_last_sample() == 1
    assert session.sample_images == {}


def test_sample_ids_stay_unique_after_a_sample_is_emptied():
    """Removing every point of one sample never recycles its sample_id."""
    session = _session()
    for index in range(3):
        session.append_sample(
            image_points=[(float(index), 2.0)],
            cloud_points=[(float(index), 5.0, 6.0)],
            image_size=(1600, 1200),
            image_frame='left_cam_optical_frame',
            cloud_frame='os_lidar',
            image_stamp_sec=10.0 + index,
            cloud_stamp_sec=10.0 + index,
        )
    assert [sample.sample_id for sample in session.samples] == [1, 2, 3]
    assert session.remove_correspondence(2)
    assert [sample.sample_id for sample in session.samples] == [1, 3]
    session.append_sample(
        image_points=[(9.0, 9.0)],
        cloud_points=[(9.0, 9.0, 9.0)],
        image_size=(1600, 1200),
        image_frame='left_cam_optical_frame',
        cloud_frame='os_lidar',
        image_stamp_sec=20.0,
        cloud_stamp_sec=20.0,
    )
    ids = [sample.sample_id for sample in session.samples]
    assert ids == [1, 3, 4]
    assert len(set(ids)) == len(ids)
