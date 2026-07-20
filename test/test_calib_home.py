"""Tests for the ROS-independent calibration home dashboard decisions."""

from the_calibrator.storage.artifacts import (
    bound_artifact,
    publish_extrinsic_run,
    publish_intrinsic_run,
)
from the_calibrator.storage.status import (
    OK,
    required_topics,
    scan_pipeline,
    StageStatus,
)


def _intrinsic(rms=0.4):
    return {
        'image_width': 800,
        'image_height': 600,
        'calibration_rms_px': rms,
        'valid_image_count': 20,
        'quality_label': 'GOOD',
    }


def _extrinsic(camera):
    return {
        'source_frame': 'os_lidar',
        'target_frame': f'{camera}_cam_optical_frame',
        'image_size': [800, 600],
        'correspondence_count': 10,
        'quality': {'mean_error_px': 1.0, 'p95_error_px': 2.0},
    }


def _configs(tmp_path):
    sensors = {'storage': {'root_dir': str(tmp_path)}}
    calibration = {
        'intrinsic': {
            'min_captures': 10,
            'quality_labels': {'usable_rms_px': 1.0},
        },
        'extrinsic': {
            'quality': {'max_mean_error_px': 5.0, 'max_p95_error_px': 8.0},
        },
    }
    return sensors, calibration


def _publish_pair(tmp_path, camera):
    intrinsic = publish_intrinsic_run(
        tmp_path, camera=camera, intrinsic_data=_intrinsic(), status='accepted'
    )
    intrinsic_path = bound_artifact(
        intrinsic, 'intrinsic_artifact', 'intrinsic_sha256'
    )
    publish_extrinsic_run(
        tmp_path,
        camera=camera,
        intrinsic_path=intrinsic_path,
        correspondences_data={'points': [[0, 0, 1, 1, 1]]},
        extrinsic_data=_extrinsic(camera),
        status='accepted',
    )


def test_scan_is_read_only_and_recommends_left_first(tmp_path, monkeypatch):
    """Repeated scans do not write and choose left intrinsic deterministically."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('environment', OK, 'test environment'),
    )
    sensors, calibration = _configs(tmp_path)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    report = scan_pipeline(sensors, calibration, check_topics=False)
    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob('*'))
    assert before == after
    assert report.next_command.endswith('camera:=left')
    assert 'intrinsic left' in report.next_message


def test_new_intrinsic_marks_bound_extrinsic_stale(tmp_path, monkeypatch):
    """Changing accepted intrinsic breaks the old extrinsic freshness chain."""
    import the_calibrator.storage.status as status

    monkeypatch.setattr(
        status, '_environment_status',
        lambda _sensors: StageStatus('environment', OK, 'test environment'),
    )
    _publish_pair(tmp_path, 'left')
    _publish_pair(tmp_path, 'right')
    publish_intrinsic_run(
        tmp_path, camera='left', intrinsic_data=_intrinsic(0.3), status='accepted'
    )
    sensors, calibration = _configs(tmp_path)
    report = scan_pipeline(sensors, calibration, check_topics=False)
    left_extrinsic = next(
        stage for stage in report.stages if stage.name == 'extrinsic left'
    )
    assert left_extrinsic.state == 'STALE'
    assert 'bound intrinsic' in left_extrinsic.detail
    assert report.next_command.endswith('camera:=left')


def test_required_topics_come_from_sensor_config():
    """Verification checks the configured topics, not the graph topic count."""
    sensors = {
        'images': {
            'image_transport': 'raw',
            'left': {'raw_topic': '/perception/camera/left/source/image_raw'},
            'right': {'raw_topic': '/perception/camera/right/source/image_raw'},
        },
        'lidar': {'points_topic': '/ouster/points'},
    }
    assert required_topics(sensors) == [
        '/perception/camera/left/source/image_raw',
        '/perception/camera/right/source/image_raw',
        '/ouster/points',
    ]
    assert required_topics({}) == []
