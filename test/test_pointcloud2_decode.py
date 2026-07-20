"""Tests for PointCloud2 decoding."""

import struct

import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField

from the_calibrator.pointcloud.pointcloud2_decode import decode_pointcloud2


def _field(name, offset, datatype):
    """Create a PointField."""
    return PointField(name=name, offset=offset, datatype=datatype, count=1)


def test_decode_pointcloud2_xyz_and_optional_fields():
    """Decoder extracts x/y/z, intensity, ring, and frame metadata."""
    msg = PointCloud2()
    msg.header.frame_id = 'os_lidar'
    msg.header.stamp.sec = 10
    msg.header.stamp.nanosec = 250_000_000
    msg.height = 1
    msg.width = 2
    msg.fields = [
        _field('x', 0, PointField.FLOAT32),
        _field('y', 4, PointField.FLOAT32),
        _field('z', 8, PointField.FLOAT32),
        _field('intensity', 12, PointField.FLOAT32),
        _field('ring', 16, PointField.UINT16),
    ]
    msg.is_bigendian = False
    msg.point_step = 18
    msg.row_step = msg.point_step * msg.width
    msg.data = b''.join([
        struct.pack('<ffffH', 1.0, 2.0, 3.0, 4.0, 7),
        struct.pack('<ffffH', 5.0, 6.0, 7.0, 8.0, 9),
    ])
    cloud = decode_pointcloud2(msg)
    np.testing.assert_allclose(cloud.points_xyz, [[1, 2, 3], [5, 6, 7]])
    np.testing.assert_allclose(cloud.fields['intensity'], [4, 8])
    assert cloud.fields['ring'].tolist() == [7, 9]
    assert cloud.frame_id == 'os_lidar'
    assert cloud.stamp_sec == 10.25


def test_decode_pointcloud2_respects_organized_cloud_row_padding():
    """Decoder skips row padding in an organized PointCloud2 message."""
    msg = PointCloud2()
    msg.height = 2
    msg.width = 2
    msg.fields = [
        _field('x', 0, PointField.FLOAT32),
        _field('y', 4, PointField.FLOAT32),
        _field('z', 8, PointField.FLOAT32),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 32
    first_row = b''.join([
        struct.pack('<fff', 1.0, 2.0, 3.0),
        struct.pack('<fff', 4.0, 5.0, 6.0),
        b'padding!',
    ])
    second_row = b''.join([
        struct.pack('<fff', 7.0, 8.0, 9.0),
        struct.pack('<fff', 10.0, 11.0, 12.0),
        b'padding!',
    ])
    msg.data = first_row + second_row

    cloud = decode_pointcloud2(msg)

    np.testing.assert_allclose(
        cloud.points_xyz,
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
    )


def test_decode_pointcloud2_field_names_do_not_control_points_xyz():
    """Requested metadata fields may exclude x/y/z without breaking points."""
    msg = PointCloud2()
    msg.height = 1
    msg.width = 1
    msg.fields = [
        _field('x', 0, PointField.FLOAT32),
        _field('y', 4, PointField.FLOAT32),
        _field('z', 8, PointField.FLOAT32),
        _field('intensity', 12, PointField.FLOAT32),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16
    msg.data = struct.pack('<ffff', 1.0, 2.0, 3.0, 42.0)

    cloud = decode_pointcloud2(msg, field_names=('intensity',))

    np.testing.assert_allclose(cloud.points_xyz, [[1, 2, 3]])
    assert set(cloud.fields) == {'intensity'}
    np.testing.assert_allclose(cloud.fields['intensity'], [42])


def test_decode_pointcloud2_allows_an_empty_fields_mapping():
    """An explicit empty field selection still returns points_xyz."""
    msg = PointCloud2()
    msg.height = 1
    msg.width = 1
    msg.fields = [
        _field('x', 0, PointField.FLOAT32),
        _field('y', 4, PointField.FLOAT32),
        _field('z', 8, PointField.FLOAT32),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12
    msg.data = struct.pack('<fff', 1.0, 2.0, 3.0)

    cloud = decode_pointcloud2(msg, field_names=())

    np.testing.assert_allclose(cloud.points_xyz, [[1, 2, 3]])
    assert cloud.fields == {}


def test_decode_pointcloud2_rejects_short_organized_rows():
    """A row_step shorter than its point payload is rejected at decode."""
    msg = PointCloud2()
    msg.height = 2
    msg.width = 1
    msg.fields = [
        _field('x', 0, PointField.FLOAT32),
        _field('y', 4, PointField.FLOAT32),
        _field('z', 8, PointField.FLOAT32),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 8
    msg.data = bytes(24)

    with pytest.raises(ValueError, match='row_step'):
        decode_pointcloud2(msg)
