"""Tests for PointCloud2 decoding."""

import struct

import numpy as np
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
