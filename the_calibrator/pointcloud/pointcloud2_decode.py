"""Decode sensor_msgs/PointCloud2 messages into NumPy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


DATATYPE_TO_DTYPE = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


@dataclass(frozen=True)
class DecodedCloud:
    """Decoded point cloud arrays and metadata."""

    points_xyz: np.ndarray
    fields: dict[str, np.ndarray]
    frame_id: str
    stamp_sec: float


def stamp_to_sec(stamp: Any) -> float:
    """Convert a ROS builtin_interfaces Time-like object to seconds."""
    return float(getattr(stamp, 'sec', 0)) + float(getattr(stamp, 'nanosec', 0)) * 1e-9


def _numpy_dtype_from_fields(msg: Any) -> np.dtype:
    """Build a structured NumPy dtype for a PointCloud2 message."""
    names = []
    formats = []
    offsets = []
    for field in msg.fields:
        dtype = DATATYPE_TO_DTYPE.get(int(field.datatype))
        if dtype is None:
            continue
        count = int(getattr(field, 'count', 1))
        names.append(field.name)
        formats.append(dtype if count == 1 else (dtype, (count,)))
        offsets.append(int(field.offset))
    endian = '>' if getattr(msg, 'is_bigendian', False) else '<'
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                      'itemsize': int(msg.point_step)})
    return dtype.newbyteorder(endian)


def decode_pointcloud2(msg: Any,
                       field_names: tuple[str, ...] | None = None,
                       remove_nans: bool = True) -> DecodedCloud:
    """Decode x/y/z and optional scalar fields from PointCloud2."""
    dtype = _numpy_dtype_from_fields(msg)
    array = np.frombuffer(msg.data, dtype=dtype,
                          count=int(msg.width) * int(msg.height))
    desired = field_names or tuple(
        name for name in ('x', 'y', 'z', 'intensity', 'reflectivity', 'ring', 'range')
        if name in array.dtype.names
    )
    if not {'x', 'y', 'z'}.issubset(set(array.dtype.names or ())):
        raise ValueError('PointCloud2 must include x, y, z fields')
    fields: dict[str, np.ndarray] = {}
    for name in desired:
        if name in array.dtype.names:
            fields[name] = np.asarray(array[name])
    points = np.column_stack((fields['x'], fields['y'], fields['z'])).astype(np.float64)
    if remove_nans:
        finite = np.isfinite(points).all(axis=1)
        points = points[finite]
        fields = {name: values[finite] for name, values in fields.items()}
    return DecodedCloud(
        points_xyz=points,
        fields=fields,
        frame_id=str(getattr(msg.header, 'frame_id', '')),
        stamp_sec=stamp_to_sec(getattr(msg.header, 'stamp', None)),
    )
