"""ASCII PCD writer for saved calibration snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_pcd_ascii(path: str | Path, points_xyz: np.ndarray,
                    intensity: np.ndarray | None = None) -> Path:
    """Write x/y/z and optional intensity values as an ASCII PCD file."""
    output = Path(path)
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    include_intensity = intensity is not None
    if include_intensity:
        intensity_values = np.asarray(intensity, dtype=np.float64).reshape(-1)
        if len(intensity_values) != len(points):
            raise ValueError('intensity length must match point count')
    fields = 'x y z intensity' if include_intensity else 'x y z'
    size = '4 4 4 4' if include_intensity else '4 4 4'
    point_type = 'F F F F' if include_intensity else 'F F F'
    count = '1 1 1 1' if include_intensity else '1 1 1'
    header = '\n'.join([
        '# .PCD v0.7 - Point Cloud Data file format',
        'VERSION 0.7',
        f'FIELDS {fields}',
        f'SIZE {size}',
        f'TYPE {point_type}',
        f'COUNT {count}',
        f'WIDTH {len(points)}',
        'HEIGHT 1',
        'VIEWPOINT 0 0 0 1 0 0 0',
        f'POINTS {len(points)}',
        'DATA ascii',
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        handle.write(header)
        handle.write('\n')
        for idx, point in enumerate(points):
            if include_intensity:
                handle.write(
                    f'{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} '
                    f'{intensity_values[idx]:.8f}\n'
                )
            else:
                handle.write(f'{point[0]:.8f} {point[1]:.8f} {point[2]:.8f}\n')
    return output


def read_pcd_ascii(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read an ASCII PCD file written by this package."""
    input_path = Path(path)
    lines = input_path.read_text(encoding='utf-8').splitlines()
    fields: list[str] = []
    point_count = 0
    data_start = None
    for idx, line in enumerate(lines):
        if line.startswith('FIELDS '):
            fields = line.split()[1:]
        elif line.startswith('POINTS '):
            point_count = int(line.split()[1])
        elif line.startswith('DATA '):
            if line.strip() != 'DATA ascii':
                raise ValueError('Only ASCII PCD files are supported')
            data_start = idx + 1
            break
    if data_start is None or not fields:
        raise ValueError(f'{input_path} is not a supported PCD file')
    rows = [
        [float(value) for value in line.split()]
        for line in lines[data_start:data_start + point_count]
        if line.strip()
    ]
    data = np.asarray(rows, dtype=np.float64)
    named = {name: data[:, idx] for idx, name in enumerate(fields)}
    points = np.column_stack((named['x'], named['y'], named['z']))
    return points, named
