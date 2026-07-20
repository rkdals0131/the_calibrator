"""YAML IO utilities that keep NumPy values serializable."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import yaml


def to_builtin(value: Any) -> Any:
    """Convert NumPy scalar/array values to YAML-safe Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def write_yaml(path: str | Path, data: dict[str, Any]) -> Path:
    """Atomically write a YAML mapping without exposing a partial file."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = yaml.safe_dump(
        to_builtin(data), sort_keys=False, allow_unicode=True
    )
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=output.parent,
            prefix=f'.{output.name}.',
            suffix='.tmp',
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output)
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    return output


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping from disk."""
    with Path(path).open('r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return data
