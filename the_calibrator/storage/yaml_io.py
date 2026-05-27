"""YAML IO utilities that keep NumPy values serializable."""

from __future__ import annotations

from pathlib import Path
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
    """Write a YAML mapping to disk."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        yaml.safe_dump(to_builtin(data), handle, sort_keys=False,
                       allow_unicode=True)
    return output


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML mapping from disk."""
    with Path(path).open('r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return data
