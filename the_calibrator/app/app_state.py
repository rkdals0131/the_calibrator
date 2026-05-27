"""Shared GUI application state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from the_calibrator.calibration.focal_fov_estimator import FovEstimate
from the_calibrator.focus.scorer import FocusScore


@dataclass
class AppState:
    """Mutable state shared by the GUI tabs."""

    sensors_config: dict[str, Any]
    calibration_config: dict[str, Any]
    vehicle_view_config: dict[str, Any]
    session_dir: Path | None = None
    last_left: Any | None = None
    last_right: Any | None = None
    last_cloud: Any | None = None
    last_synced_sample: Any | None = None
    left_info: Any | None = None
    right_info: Any | None = None
    left_focus: FocusScore | None = None
    right_focus: FocusScore | None = None
    left_fov: FovEstimate | None = None
    right_fov: FovEstimate | None = None
    status: dict[str, str] = field(default_factory=dict)
