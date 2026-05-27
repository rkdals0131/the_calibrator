"""Calibration data session folder management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import shutil
from typing import Any

from the_calibrator.storage.yaml_io import read_yaml, write_yaml


@dataclass
class SessionManager:
    """Manage the flat current session folder and index file."""

    root_dir: Path
    current_dir_name: str = 'current'
    archive_existing_current_on_start: bool = True
    index: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_config(cls, sensors_config: dict[str, Any],
                    base_dir: str | Path | None = None) -> 'SessionManager':
        """Create a session manager from sensors config."""
        storage = sensors_config.get('storage', {})
        root = Path(base_dir or storage.get('root_dir', 'calib_data'))
        return cls(
            root_dir=root,
            current_dir_name=str(storage.get('current_dir_name', 'current')),
            archive_existing_current_on_start=bool(
                storage.get('archive_existing_current_on_start', True)
            ),
        )

    @property
    def current_dir(self) -> Path:
        """Return the current session directory."""
        return self.root_dir / self.current_dir_name

    @property
    def index_path(self) -> Path:
        """Return the current index YAML path."""
        return self.current_dir / 'index.yaml'

    def start(self) -> Path:
        """Prepare the current session directory."""
        if self.current_dir.exists() and any(self.current_dir.iterdir()):
            if self.archive_existing_current_on_start:
                archive_dir = self.root_dir / 'archive' / datetime.now().strftime(
                    '%Y%m%d_%H%M%S'
                )
                archive_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(self.current_dir), str(archive_dir))
            else:
                shutil.rmtree(self.current_dir)
        self.current_dir.mkdir(parents=True, exist_ok=True)
        self.index = []
        write_yaml(self.index_path, {'snapshots': self.index})
        return self.current_dir

    def load_existing(self) -> list[dict[str, Any]]:
        """Load an existing current-session index if present."""
        if self.index_path.exists():
            data = read_yaml(self.index_path)
            self.index = list(data.get('snapshots', []))
        return self.index

    def add_record(self, record: dict[str, Any]) -> None:
        """Append a snapshot record and rewrite index.yaml."""
        self.index.append(record)
        write_yaml(self.index_path, {'snapshots': self.index})
