"""Snapshot capture tab."""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from the_calibrator.app.app_state import AppState
from the_calibrator.storage.session import SessionManager
from the_calibrator.storage.snapshot import load_snapshot, save_snapshot, SnapshotInput


class SnapshotTab(QWidget):
    """Save synchronized left/right/cloud data to the current session folder."""

    def __init__(self, state: AppState, session: SessionManager) -> None:
        """Create the tab."""
        super().__init__()
        self.state = state
        self.session = session
        self.status = QLabel('No snapshot saved yet')
        save_button = QPushButton('Save synchronized snapshot')
        save_button.clicked.connect(self.save_current)
        load_button = QPushButton('Reload latest snapshot')
        load_button.clicked.connect(self.reload_latest)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(str(self.session.current_dir)))
        layout.addWidget(save_button)
        layout.addWidget(load_button)
        layout.addWidget(self.status)

    def save_current(self) -> None:
        """Save the latest synchronized sample."""
        if (self.state.last_left is None or self.state.last_right is None
                or self.state.last_cloud is None):
            self.status.setText('Waiting for synchronized left/right/cloud sample')
            return
        stamp = self.state.last_cloud.stamp_sec
        snapshot = SnapshotInput(
            left_image_bgr=self.state.last_left.image_bgr,
            right_image_bgr=self.state.last_right.image_bgr,
            cloud_xyz=self.state.last_cloud.points_xyz,
            sync_stamp_sec=stamp,
            left_meta={
                'topic': self.state.sensors_config['images']['left']['raw_topic'],
                'frame_id': self.state.last_left.frame_id,
                'stamp_sec': self.state.last_left.stamp_sec,
            },
            right_meta={
                'topic': self.state.sensors_config['images']['right']['raw_topic'],
                'frame_id': self.state.last_right.frame_id,
                'stamp_sec': self.state.last_right.stamp_sec,
            },
            cloud_meta={
                'topic': self.state.sensors_config['lidar']['points_topic'],
                'frame_id': self.state.last_cloud.frame_id,
                'stamp_sec': self.state.last_cloud.stamp_sec,
            },
            cloud_intensity=self.state.last_cloud.fields.get('intensity'),
        )
        record = save_snapshot(self.session, snapshot)
        self.status.setText(f"Saved snapshot {record['id']} to {record['meta_path']}")

    def reload_latest(self) -> None:
        """Reload the latest saved snapshot into app state."""
        if not self.session.index:
            self.session.load_existing()
        if not self.session.index:
            self.status.setText('No saved snapshots to reload')
            return
        record = self.session.index[-1]
        left, right, cloud = load_snapshot(record, self.session.current_dir)
        self.state.last_left = SimpleNamespace(
            image_bgr=left,
            encoding='bgr8',
            frame_id=record['left'].get('frame_id', ''),
            stamp_sec=record['left'].get('stamp_sec', 0.0),
        )
        self.state.last_right = SimpleNamespace(
            image_bgr=right,
            encoding='bgr8',
            frame_id=record['right'].get('frame_id', ''),
            stamp_sec=record['right'].get('stamp_sec', 0.0),
        )
        self.state.last_cloud = SimpleNamespace(
            points_xyz=cloud,
            fields={},
            frame_id=record['cloud'].get('frame_id', ''),
            stamp_sec=record['cloud'].get('stamp_sec', 0.0),
        )
        self.status.setText(f"Reloaded snapshot {record['id']}")
