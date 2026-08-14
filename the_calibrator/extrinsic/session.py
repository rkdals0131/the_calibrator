"""State and trust-boundary checks for one extrinsic capture session."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from the_calibrator.calibration.extrinsic import Correspondence


@dataclass(frozen=True)
class SampleMetadata:
    """Identity and synchronization metadata for one all-or-nothing sample."""

    sample_id: int
    correspondence_ids: tuple[int, ...]
    image_size: tuple[int, int]
    image_frame: str
    cloud_frame: str
    image_stamp_sec: float
    cloud_stamp_sec: float
    stamp_delta_sec: float

    def as_dict(self) -> dict[str, object]:
        """Return YAML-safe sample metadata."""
        return {
            'sample_id': self.sample_id,
            'correspondence_ids': list(self.correspondence_ids),
            'image_size': list(self.image_size),
            'image_frame': self.image_frame,
            'cloud_frame': self.cloud_frame,
            'image_stamp_sec': self.image_stamp_sec,
            'cloud_stamp_sec': self.cloud_stamp_sec,
            'stamp_delta_sec': self.stamp_delta_sec,
        }


@dataclass
class ExtrinsicSession:
    """Canonical state for synchronized ROS image and LiDAR captures."""

    camera: str
    intrinsic_image_size: tuple[int, int]
    source_frame: str
    target_frame: str
    max_sync_delta_sec: float
    correspondences: list[Correspondence] = field(default_factory=list)
    samples: list[SampleMetadata] = field(default_factory=list)
    sample_images: dict[int, np.ndarray] = field(
        default_factory=dict, repr=False
    )

    def append_sample(
        self,
        *,
        image_points: list[tuple[float, float]],
        cloud_points: list[tuple[float, float, float]],
        image_size: tuple[int, int],
        image_frame: str,
        cloud_frame: str,
        image_stamp_sec: float,
        cloud_stamp_sec: float,
        image: np.ndarray | None = None,
    ) -> list[Correspondence]:
        """Validate one captured pair and append it atomically to the session."""
        if not image_points or not cloud_points:
            raise ValueError('A sample needs both image and LiDAR points')
        if len(image_points) != len(cloud_points):
            raise ValueError(
                f'Image/LiDAR selection count mismatch: '
                f'{len(image_points)} != {len(cloud_points)}; sample discarded'
            )
        if tuple(image_size) != tuple(self.intrinsic_image_size):
            raise ValueError(
                f'Intrinsic {self.intrinsic_image_size[0]}x'
                f'{self.intrinsic_image_size[1]} vs captured '
                f'{image_size[0]}x{image_size[1]}; solve aborted'
            )
        if image_frame is None:
            raise ValueError('Synchronized captures must report an image frame_id')
        image_frame = str(image_frame).strip()
        if not image_frame:
            raise ValueError('Captured image frame_id is empty')
        if image_frame != self.target_frame:
            raise ValueError(
                f'Image frame {image_frame!r} does not match target frame '
                f'{self.target_frame!r}'
            )
        cloud_frame = str(cloud_frame).strip()
        if not cloud_frame:
            raise ValueError('Captured point cloud frame_id is empty')
        if cloud_frame != self.source_frame:
            raise ValueError(
                f'Cloud frame {cloud_frame!r} does not match expected frame '
                f'{self.source_frame!r}'
            )
        if image_stamp_sec is None:
            raise ValueError('Synchronized captures must report an image timestamp')
        delta = abs(float(image_stamp_sec) - float(cloud_stamp_sec))
        if delta > float(self.max_sync_delta_sec):
            raise ValueError(
                f'Image/cloud timestamp delta {delta:.3f}s exceeds '
                f'{self.max_sync_delta_sec:.3f}s; sample discarded'
            )
        start_id = max((item.id for item in self.correspondences), default=0) + 1
        new_items = [
            Correspondence(
                id=start_id + index,
                lidar_xyz=tuple(float(v) for v in cloud_point),
                image_uv=tuple(float(v) for v in image_point),
            )
            for index, (image_point, cloud_point) in enumerate(
                zip(image_points, cloud_points)
            )
        ]
        sample_id = max(
            (sample.sample_id for sample in self.samples), default=0
        ) + 1
        self.correspondences.extend(new_items)
        self.samples.append(
            SampleMetadata(
                sample_id=sample_id,
                correspondence_ids=tuple(item.id for item in new_items),
                image_size=tuple(image_size),
                image_frame=image_frame,
                cloud_frame=cloud_frame,
                image_stamp_sec=float(image_stamp_sec),
                cloud_stamp_sec=float(cloud_stamp_sec),
                stamp_delta_sec=delta,
            )
        )
        if image is not None:
            self.sample_images[sample_id] = image.copy()
        return new_items

    def undo_last_sample(self) -> int:
        """Remove the most recently appended sample as one group."""
        if not self.samples:
            return 0
        removed_sample = self.samples.pop()
        removed_ids = set(removed_sample.correspondence_ids)
        self.sample_images.pop(removed_sample.sample_id, None)
        self.correspondences[:] = [
            item for item in self.correspondences if item.id not in removed_ids
        ]
        return len(removed_ids)

    def remove_correspondence(self, correspondence_id: int) -> bool:
        """Remove one reviewed outlier while preserving all remaining identities."""
        before = len(self.correspondences)
        self.correspondences[:] = [
            item for item in self.correspondences if item.id != correspondence_id
        ]
        if len(self.correspondences) == before:
            return False
        updated = []
        removed_sample_ids = []
        for sample in self.samples:
            remaining = tuple(
                item_id for item_id in sample.correspondence_ids
                if item_id != correspondence_id
            )
            if remaining:
                updated.append(replace(sample, correspondence_ids=remaining))
            else:
                removed_sample_ids.append(sample.sample_id)
        self.samples[:] = updated
        for sample_id in removed_sample_ids:
            self.sample_images.pop(sample_id, None)
        return True

    def sample_dicts(self) -> list[dict[str, object]]:
        """Return all sample metadata as YAML-safe mappings."""
        return [sample.as_dict() for sample in self.samples]
