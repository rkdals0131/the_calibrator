"""Console-script compatibility facade for extrinsic calibration."""

from __future__ import annotations

from the_calibrator.extrinsic import cli as _cli
from the_calibrator.extrinsic.artifact_writer import (
    publish_solution as _publish_solution,
)
from the_calibrator.extrinsic.cli import (
    _load_correspondences,
    _parse_args,
    _prepare_solution,
    _write_correspondences,
    main,
)
from the_calibrator.extrinsic.cloud_picker import (
    nearest_projected_point as _nearest_projected_point,
    selection_marker as _selection_marker,
)
from the_calibrator.extrinsic.image_picker import (
    cv2,
    mouse_wheel_delta as _mouse_wheel_delta,
)

__all__ = [
    '_load_correspondences',
    '_mouse_wheel_delta',
    '_nearest_projected_point',
    '_parse_args',
    '_prepare_solution',
    '_publish_solution',
    '_selection_marker',
    '_write_correspondences',
    'cv2',
    'main',
]


def __getattr__(name: str):
    """Preserve imports of legacy helper names while implementation is modular."""
    return getattr(_cli, name)


if __name__ == '__main__':
    raise SystemExit(main())
