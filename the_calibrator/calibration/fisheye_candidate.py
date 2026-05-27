"""Fisheye candidate report helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FisheyeCandidateReport:
    """Summary shown next to the primary pinhole calibration."""

    available: bool
    rms_px: float | None
    note: str


def unavailable_report(note: str = 'Not enough observations yet') -> FisheyeCandidateReport:
    """Return a report for cases where fisheye calibration cannot run."""
    return FisheyeCandidateReport(available=False, rms_px=None, note=note)


def report_to_dict(report: FisheyeCandidateReport) -> dict[str, object]:
    """Serialize a fisheye candidate report."""
    return {
        'available': report.available,
        'rms_px': report.rms_px,
        'note': report.note,
    }


def calibrate_charuco_fisheye_candidate(
    all_charuco_corners: list[np.ndarray],
    all_charuco_ids: list[np.ndarray],
    board: object,
    image_size: tuple[int, int],
) -> FisheyeCandidateReport:
    """Run OpenCV fisheye calibration as a secondary candidate report."""
    if not all_charuco_corners:
        return unavailable_report()
    board_corners = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    object_points = []
    image_points = []
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        flat_ids = ids.reshape(-1).astype(int)
        if len(flat_ids) < 4:
            continue
        object_points.append(board_corners[flat_ids].reshape(-1, 1, 3))
        image_points.append(np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2))
    if not object_points:
        return unavailable_report('Not enough ChArUco corners for fisheye candidate')
    k = np.zeros((3, 3), dtype=np.float64)
    d = np.zeros((4, 1), dtype=np.float64)
    try:
        rms, _k, _d, _rvecs, _tvecs = cv2.fisheye.calibrate(
            object_points,
            image_points,
            image_size,
            k,
            d,
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC,
        )
    except cv2.error as exc:
        return unavailable_report(f'Fisheye candidate failed: {exc}')
    return FisheyeCandidateReport(
        available=True,
        rms_px=float(rms),
        note='OpenCV fisheye candidate; primary output remains pinhole/plumb_bob',
    )
