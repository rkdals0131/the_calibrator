"""Immutable calibration-run publication and provenance helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from the_calibrator.storage.yaml_io import read_yaml, write_yaml
from yaml import YAMLError


@dataclass(frozen=True)
class CalibrationRun:
    """Paths and manifest for one completed immutable calibration run."""

    directory: Path
    manifest_path: Path
    manifest: dict[str, Any]


def discover_calibration_runs(root: str | Path) -> tuple[CalibrationRun, ...]:
    """Read run manifests recursively without deriving identity from folders."""
    runs_root = Path(root) / 'runs'
    if not runs_root.is_dir():
        return ()
    discovered = []
    for manifest_path in runs_root.rglob('manifest.yaml'):
        try:
            manifest = read_yaml(manifest_path)
        except (OSError, ValueError, YAMLError):
            continue
        if not isinstance(manifest, dict) or not manifest.get('run_id'):
            continue
        discovered.append(
            CalibrationRun(manifest_path.parent, manifest_path, manifest)
        )
    return tuple(sorted(
        discovered,
        key=lambda run: (
            str(run.manifest.get('run_id', '')),
            str(run.manifest_path),
        ),
    ))


def _ensure_unique_run_id(root: Path, run_id: str) -> None:
    """Reject publication when the manifest identity already exists."""
    if any(
        str(run.manifest.get('run_id')) == run_id
        for run in discover_calibration_runs(root)
    ):
        raise FileExistsError(f'Calibration run ID already exists: {run_id}')


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one external artifact."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def new_run_id(camera: str, now: datetime | None = None) -> str:
    """Return a sortable, camera-qualified run identifier."""
    stamp = (now or datetime.now()).strftime('%Y%m%d_%H%M%S%f')
    return f'{stamp}_{camera}'


def _fsync_directory(path: Path) -> None:
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _write_extra_artifacts(
    directory: Path,
    extra_artifacts: dict[str, bytes] | None,
) -> dict[str, str]:
    """Durably write run-relative binary artifacts and return checksums."""
    checksums: dict[str, str] = {}
    for relative_name, payload in (extra_artifacts or {}).items():
        artifact_path = directory / relative_name
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        with artifact_path.open('wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(artifact_path.parent)
        checksums[relative_name] = sha256_file(artifact_path)
    return checksums


def publish_extrinsic_run(
    root: str | Path,
    *,
    camera: str,
    intrinsic_path: str | Path,
    correspondences_data: dict[str, Any],
    extrinsic_data: dict[str, Any],
    status: str,
    sample_metadata: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    extra_artifacts: dict[str, bytes] | None = None,
) -> CalibrationRun:
    """Publish a complete immutable run and optionally advance accepted latest."""
    if status not in {'candidate', 'rejected', 'accepted'}:
        raise ValueError(f'Unsupported run status: {status}')
    data_root = Path(root)
    runs_root = data_root / 'runs'
    latest_root = data_root / 'latest'
    runs_root.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id(camera)
    _ensure_unique_run_id(data_root, run_id)
    final_directory = runs_root / run_id
    if final_directory.exists():
        raise FileExistsError(f'Calibration run already exists: {run_id}')
    temp_directory = Path(tempfile.mkdtemp(prefix=f'.{run_id}.', dir=runs_root))
    try:
        intrinsic_source = Path(intrinsic_path)
        intrinsic_copy = temp_directory / 'intrinsic.yaml'
        shutil.copyfile(intrinsic_source, intrinsic_copy)
        with intrinsic_copy.open('rb') as handle:
            os.fsync(handle.fileno())
        correspondences_path = write_yaml(
            temp_directory / 'correspondences.yaml', correspondences_data
        )
        extrinsic_path = write_yaml(
            temp_directory / 'extrinsic.yaml', extrinsic_data
        )
        debug_checksums = _write_extra_artifacts(
            temp_directory, extra_artifacts
        )
        manifest = {
            'run_id': run_id,
            'kind': 'extrinsic',
            'camera': camera,
            'status': status,
            'source_frame': extrinsic_data['source_frame'],
            'target_frame': extrinsic_data['target_frame'],
            'image_size': extrinsic_data['image_size'],
            'correspondence_count': extrinsic_data['correspondence_count'],
            'intrinsic_artifact': intrinsic_copy.name,
            'intrinsic_sha256': sha256_file(intrinsic_copy),
            'correspondence_artifact': correspondences_path.name,
            'correspondence_sha256': sha256_file(correspondences_path),
            'extrinsic_artifact': extrinsic_path.name,
            'extrinsic_sha256': sha256_file(extrinsic_path),
            'quality': extrinsic_data['quality'],
            'samples': sample_metadata or [],
            'debug_artifacts': debug_checksums,
        }
        manifest_path = write_yaml(temp_directory / 'manifest.yaml', manifest)
        _fsync_directory(temp_directory)
        os.replace(temp_directory, final_directory)
        _fsync_directory(runs_root)
    except Exception:
        shutil.rmtree(temp_directory, ignore_errors=True)
        raise

    published_manifest = final_directory / manifest_path.name
    if status == 'accepted':
        latest_root.mkdir(parents=True, exist_ok=True)
        write_yaml(
            latest_root / f'{camera}_extrinsic.yaml',
            {
                'run_id': run_id,
                'manifest': str(Path('..') / 'runs' / run_id / 'manifest.yaml'),
                'manifest_sha256': sha256_file(published_manifest),
            },
        )
    return CalibrationRun(final_directory, published_manifest, manifest)


def publish_intrinsic_run(
    root: str | Path,
    *,
    camera: str,
    intrinsic_data: dict[str, Any],
    status: str,
    run_id: str | None = None,
    extra_artifacts: dict[str, bytes] | None = None,
) -> CalibrationRun:
    """Publish one immutable intrinsic result and advance latest when accepted."""
    if status not in {'rejected', 'accepted'}:
        raise ValueError(f'Unsupported intrinsic status: {status}')
    data_root = Path(root)
    runs_root = data_root / 'runs'
    latest_root = data_root / 'latest'
    runs_root.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id(camera)
    _ensure_unique_run_id(data_root, run_id)
    final_directory = runs_root / run_id
    if final_directory.exists():
        raise FileExistsError(f'Calibration run already exists: {run_id}')
    temp_directory = Path(tempfile.mkdtemp(prefix=f'.{run_id}.', dir=runs_root))
    try:
        intrinsic_path = write_yaml(temp_directory / 'intrinsic.yaml', intrinsic_data)
        extra_checksums = _write_extra_artifacts(
            temp_directory, extra_artifacts
        )
        manifest = {
            'run_id': run_id,
            'kind': 'intrinsic',
            'camera': camera,
            'status': status,
            'image_size': [
                int(intrinsic_data['image_width']),
                int(intrinsic_data['image_height']),
            ],
            'intrinsic_artifact': intrinsic_path.name,
            'intrinsic_sha256': sha256_file(intrinsic_path),
            'quality': {
                'rms_px': float(intrinsic_data['calibration_rms_px']),
                'valid_image_count': int(intrinsic_data['valid_image_count']),
                'quality_label': str(intrinsic_data['quality_label']),
            },
            'capture_artifacts': extra_checksums,
        }
        manifest_path = write_yaml(temp_directory / 'manifest.yaml', manifest)
        _fsync_directory(temp_directory)
        os.replace(temp_directory, final_directory)
        _fsync_directory(runs_root)
    except Exception:
        shutil.rmtree(temp_directory, ignore_errors=True)
        raise
    published_manifest = final_directory / manifest_path.name
    if status == 'accepted':
        latest_root.mkdir(parents=True, exist_ok=True)
        write_yaml(
            latest_root / f'{camera}_intrinsic.yaml',
            {
                'run_id': run_id,
                'manifest': str(Path('..') / 'runs' / run_id / 'manifest.yaml'),
                'manifest_sha256': sha256_file(published_manifest),
            },
        )
    return CalibrationRun(final_directory, published_manifest, manifest)


def load_latest_run(root: str | Path, camera: str, kind: str) -> CalibrationRun:
    """Resolve an accepted pointer by manifest run ID, independent of folder."""
    pointer_path = Path(root) / 'latest' / f'{camera}_{kind}.yaml'
    pointer = read_yaml(pointer_path)
    run_id = str(pointer['run_id'])
    matches = [
        run for run in discover_calibration_runs(root)
        if str(run.manifest.get('run_id')) == run_id
    ]
    if not matches:
        raise ValueError(
            f'Latest {kind} run ID not found under runs/: {run_id}'
        )
    if len(matches) > 1:
        paths = ', '.join(str(run.manifest_path) for run in matches)
        raise ValueError(f'Duplicate calibration run ID {run_id}: {paths}')
    run = matches[0]
    manifest_path = run.manifest_path
    expected = str(pointer.get('manifest_sha256', ''))
    if not expected or sha256_file(manifest_path) != expected:
        raise ValueError(f'Latest {kind} manifest checksum mismatch: {manifest_path}')
    manifest = run.manifest
    if manifest.get('status') != 'accepted':
        raise ValueError(f'Latest {kind} run is not accepted: {manifest_path}')
    if manifest.get('camera') != camera or manifest.get('kind') != kind:
        raise ValueError(f'Latest {kind} pointer targets the wrong run: {manifest_path}')
    return run


def bound_artifact(run: CalibrationRun, key: str, checksum_key: str) -> Path:
    """Resolve one run-local artifact and verify the manifest checksum."""
    path = run.directory / str(run.manifest[key])
    if sha256_file(path) != str(run.manifest[checksum_key]):
        raise ValueError(f'Run artifact checksum mismatch: {path}')
    return path


def intrinsic_is_current(
    root: str | Path,
    camera: str,
    intrinsic_sha256: str,
) -> bool:
    """Return whether a bound intrinsic matches the accepted latest intrinsic."""
    latest = load_latest_run(root, camera, 'intrinsic')
    return str(latest.manifest.get('intrinsic_sha256', '')) == str(intrinsic_sha256)
