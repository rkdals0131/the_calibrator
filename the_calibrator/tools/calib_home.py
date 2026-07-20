"""Single read-only dashboard and action catalog for calibration work."""

from __future__ import annotations

import argparse
from datetime import datetime
import subprocess
import sys

from the_calibrator.config.loader import load_config_set
from the_calibrator.storage.status import scan_pipeline


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--sensors-config', default=None)
    parser.add_argument('--calibration-config', default=None)
    parser.add_argument('--vehicle-view-config', default=None)
    parser.add_argument('--calib-dir', default=None)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-topics', action='store_true')
    return parser.parse_args(argv)


def _render(report) -> str:
    """Render one compact dashboard using plain terminal text."""
    lines = [
        f'the_calibrator status - {datetime.now():%Y-%m-%d %H:%M:%S}',
        '',
    ]
    for stage in report.stages:
        lines.append(f'{stage.name:<18} {stage.state:<7} {stage.detail}')
    lines.extend([
        '',
        'Next action:',
        f'  {report.next_message}',
        f'  $ {report.next_command}',
    ])
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    """Scan state, display one next action, and optionally launch it explicitly."""
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    while True:
        configs = load_config_set(
            sensors_path=args.sensors_config,
            calibration_path=args.calibration_config,
            vehicle_view_path=args.vehicle_view_config,
            calib_dir=args.calib_dir,
        )
        report = scan_pipeline(
            configs.sensors,
            configs.calibration,
            check_topics=not args.no_topics,
        )
        print(_render(report), flush=True)
        if args.once:
            return 0
        choice = input('\n[enter] run shown command  [r] rescan  [q] quit > ').strip().lower()
        if choice == 'q':
            return 0
        if choice == 'r':
            continue
        if choice == '':
            print(f'Executing: {report.next_command}', flush=True)
            try:
                subprocess.run(report.next_command.split(), check=False)
            except FileNotFoundError as exc:
                print(f'Command unavailable: {exc.filename}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
