"""CLI for NASA Li-ion battery .mat file processing.

Usage:
    PYTHONPATH=src python -m telemetry_lake.cli_nasa \\
        --mat data/nasa/B0005.mat \\
        --out data/nasa_B0005.jsonl \\
        [--stride 1] [--max-cycles N] [--base-time 2008-04-02T00:00:00+00:00]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone

from telemetry_lake.nasa import (
    NasaDataError,
    cycle_arrays,
    export_records,
    iter_discharge_cycles,
    load_battery,
    map_cycle_to_records,
)


def main() -> None:
    """Entry point for NASA .mat processing CLI."""
    parser = argparse.ArgumentParser(
        description="Process NASA Li-ion battery .mat files to JSONL."
    )
    parser.add_argument("--mat", required=True, help="Path to NASA .mat file")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument("--stride", type=int, default=1, help="Sample stride (default: 1)")
    parser.add_argument("--max-cycles", type=int, default=None, help="Max discharge cycles to process")
    parser.add_argument(
        "--base-time",
        default="2008-04-02T00:00:00+00:00",
        help="Base time for timestamps (ISO format, default: 2008-04-02T00:00:00+00:00)",
    )

    args = parser.parse_args()

    try:
        base_time = datetime.fromisoformat(args.base_time)
        if base_time.tzinfo is None:
            base_time = base_time.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError) as exc:
        print(f"Error: invalid --base-time: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        battery_name, cycles_struct = load_battery(args.mat)
    except NasaDataError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    all_records = []
    discharge_count = 0
    capacity_first: float | None = None
    capacity_last: float | None = None

    for ordinal, cycle_void in iter_discharge_cycles(cycles_struct):
        if args.max_cycles is not None and discharge_count >= args.max_cycles:
            break

        arrays = cycle_arrays(cycle_void)

        # Extract capacity (scalar)
        cap = float(arrays["Capacity"].flat[0]) if arrays["Capacity"].size > 0 else 0.0
        if capacity_first is None:
            capacity_first = cap
        capacity_last = cap

        # Apply stride if needed
        if args.stride > 1:
            strided = {}
            for key, arr in arrays.items():
                strided[key] = arr[::args.stride]
            arrays = strided

        records = map_cycle_to_records(
            battery=battery_name,
            ordinal=ordinal,
            arrays=arrays,
            capacity_ah=cap,
            base_time=base_time,
        )
        all_records.extend(records)
        discharge_count += 1

    record_count = export_records(all_records, args.out)

    # Compute SOH values
    soh_first = min(max(capacity_first / 2.0, 0.0), 1.0) if capacity_first is not None else 0.0
    soh_last = min(max(capacity_last / 2.0, 0.0), 1.0) if capacity_last is not None else 0.0

    summary = {
        "battery": battery_name,
        "discharge_cycles": discharge_count,
        "records": record_count,
        "capacity_first": capacity_first,
        "capacity_last": capacity_last,
        "soh_first": soh_first,
        "soh_last": soh_last,
    }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
