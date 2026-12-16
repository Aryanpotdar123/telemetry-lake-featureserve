"""Command-line interface for telemetry simulation."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from telemetry_lake.config import SimulationConfig
from telemetry_lake.schemas import QualityStatus, TelemetryRecord
from telemetry_lake.simulator import BatteryTelemetrySimulator, write_jsonl


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="telemetry-sim",
        description="Generate deterministic battery telemetry data.",
    )
    parser.add_argument("--devices", type=int, default=5, help="Number of devices")
    parser.add_argument("--samples", type=int, default=120, help="Samples per device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=Path("data/telemetry.jsonl"), help="Output JSONL path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    config = SimulationConfig(
        num_devices=args.devices,
        samples_per_device=args.samples,
        seed=args.seed,
    )

    simulator = BatteryTelemetrySimulator(config)
    records = simulator.generate()

    output_path: Path = args.output
    write_jsonl(output_path, records)

    # Summary statistics
    quality_counts: Counter[str] = Counter()
    anomaly_counts: Counter[str] = Counter()
    for r in records:
        quality_counts[r.quality.value] += 1
        if r.anomaly:
            anomaly_counts[r.anomaly.value] += 1

    print(f"Generated {len(records)} records across {config.num_devices} devices")
    print(f"Output: {output_path}")
    print(f"\nQuality distribution:")
    for q, count in sorted(quality_counts.items()):
        print(f"  {q}: {count}")
    print(f"\nAnomaly distribution:")
    for a, count in sorted(anomaly_counts.items()):
        print(f"  {a}: {count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
