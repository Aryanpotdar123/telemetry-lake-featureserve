"""Stage 3 CLI: Feature engineering pipeline.

Usage:
    PYTHONPATH=src python3 -m telemetry_lake.cli_features \\
        --db data/stage2.db --window-size 10 --stride 5 \\
        --train-frac 0.6 --val-frac 0.2 \\
        --offline-out data/offline_features.db \\
        --online-out data/online_features.db
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from telemetry_lake.schemas import TelemetryRecord, AnomalyType, QualityStatus
from telemetry_lake.features import (
    build_feature_rows,
    temporal_split,
    detect_leakage,
)
from telemetry_lake.feature_store import (
    SQLiteOfflineStore,
    SQLiteOnlineStore,
    materialize,
    verify_parity,
)


def read_records_from_db(db_path: str) -> list[TelemetryRecord]:
    """Read telemetry records from Stage 2 SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.execute(
        "SELECT event_id, device_id, timestamp, cycle_index, "
        "voltage_v, current_a, temperature_c, state_of_charge, "
        "state_of_health, anomaly, quality "
        "FROM telemetry "
        "ORDER BY device_id, timestamp, event_id"
    )
    records: list[TelemetryRecord] = []
    for row in cursor.fetchall():
        anomaly = AnomalyType(row[9]) if row[9] else None
        quality = QualityStatus(row[10])
        ts = datetime.fromisoformat(row[2])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        record = TelemetryRecord(
            event_id=row[0],
            device_id=row[1],
            timestamp=ts,
            cycle_index=row[3],
            voltage_v=row[4],
            current_a=row[5],
            temperature_c=row[6],
            state_of_charge=row[7],
            state_of_health=row[8],
            anomaly=anomaly,
            quality=quality,
        )
        records.append(record)
    conn.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 feature pipeline")
    parser.add_argument("--db", required=True, help="Path to Stage 2 SQLite DB")
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--offline-out", required=True)
    parser.add_argument("--online-out", required=True)
    args = parser.parse_args()

    # Read records
    records = read_records_from_db(args.db)

    # Build feature rows
    feature_rows = build_feature_rows(records, args.window_size, args.stride)

    # Temporal split
    splits = temporal_split(feature_rows, args.train_frac, args.val_frac)

    # Save to offline store
    offline_store = SQLiteOfflineStore(args.offline_out)
    for split_name in ("train", "val", "test"):
        offline_store.save(splits[split_name])

    # Materialize to online store
    online_store = SQLiteOnlineStore(args.online_out)
    mat_count = materialize(offline_store, online_store)

    # Verify parity
    entity_ids = sorted(set(r.entity_id for r in feature_rows))
    parity_errors = verify_parity(offline_store, online_store, entity_ids)

    # Detect leakage
    leakage_violations = detect_leakage(splits["train"], splits["test"])

    # Summary
    summary = {
        "rows_total": len(feature_rows),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "entities": len(entity_ids),
        "materialized": mat_count,
        "parity_errors": len(parity_errors),
        "leakage_violations": len(leakage_violations),
    }

    print(json.dumps(summary, indent=2))

    # Cleanup
    offline_store.close()
    online_store.close()

    # Exit 1 on parity failure or leakage
    if parity_errors or leakage_violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
