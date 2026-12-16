"""Stage 4 CLI — train a ridge regression model from the offline feature store.

Usage:
    python -m telemetry_lake.cli_train \\
        --offline-db runs/offline.db \\
        --experiment my_exp \\
        --target label_soc \\
        --out runs/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path

from telemetry_lake.features import FeatureRow, temporal_split, detect_leakage
from telemetry_lake.modeling import (
    FEATURE_COLUMNS,
    extract_xy,
    train_with_tuning,
    evaluate,
)
from telemetry_lake.experiments import ExperimentStore
from telemetry_lake.model_card import generate_model_card


def _load_feature_rows(db_path: str) -> list[FeatureRow]:
    """Load all FeatureRows from the offline SQLite store.

    as_of and window_end are stored as ISO strings; we parse them back to datetime.
    label_anomaly and label_quality are plain text or NULL.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.execute("SELECT * FROM feature_rows ORDER BY window_end")
    rows: list[FeatureRow] = []
    for r in cursor:
        as_of_val = r["as_of"]
        window_end_val = r["window_end"]
        # Parse ISO strings to datetime if they are strings
        if isinstance(as_of_val, str):
            as_of_val = datetime.fromisoformat(as_of_val)
        if isinstance(window_end_val, str):
            window_end_val = datetime.fromisoformat(window_end_val)
        rows.append(FeatureRow(
            entity_id=r["entity_id"],
            window_end=window_end_val,
            as_of=as_of_val,
            telemetry_record_count=r["telemetry_record_count"],
            telemetry_voltage_mean=r["telemetry_voltage_mean"],
            telemetry_voltage_std=r["telemetry_voltage_std"],
            telemetry_voltage_min=r["telemetry_voltage_min"],
            telemetry_voltage_max=r["telemetry_voltage_max"],
            telemetry_current_mean=r["telemetry_current_mean"],
            telemetry_temperature_mean=r["telemetry_temperature_mean"],
            telemetry_temperature_max=r["telemetry_temperature_max"],
            telemetry_temperature_slope_c_per_s=r["telemetry_temperature_slope_c_per_s"],
            telemetry_soc_delta=r["telemetry_soc_delta"],
            telemetry_soh_mean=r["telemetry_soh_mean"],
            telemetry_anomaly_count=r["telemetry_anomaly_count"],
            telemetry_quality_bad_count=r["telemetry_quality_bad_count"],
            telemetry_time_span_s=r["telemetry_time_span_s"],
            label_soc=r["label_soc"],
            label_soh=r["label_soh"],
            label_anomaly=r["label_anomaly"],
            label_quality=r["label_quality"],
        ))
    conn.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ridge regression model")
    parser.add_argument("--offline-db", required=True, help="Path to offline SQLite DB")
    parser.add_argument("--experiment", required=True, help="Experiment name")
    parser.add_argument("--target", required=True, choices=["label_soc", "label_soh"],
                        help="Target label column")
    parser.add_argument("--out", default="runs/", help="Output directory")
    args = parser.parse_args()

    # Load data
    rows = _load_feature_rows(args.offline_db)
    if not rows:
        print(json.dumps({"error": "No feature rows found in offline DB"}))
        sys.exit(1)

    # Temporal split
    splits = temporal_split(rows, train_frac=0.6, val_frac=0.2)

    # Leakage detection — fail-fast
    violations = detect_leakage(splits["train"], splits["test"])
    if violations:
        print(json.dumps({"error": "Leakage detected", "violations": violations}))
        sys.exit(1)

    # Grid search
    lambdas = [0.0, 0.1, 1.0, 10.0]
    scaler, model, best_lambda, results_table = train_with_tuning(
        splits["train"], splits["val"], args.target, lambdas
    )

    # Evaluate all splits
    X_train, y_train, _ = extract_xy(splits["train"], args.target)
    X_val, y_val, _ = extract_xy(splits["val"], args.target)
    X_test, y_test, _ = extract_xy(splits["test"], args.target)

    train_metrics = evaluate(model, scaler, X_train, y_train)
    val_metrics = evaluate(model, scaler, X_val, y_val)
    test_metrics = evaluate(model, scaler, X_test, y_test)

    # Setup experiment store
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_db_path = str(out_dir / "experiments.db")
    store = ExperimentStore(exp_db_path)

    # FIX: Capture the run_id returned by start_run() instead of generating our own.
    run_id = store.start_run(args.experiment, {
        "target": args.target,
        "ridge_lambda": best_lambda,
        "lambdas_tried": lambdas,
    })

    metrics_json = {
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }
    store.log_metrics(run_id, metrics_json)
    store.set_status(run_id, "completed")

    # Save model artifact
    run_dir = out_dir / args.experiment / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    model_artifact = {
        "scaler_mean": scaler.mean_,
        "scaler_std": scaler.std_,
        "weights": model.weights_,
        "feature_names": FEATURE_COLUMNS,
        "ridge_lambda": best_lambda,
    }
    model_path = run_dir / "model.json"
    model_path.write_text(json.dumps(model_artifact, indent=2))

    # Generate model card
    run_record = {
        "run_id": run_id,
        "experiment_name": args.experiment,
        "target": args.target,
        "ridge_lambda": best_lambda,
        "metrics_json": json.dumps(metrics_json),
        "params_json": json.dumps({
            "target": args.target,
            "ridge_lambda": best_lambda,
            "feature_names": FEATURE_COLUMNS,
            "leakage_violations": [],
        }),
        "status": "completed",
    }
    card_path = str(run_dir / "model_card.md")
    generate_model_card(run_record, card_path)

    # Print JSON summary
    summary = {
        "run_id": run_id,
        "best_lambda": best_lambda,
        "train_rmse": train_metrics["rmse"],
        "val_rmse": val_metrics["rmse"],
        "test_rmse": test_metrics["rmse"],
        "model_card_path": card_path,
    }
    print(json.dumps(summary))
    sys.exit(0)


if __name__ == "__main__":
    main()
