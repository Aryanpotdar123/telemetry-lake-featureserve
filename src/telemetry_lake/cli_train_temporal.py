"""CLI for training the temporal LSTM model on NASA battery data.

Usage:
    PYTHONPATH=src python -m telemetry_lake.cli_train_temporal \\
        --offline-db data/nasa_offline.db \\
        --experiment nasa-soh-lstm \\
        --target label_soh \\
        --seq-len 12 \\
        --epochs 60 \\
        --seed 42 \\
        --out runs/
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from telemetry_lake.temporal import (
    TORCH_AVAILABLE,
    LSTMRegressor,
    build_sequences,
    load_entity_histories,
    metrics,
    split_by_time,
)
from telemetry_lake.features import detect_leakage
from telemetry_lake.experiments import ExperimentStore
from telemetry_lake.modeling import FEATURE_COLUMNS


def main() -> int:
    """Main entry point for temporal LSTM training."""
    parser = argparse.ArgumentParser(description="Train temporal LSTM for battery degradation")
    parser.add_argument("--offline-db", type=str, required=True, help="Path to offline SQLite DB")
    parser.add_argument("--experiment", type=str, default="nasa-soh-lstm", help="Experiment name")
    parser.add_argument("--target", type=str, default="label_soh", help="Target column name")
    parser.add_argument("--seq-len", type=int, default=12, help="Sequence length for LSTM")
    parser.add_argument("--epochs", type=int, default=60, help="Maximum training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--hidden-size", type=int, default=32, help="LSTM hidden size")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--train-frac", type=float, default=0.7, help="Training fraction")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction")
    parser.add_argument("--out", type=str, default="runs/", help="Output directory")
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        print(json.dumps({"error": "torch is not installed"}), file=sys.stderr)
        return 1

    # Load data
    feature_names = FEATURE_COLUMNS
    target = args.target
    seq_len = args.seq_len

    histories = load_entity_histories(args.offline_db, feature_names, target)
    if not histories:
        print(json.dumps({"error": "no entity histories found"}), file=sys.stderr)
        return 1

    # Build sequences
    X, y, stats = build_sequences(histories, feature_names, target, seq_len)
    if len(X) == 0:
        print(json.dumps({"error": "no sequences built - all entities too short"}), file=sys.stderr)
        return 1

    # Build as_of list for time splitting
    # Each sequence corresponds to the target window's as_of
    as_of_list: List[str] = []
    for eid in sorted(histories.keys()):
        rows = histories[eid]
        if len(rows) < seq_len + 1:
            continue
        for t in range(seq_len, len(rows)):
            as_of_list.append(rows[t]["as_of"])

    # Time-based split
    splits = split_by_time(X, y, as_of_list, args.train_frac, args.val_frac)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    # Leakage detection (fail fast): detect_leakage expects FeatureRow
    # objects; compare the split's as_of bounds directly instead.
    train_idx = splits["train_idx"]
    test_idx = splits["test_idx"]
    train_max = max(as_of_list[i] for i in train_idx)
    test_min = min(as_of_list[i] for i in test_idx)
    if train_max >= test_min:
        print(json.dumps({
            "error": "leakage detected",
            "train_max_as_of": str(train_max),
            "test_min_as_of": str(test_min),
        }), file=sys.stderr)
        return 1

    # Train LSTM
    model = LSTMRegressor(
        n_features=len(feature_names),
        hidden_size=args.hidden_size,
        num_layers=1,
        seed=args.seed,
    )

    train_history = model.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )

    # Evaluate on all splits
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    train_metrics = metrics(y_train, train_pred)
    val_metrics = metrics(y_val, val_pred)
    test_metrics = metrics(y_test, test_pred)

    epochs_ran = len(train_history)
    best_val_rmse = min(h["val_rmse"] for h in train_history) if train_history else 0.0

    # Save artifacts
    out_dir = Path(args.out) / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use ExperimentStore to track the run
    exp_store = ExperimentStore(str(Path(args.out) / "experiments.db"))
    params = {
        "seq_len": seq_len,
        "hidden_size": args.hidden_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "target": target,
        "lr": args.lr,
        "patience": args.patience,
    }
    run_id = exp_store.start_run(args.experiment, params)

    exp_store.log_metrics(run_id, {
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    })
    exp_store.set_status(run_id, "completed")

    # Save model
    run_model_dir = out_dir / run_id
    run_model_dir.mkdir(parents=True, exist_ok=True)

    model.save(str(run_model_dir / "model.pt"))

    # Save model.json metadata
    mean, std = stats
    model_meta = {
        "feature_names": feature_names,
        "seq_len": seq_len,
        "hidden_size": args.hidden_size,
        "target": target,
        "seed": args.seed,
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
    }
    with open(run_model_dir / "model.json", "w") as f:
        json.dump(model_meta, f, indent=2)

    # Generate model card
    try:
        from telemetry_lake.model_card import generate_model_card

        run_record = {
            "run_id": run_id,
            "experiment": args.experiment,
            "params": params,
            "metrics": {"train": train_metrics, "val": val_metrics, "test": test_metrics},
        }
        card_path = str(run_model_dir / "model_card.md")
        generate_model_card(run_record, card_path)
    except Exception:
        card_path = ""

    # Print summary
    summary = {
        "run_id": run_id,
        "best_val_rmse": best_val_rmse,
        "train_rmse": train_metrics["rmse"],
        "val_rmse": val_metrics["rmse"],
        "test_rmse": test_metrics["rmse"],
        "epochs_ran": epochs_ran,
        "model_card_path": card_path,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
