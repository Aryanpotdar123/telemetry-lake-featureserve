"""Acceptance evidence collector for the telemetry-lake pipeline.

Stdlib only.  Gathers run metadata, artifact inventories, and CLI presence
checks, then writes a consolidated acceptance report.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path


def _collect_experiments(project_root: str) -> list[dict]:
    """Return latest completed run per experiment from runs/experiments.db."""
    db_path = Path(project_root) / "runs" / "experiments.db"
    if not db_path.exists():
        return []
    results: list[dict] = []
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cur.fetchall()]
        if "runs" in tables:
            cur.execute(
                "SELECT experiment_name, run_id, ridge_lambda, metrics_json, status "
                "FROM runs WHERE status = 'completed' ORDER BY started_at"
            )
            seen: dict[str, dict] = {}
            for row in cur.fetchall():
                metrics = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
                seen[row["experiment_name"]] = {
                    "experiment": row["experiment_name"],
                    "run_id": row["run_id"],
                    "ridge_lambda": row["ridge_lambda"],
                    "metrics": metrics,
                }
            results = list(seen.values())
        conn.close()
    except Exception:
        pass
    return results


def _collect_artifact_inventory(project_root: str) -> dict:
    """Count model.json and model_card.md files under runs/."""
    runs_dir = Path(project_root) / "runs"
    model_json_count = 0
    model_card_count = 0
    if runs_dir.exists():
        for root, _dirs, files in os.walk(runs_dir):
            for fname in files:
                if fname == "model.json":
                    model_json_count += 1
                elif fname == "model_card.md":
                    model_card_count += 1
    return {"model_json_count": model_json_count, "model_card_count": model_card_count}


def _collect_data_inventory(project_root: str) -> list[dict]:
    """List files and sizes under data/."""
    data_dir = Path(project_root) / "data"
    inventory: list[dict] = []
    if data_dir.exists():
        for root, _dirs, files in os.walk(data_dir):
            for fname in files:
                fpath = Path(root) / fname
                inventory.append({
                    "path": str(fpath.relative_to(project_root)),
                    "size_bytes": fpath.stat().st_size,
                })
    return inventory


def _collect_cli_presence(project_root: str) -> dict:
    """Check that stage CLI modules exist."""
    src_dir = Path(project_root) / "src" / "telemetry_lake"
    expected = [
        "cli.py",
        "cli_ingest.py",
        "cli_features.py",
        "cli_train.py",
        "cli_serve.py",
    ]
    presence: dict[str, bool] = {}
    for name in expected:
        presence[name] = (src_dir / name).exists()
    return presence


def collect(project_root: str) -> dict:
    """Gather all acceptance evidence and return a consolidated dict."""
    report: dict = {
        "experiments": _collect_experiments(project_root),
        "artifact_inventory": _collect_artifact_inventory(project_root),
        "data_inventory": _collect_data_inventory(project_root),
        "cli_presence": _collect_cli_presence(project_root),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect acceptance evidence")
    parser.add_argument("--root", default=".", help="Project root directory")
    parser.add_argument("--out", default=None, help="Output JSON path")
    args = parser.parse_args()

    report = collect(args.root)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
