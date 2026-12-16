"""Stage 4 — MLflow-style experiment tracker backed by SQLite.

Tracks runs with params, metrics, and status. No external dependencies.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class ExperimentStore:
    """SQLite-backed experiment run tracker.

    Table schema: runs(run_id TEXT PK, experiment_name TEXT, target TEXT,
        ridge_lambda REAL, metrics_json TEXT, params_json TEXT,
        artifact_dir TEXT, started_at TEXT, status TEXT)
    """

    def __init__(self, path: str) -> None:
        self._path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    target TEXT,
                    ridge_lambda REAL,
                    metrics_json TEXT,
                    params_json TEXT,
                    artifact_dir TEXT,
                    started_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running'
                )
            """)
            conn.commit()

    def start_run(self, experiment_name: str, params: dict) -> str:
        """Register a new run and return its run_id."""
        run_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self._path) as conn:
            conn.execute(
                "INSERT INTO runs (run_id, experiment_name, target, ridge_lambda, "
                "metrics_json, params_json, artifact_dir, started_at, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    experiment_name,
                    params.get("target", ""),
                    params.get("ridge_lambda", 0.0),
                    "{}",
                    json.dumps(params),
                    "",
                    now,
                    "running",
                ),
            )
            conn.commit()
        return run_id

    def log_metrics(self, run_id: str, metrics: dict) -> None:
        """Update metrics_json for a run. Metrics shape: {split: {name: value}}."""
        with sqlite3.connect(self._path) as conn:
            conn.execute(
                "UPDATE runs SET metrics_json = ? WHERE run_id = ?",
                (json.dumps(metrics), run_id),
            )
            conn.commit()

    def set_status(self, run_id: str, status: str) -> None:
        """Set run status (e.g. 'completed', 'failed')."""
        with sqlite3.connect(self._path) as conn:
            conn.execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (status, run_id),
            )
            conn.commit()

    def list_runs(self, experiment_name: str) -> list[dict]:
        """List runs for an experiment, ordered by started_at descending."""
        with sqlite3.connect(self._path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT * FROM runs WHERE experiment_name = ? "
                "ORDER BY started_at DESC",
                (experiment_name,),
            )
            return [dict(row) for row in cur.fetchall()]

    def get_best_run(
        self,
        experiment_name: str,
        metric: str = "rmse",
        split: str = "val",
    ) -> Optional[dict]:
        """Return the run with lowest metric value, or None if no runs."""
        runs = self.list_runs(experiment_name)
        best: Optional[dict] = None
        best_val: float = float("inf")
        for run in runs:
            metrics = json.loads(run.get("metrics_json", "{}"))
            split_metrics = metrics.get(split, {})
            val = split_metrics.get(metric)
            if val is not None and val < best_val:
                best_val = val
                best = run
        return best
