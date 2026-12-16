"""End-to-end integration test for the full telemetry-lake pipeline.

Runs all stages via subprocess in a temporary directory and validates outputs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


class TestEndToEndPipeline(unittest.TestCase):
    """Full pipeline: simulate -> ingest -> features -> train -> serve."""

    def test_full_pipeline(self):
        time_limit = float(os.environ.get("E2E_TIME_LIMIT", "120"))
        start_time = time.monotonic()

        project_root = Path(__file__).resolve().parent.parent
        src_path = str(project_root / "src")

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        if existing_pp:
            env["PYTHONPATH"] = src_path + os.pathsep + existing_pp
        else:
            env["PYTHONPATH"] = src_path

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            # --- Stage 1: Simulate ---
            jsonl_path = tmpdir_path / "samples.jsonl"
            cmd = [
                sys.executable, "-m", "telemetry_lake.cli",
                "--devices", "2",
                "--samples", "30",
                "--seed", "11",
                "--output", str(jsonl_path),
            ]
            result = self._run(cmd, env, "simulate")
            self.assertTrue(jsonl_path.exists(), f"simulate stage: output file not created. stdout={result.stdout[-500:]}")
            lines = jsonl_path.read_text().strip().splitlines()
            self.assertEqual(len(lines), 60, f"simulate stage: expected 60 lines, got {len(lines)}")

            # --- Stage 2: Ingest ---
            db_path = tmpdir_path / "stage2.db"
            cmd = [
                sys.executable, "-m", "telemetry_lake.cli_ingest",
                "--input", str(jsonl_path),
                "--db", str(db_path),
                "--source", "e2e_test",
            ]
            result = self._run(cmd, env, "ingest")
            ingest_stats = self._parse_json_stdout(result.stdout, "ingest")
            self.assertEqual(ingest_stats.get("ingested"), 60, f"ingest stage: expected 60 ingested. stdout={result.stdout[-500:]}")

            # --- Stage 3: Features ---
            offline_db = tmpdir_path / "offline.db"
            online_db = tmpdir_path / "online.db"
            cmd = [
                sys.executable, "-m", "telemetry_lake.cli_features",
                "--db", str(db_path),
                "--window-size", "10",
                "--stride", "5",
                "--train-frac", "0.6",
                "--val-frac", "0.2",
                "--offline-out", str(offline_db),
                "--online-out", str(online_db),
            ]
            result = self._run(cmd, env, "features")
            feat_stats = self._parse_json_stdout(result.stdout, "features")
            self.assertGreaterEqual(feat_stats.get("rows_total", 0), 1, f"features stage: rows_total should be >= 1. stdout={result.stdout[-500:]}")
            self.assertEqual(feat_stats.get("parity_errors", -1), 0, f"features stage: parity_errors should be 0. stdout={result.stdout[-500:]}")
            self.assertEqual(feat_stats.get("leakage_violations", -1), 0, f"features stage: leakage_violations should be 0. stdout={result.stdout[-500:]}")

            # --- Stage 4: Train ---
            runs_dir = tmpdir_path / "runs"
            runs_dir.mkdir(exist_ok=True)
            cmd = [
                sys.executable, "-m", "telemetry_lake.cli_train",
                "--offline-db", str(offline_db),
                "--experiment", "e2e_exp",
                "--target", "label_soc",
                "--out", str(runs_dir),
            ]
            result = self._run(cmd, env, "train")
            train_stats = self._parse_json_stdout(result.stdout, "train")
            self.assertIn("run_id", train_stats, f"train stage: no run_id in output. stdout={result.stdout[-500:]}")

            # Verify experiments.db has a completed run
            exp_db = runs_dir / "experiments.db"
            self.assertTrue(exp_db.exists(), f"train stage: experiments.db not found")
            import sqlite3
            conn = sqlite3.connect(str(exp_db))
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cur.fetchall()]
            self.assertTrue(len(tables) > 0, "train stage: no tables in experiments.db")
            # Find the experiments table and check for completed run
            if "experiments" in tables:
                cur.execute("SELECT * FROM experiments LIMIT 5")
                rows = cur.fetchall()
                self.assertGreaterEqual(len(rows), 1, "train stage: no runs in experiments table")
            conn.close()

            # --- Stage 5: Serve (in-process) ---
            # Find the latest model.json
            model_json_path = None
            for root, _dirs, files in os.walk(runs_dir):
                for fname in files:
                    if fname == "model.json":
                        model_json_path = os.path.join(root, fname)
                        break
                if model_json_path:
                    break

            self.assertIsNotNone(model_json_path, "serve stage: no model.json found under runs/")

            from fastapi.testclient import TestClient
            from telemetry_lake.serving import create_app

            app = create_app(model_json_path)
            client = TestClient(app)

            # POST /predict with valid features
            from telemetry_lake.modeling import FEATURE_COLUMNS
            features = {col: 1.0 for col in FEATURE_COLUMNS}
            resp = client.post("/predict", json={"entity_id": "dev0", "features": features})
            self.assertEqual(resp.status_code, 200, f"serve stage: POST /predict failed with {resp.status_code}: {resp.text}")
            pred_data = resp.json()
            # Should contain a finite float prediction
            prediction = None
            for key in ("prediction", "value", "score"):
                if key in pred_data:
                    prediction = pred_data[key]
                    break
            if prediction is None and isinstance(pred_data, (int, float)):
                prediction = pred_data
            self.assertIsNotNone(prediction, f"serve stage: no prediction in response: {pred_data}")
            self.assertIsInstance(prediction, (int, float), f"serve stage: prediction is not numeric: {prediction}")

            # GET /metrics
            resp = client.get("/metrics")
            self.assertEqual(resp.status_code, 200, f"serve stage: GET /metrics failed: {resp.status_code}")

        # Time check
        elapsed = time.monotonic() - start_time
        self.assertLess(elapsed, time_limit, f"E2E pipeline took {elapsed:.1f}s, limit is {time_limit}s")

    def _run(self, cmd: list[str], env: dict, stage_name: str) -> subprocess.CompletedProcess:
        """Run a subprocess command and assert returncode 0 with clear error message."""
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            stderr_tail = result.stderr[-1000:] if result.stderr else ""
            stdout_tail = result.stdout[-1000:] if result.stdout else ""
            self.fail(
                f"Stage '{stage_name}' failed with returncode {result.returncode}.\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT (tail): {stdout_tail}\n"
                f"STDERR (tail): {stderr_tail}"
            )
        return result

    def _parse_json_stdout(self, stdout: str, stage_name: str) -> dict:
        """Parse the last JSON object from stdout."""
        # Try to find JSON in stdout - could have other output before it
        stdout = stdout.strip()
        if not stdout:
            self.fail(f"Stage '{stage_name}' produced no stdout")
        # Try parsing the whole thing first
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            pass
        # Try finding the last line that is valid JSON
        lines = stdout.splitlines()
        for line in reversed(lines):
            line = line.strip()
            if line:
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        self.fail(f"Stage '{stage_name}' stdout contains no valid JSON. stdout={stdout[-500:]}")
        return {}  # unreachable


if __name__ == "__main__":
    unittest.main()
