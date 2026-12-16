"""Tests for failure injection and serving resilience."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from telemetry_lake.modeling import FEATURE_COLUMNS
from telemetry_lake.serving import ModelArtifactError, ModelService, create_app


def _valid_artifact() -> dict:
    """Return a minimal valid model artifact dict."""
    n_features = len(FEATURE_COLUMNS)
    return {
        "scaler_mean": [0.0] * n_features,
        "scaler_std": [1.0] * n_features,
        "weights": [0.1] * (n_features + 1),
        "feature_names": list(FEATURE_COLUMNS),
        "ridge_lambda": 1.0,
    }


class TestCorruptArtifact(unittest.TestCase):
    """ModelService raises ModelArtifactError on bad artifacts."""

    def test_missing_weights_key(self):
        artifact = _valid_artifact()
        del artifact["weights"]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(artifact, f)
            f.flush()
            path = f.name
        try:
            with self.assertRaises(ModelArtifactError):
                ModelService(path)
        finally:
            os.unlink(path)

    def test_truncated_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('{"scaler_mean": [0.0, ')  # truncated
            path = f.name
        try:
            with self.assertRaises(ModelArtifactError):
                ModelService(path)
        finally:
            os.unlink(path)

    def test_weight_length_mismatch(self):
        artifact = _valid_artifact()
        # Make weights wrong length: should be len(feature_names) + 1
        artifact["weights"] = [0.1] * 2  # too short
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(artifact, f)
            f.flush()
            path = f.name
        try:
            with self.assertRaises(ModelArtifactError):
                ModelService(path)
        finally:
            os.unlink(path)


class TestServingResilience(unittest.TestCase):
    """Serving app handles good and bad requests gracefully."""

    def test_predictions_and_errors_tracked(self):
        from fastapi.testclient import TestClient

        artifact = _valid_artifact()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(artifact, f)
            f.flush()
            path = f.name

        try:
            app = create_app(path)
            client = TestClient(app)

            # 10 good predictions
            for i in range(10):
                resp = client.post("/predict", json={
                    "entity_id": f"dev{i}",
                    "features": {col: float(i) for col in FEATURE_COLUMNS},
                })
                self.assertEqual(resp.status_code, 200)

            # At least 1 bad request (unknown key in features)
            resp = client.post("/predict", json={
                "entity_id": "bad",
                "features": {"nonexistent_feature": 1.0},
            })
            self.assertIn(resp.status_code, (400, 422))

            # Check metrics
            resp = client.get("/metrics")
            self.assertEqual(resp.status_code, 200)
            metrics_text = resp.text
            # Parse metrics - could be JSON or prometheus format
            # Try JSON first
            try:
                metrics_data = json.loads(metrics_text)
                self.assertEqual(metrics_data.get("predictions_total"), 10)
                self.assertGreaterEqual(metrics_data.get("prediction_errors_total", 0), 1)
            except (json.JSONDecodeError, TypeError):
                # If prometheus format, check for the counters in text
                self.assertIn("predictions_total", metrics_text)
                self.assertIn("prediction_errors_total", metrics_text)
        finally:
            os.unlink(path)


class TestMissingArtifactFile(unittest.TestCase):
    """create_app with non-existent artifact path -> /ready 503, /health model_loaded false."""

    def test_ready_returns_503(self):
        from fastapi.testclient import TestClient

        app = create_app("/nonexistent/path/model.json")
        client = TestClient(app)

        resp = client.get("/ready")
        self.assertEqual(resp.status_code, 503)

        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data.get("model_loaded", True))


if __name__ == "__main__":
    unittest.main()
