"""Tests for Stage 5 model serving."""

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from telemetry_lake.serving import (
    ModelArtifactError,
    ModelService,
    create_app,
)


class TestServing(unittest.TestCase):
    """Test suite for model serving."""

    @classmethod
    def setUpClass(cls):
        """Create a valid fixture artifact."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.artifact_path = os.path.join(cls.tmpdir, "model.json")
        # 3 features, weights = [0, 0, 0, 1.0] (bias=1.0, rest zero)
        # scaler_mean = [0, 0, 0], scaler_std = [1, 1, 1]
        artifact = {
            "scaler_mean": [0.0, 0.0, 0.0],
            "scaler_std": [1.0, 1.0, 1.0],
            "weights": [0.0, 0.0, 0.0, 1.0],
            "feature_names": ["f1", "f2", "f3"],
            "ridge_lambda": 1.0,
        }
        with open(cls.artifact_path, "w") as f:
            json.dump(artifact, f)
        cls.client = TestClient(create_app(cls.artifact_path))

    @classmethod
    def tearDownClass(cls):
        """Clean up temp files."""
        import shutil
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_predict_single(self):
        """Known features -> expected deterministic value."""
        resp = self.client.post("/predict", json={
            "entity_id": "e1",
            "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0},
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # weights=[0,0,0,1.0], bias=1.0 -> prediction = 1.0
        self.assertAlmostEqual(body["prediction"], 1.0, places=9)
        self.assertEqual(body["entity_id"], "e1")

    def test_predict_batch_order_preserved(self):
        """Batch of 3 items -> 3 predictions in order."""
        items = [
            {"f1": 1.0, "f2": 0.0, "f3": 0.0},
            {"f1": 0.0, "f2": 1.0, "f3": 0.0},
            {"f1": 0.0, "f2": 0.0, "f3": 1.0},
        ]
        resp = self.client.post("/predict/batch", json={
            "entity_id": "batch1",
            "items": items,
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["predictions"]), 3)
        # All predictions should be 1.0 (bias only)
        for p in body["predictions"]:
            self.assertAlmostEqual(p, 1.0, places=9)

    def test_batch_atomicity_bad_item(self):
        """Batch with one bad item -> whole request 400."""
        items = [
            {"f1": 1.0, "f2": 2.0, "f3": 3.0},
            {"f1": 1.0},  # missing f2, f3
        ]
        resp = self.client.post("/predict/batch", json={
            "entity_id": "batch2",
            "items": items,
        })
        self.assertEqual(resp.status_code, 400)

    def test_unknown_feature_key_400(self):
        """Unknown feature key -> 400."""
        resp = self.client.post("/predict", json={
            "entity_id": "e2",
            "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0, "unknown": 5.0},
        })
        self.assertEqual(resp.status_code, 400)
        self.assertIn("unknown", resp.json()["detail"])

    def test_missing_feature_key_400(self):
        """Missing feature key -> 400."""
        resp = self.client.post("/predict", json={
            "entity_id": "e3",
            "features": {"f1": 1.0},
        })
        self.assertEqual(resp.status_code, 400)
        self.assertIn("missing", resp.json()["detail"])

    def test_non_numeric_value_422(self):
        """Non-numeric value -> 422 (pydantic validation)."""
        resp = self.client.post("/predict", json={
            "entity_id": "e4",
            "features": {"f1": "abc", "f2": 2.0, "f3": 3.0},
        })
        self.assertEqual(resp.status_code, 422)

    def test_health_with_artifact(self):
        """Health reflects loaded model."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["artifact"], self.artifact_path)

    def test_ready_200_with_artifact(self):
        """Ready returns 200 when model loaded."""
        resp = self.client.get("/ready")
        self.assertEqual(resp.status_code, 200)

    def test_ready_503_missing_artifact(self):
        """Ready returns 503 when artifact missing."""
        client = TestClient(create_app("/nonexistent/path/model.json"))
        resp = client.get("/ready")
        self.assertEqual(resp.status_code, 503)

    def test_health_missing_artifact(self):
        """Health reports model_loaded false with missing artifact."""
        client = TestClient(create_app("/nonexistent/path/model.json"))
        resp = client.get("/health")
        body = resp.json()
        self.assertFalse(body["model_loaded"])
        self.assertEqual(body["status"], "error")

    def test_metrics_endpoint(self):
        """Metrics returns prometheus text with expected lines."""
        # Make a prediction first
        self.client.post("/predict", json={
            "entity_id": "m1",
            "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0},
        })
        resp = self.client.get("/metrics")
        self.assertEqual(resp.status_code, 200)
        text = resp.text
        self.assertIn("predictions_total", text)
        self.assertIn("prediction_latency_ms_count", text)
        self.assertIn("prediction_latency_ms_sum", text)
        self.assertIn("model_info", text)

    def test_metrics_predictions_total_increments(self):
        """After N predictions, predictions_total == N."""
        # Use a fresh app to get clean metrics
        client = TestClient(create_app(self.artifact_path))
        for i in range(5):
            client.post("/predict", json={
                "entity_id": f"e{i}",
                "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0},
            })
        resp = client.get("/metrics")
        text = resp.text
        # Find predictions_total line
        for line in text.splitlines():
            if line.startswith("predictions_total "):
                val = float(line.split()[-1])
                self.assertEqual(val, 5.0)
                break
        else:
            self.fail("predictions_total not found in metrics")

    def test_determinism(self):
        """Same payload twice -> identical prediction."""
        payload = {"entity_id": "det", "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0}}
        r1 = self.client.post("/predict", json=payload)
        r2 = self.client.post("/predict", json=payload)
        self.assertEqual(r1.json()["prediction"], r2.json()["prediction"])

    def test_artifact_validation_truncated_json(self):
        """Truncated JSON -> ModelArtifactError."""
        path = os.path.join(self.tmpdir, "truncated.json")
        with open(path, "w") as f:
            f.write('{"scaler_mean": [0')
        with self.assertRaises(ModelArtifactError):
            ModelService(path)

    def test_artifact_validation_missing_key(self):
        """Missing key -> ModelArtifactError."""
        path = os.path.join(self.tmpdir, "missing_key.json")
        artifact = {
            "scaler_mean": [0.0],
            "scaler_std": [1.0],
            "weights": [0.0, 1.0],
            "feature_names": ["f1"],
            # missing ridge_lambda
        }
        with open(path, "w") as f:
            json.dump(artifact, f)
        with self.assertRaises(ModelArtifactError):
            ModelService(path)

    def test_artifact_validation_length_mismatch(self):
        """Length mismatch -> ModelArtifactError."""
        path = os.path.join(self.tmpdir, "length_mismatch.json")
        artifact = {
            "scaler_mean": [0.0, 0.0],  # len 2
            "scaler_std": [1.0],  # len 1 - mismatch
            "weights": [0.0, 0.0, 1.0],
            "feature_names": ["f1", "f2"],
            "ridge_lambda": 1.0,
        }
        with open(path, "w") as f:
            json.dump(artifact, f)
        with self.assertRaises(ModelArtifactError):
            ModelService(path)

    def test_entity_id_empty_422(self):
        """Empty entity_id -> 422."""
        resp = self.client.post("/predict", json={
            "entity_id": "",
            "features": {"f1": 1.0, "f2": 2.0, "f3": 3.0},
        })
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
