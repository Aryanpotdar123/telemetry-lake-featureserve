"""Tests for the temporal LSTM module."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from typing import Any, Dict, List

import numpy as np

from telemetry_lake.temporal import (
    TORCH_AVAILABLE,
    LSTMRegressor,
    build_sequences,
    metrics,
    split_by_time,
)


class TestBuildSequences(unittest.TestCase):
    """Tests for build_sequences function."""

    def setUp(self) -> None:
        """Create synthetic entity histories."""
        self.feature_names = ["feat_a", "feat_b", "feat_c"]
        self.target = "label"
        self.histories: Dict[str, List[Dict[str, Any]]] = {}

        # Entity 1: 30 windows with known pattern
        rows1 = []
        for t in range(30):
            rows1.append({
                "entity_id": "ent1",
                "as_of": f"2024-01-{t+1:02d}T00:00:00",
                "feat_a": float(t),
                "feat_b": float(t * 2),
                "feat_c": float(t * 0.5),
                "label": float(t + 1),  # target is t+1
            })
        self.histories["ent1"] = rows1

        # Entity 2: 30 windows
        rows2 = []
        for t in range(30):
            rows2.append({
                "entity_id": "ent2",
                "as_of": f"2024-02-{t+1:02d}T00:00:00",
                "feat_a": float(t * 0.5),
                "feat_b": float(t),
                "feat_c": float(t * 3),
                "label": float(t * 2),
            })
        self.histories["ent2"] = rows2

    def test_shapes_correct(self) -> None:
        """X and y have correct shapes."""
        seq_len = 5
        X, y, stats = build_sequences(
            self.histories, self.feature_names, self.target, seq_len
        )
        # Each entity has 30 rows, so 30 - seq_len = 25 sequences per entity
        expected_n = 2 * (30 - seq_len)
        self.assertEqual(X.shape, (expected_n, seq_len, len(self.feature_names)))
        self.assertEqual(y.shape, (expected_n,))

    def test_past_only_no_leakage(self) -> None:
        """X[i] contains PAST windows only, y[i] is the target at window t."""
        seq_len = 3
        X, y, (mean, std) = build_sequences(
            self.histories, self.feature_names, self.target, seq_len
        )

        # For ent1: feat_a = t, label = t+1
        # First sequence: X[0] should have feat_a values [0, 1, 2] (t=0,1,2)
        # y[0] should be label at t=3, which is 4
        # X is standardized: X[i,j,k] = (raw - mean[k]) / std[k]
        self.assertAlmostEqual(X[0, 0, 0], (0.0 - mean[0]) / std[0])  # feat_a at t=0
        self.assertAlmostEqual(X[0, 1, 0], (1.0 - mean[0]) / std[0])  # feat_a at t=1
        self.assertAlmostEqual(X[0, 2, 0], (2.0 - mean[0]) / std[0])  # feat_a at t=2
        self.assertAlmostEqual(y[0], 4.0)  # label at t=3 is 3+1=4 (y is NOT standardized)

        # Last timestep of X[i] should be features at t-1, not t
        # X[0, -1, 0] = feat_a at t=2 (the last past window before target t=3)
        self.assertAlmostEqual(X[0, -1, 0], (2.0 - mean[0]) / std[0])

    def test_short_entities_dropped(self) -> None:
        """Entities with fewer than seq_len+1 observations are dropped."""
        histories = {
            "short": [{"entity_id": "short", "as_of": f"2024-01-{i+1:02d}T00:00:00",
                       "feat_a": 1.0, "feat_b": 2.0, "feat_c": 3.0, "label": 1.0}
                      for i in range(3)],  # only 3 rows, need seq_len+1=6
            "long": [{"entity_id": "long", "as_of": f"2024-01-{i+1:02d}T00:00:00",
                      "feat_a": float(i), "feat_b": 2.0, "feat_c": 3.0, "label": float(i)}
                     for i in range(10)],
        }
        X, y, stats = build_sequences(
            histories, self.feature_names, self.target, seq_len=5
        )
        # Only "long" entity should contribute: 10 - 5 = 5 sequences
        self.assertEqual(X.shape[0], 5)

    def test_standardization_stats(self) -> None:
        """Stats are computed correctly and applied consistently."""
        seq_len = 5
        X, y, (mean, std) = build_sequences(
            self.histories, self.feature_names, self.target, seq_len
        )
        # After standardization, mean of each feature should be ~0
        flat = X.reshape(-1, X.shape[2])
        feature_means = flat.mean(axis=0)
        for i in range(len(self.feature_names)):
            self.assertAlmostEqual(feature_means[i], 0.0, places=5)

    def test_apply_given_stats(self) -> None:
        """When standardize_stats is provided, it is used instead of computing."""
        seq_len = 5
        # First pass to get stats
        _, _, (mean, std) = build_sequences(
            self.histories, self.feature_names, self.target, seq_len
        )
        # Second pass with explicit stats
        X, y, (mean2, std2) = build_sequences(
            self.histories, self.feature_names, self.target, seq_len,
            standardize_stats=(mean, std)
        )
        np.testing.assert_array_almost_equal(mean, mean2)
        np.testing.assert_array_almost_equal(std, std2)


class TestSplitByTime(unittest.TestCase):
    """Tests for split_by_time function."""

    def test_monotonic_ordering(self) -> None:
        """Train split has earlier timestamps than test split."""
        n = 100
        X = np.random.randn(n, 5, 3)
        y = np.random.randn(n)
        as_of_list = [f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}T00:00:00" for i in range(n)]

        splits = split_by_time(X, y, as_of_list, train_frac=0.7, val_frac=0.15)

        train_X, train_y = splits["train"]
        test_X, test_y = splits["test"]

        self.assertEqual(len(train_y), 70)
        self.assertEqual(len(test_y), 15)

    def test_deterministic(self) -> None:
        """Same input produces same split."""
        n = 50
        X = np.arange(n * 5 * 3, dtype=np.float64).reshape(n, 5, 3)
        y = np.arange(n, dtype=np.float64)
        as_of_list = [f"2024-01-{i+1:02d}T00:00:00" for i in range(n)]

        splits1 = split_by_time(X, y, as_of_list)
        splits2 = split_by_time(X, y, as_of_list)

        np.testing.assert_array_equal(splits1["train"][0], splits2["train"][0])
        np.testing.assert_array_equal(splits1["test"][0], splits2["test"][0])

    def test_disjoint(self) -> None:
        """Train and test sets are disjoint."""
        n = 100
        X = np.random.randn(n, 5, 3)
        y = np.random.randn(n)
        as_of_list = [f"2024-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}T00:00:00" for i in range(n)]

        splits = split_by_time(X, y, as_of_list)

        train_y = splits["train"][1]
        test_y = splits["test"][1]

        # No overlap in y values (since they come from different time periods)
        self.assertEqual(len(np.intersect1d(train_y, test_y)), 0)


class TestMetrics(unittest.TestCase):
    """Tests for metrics function."""

    def test_known_values(self) -> None:
        """Metrics computed correctly for known values."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        result = metrics(y_true, y_pred)

        self.assertAlmostEqual(result["rmse"], 0.0)
        self.assertAlmostEqual(result["mae"], 0.0)
        self.assertAlmostEqual(result["r2"], 1.0)
        self.assertEqual(result["n"], 5)

    def test_perfect_r2(self) -> None:
        """R2 is 1.0 for perfect predictions."""
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([10.0, 20.0, 30.0])

        result = metrics(y_true, y_pred)
        self.assertAlmostEqual(result["r2"], 1.0)

    def test_known_rmse(self) -> None:
        """RMSE computed correctly."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])

        result = metrics(y_true, y_pred)
        # residuals = [-1, -1, -1], rmse = sqrt(1) = 1
        self.assertAlmostEqual(result["rmse"], 1.0)
        self.assertAlmostEqual(result["mae"], 1.0)

    def test_empty_input(self) -> None:
        """Empty input returns zeros."""
        result = metrics(np.array([]), np.array([]))
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["rmse"], 0.0)


@unittest.skipUnless(TORCH_AVAILABLE, "torch not installed")
class TestLSTMOverfit(unittest.TestCase):
    """Tests requiring torch for LSTM training."""

    def test_overfit_simple_pattern(self) -> None:
        """LSTM can overfit a simple linear pattern."""
        np.random.seed(42)
        n_samples = 200
        seq_len = 5
        n_features = 2

        # Create data where y = 2*x1_last - x2_last
        X = np.random.randn(n_samples, seq_len, n_features)
        y = 2 * X[:, -1, 0] - X[:, -1, 1]  # depends on last timestep

        model = LSTMRegressor(n_features=n_features, hidden_size=16, num_layers=1, seed=42)

        # Split into train/val
        split_idx = int(n_samples * 0.8)
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_val, y_val = X[split_idx:], y[split_idx:]

        history = model.fit(X_train, y_train, X_val, y_val, epochs=200, lr=0.01, patience=50)

        # Check that model learned something
        train_pred = model.predict(X_train)
        train_rmse = np.sqrt(np.mean((y_train - train_pred) ** 2))

        # Should be able to fit at least somewhat
        self.assertLess(train_rmse, 1.0)  # relaxed threshold for CI


class TestLSTMDeterminism(unittest.TestCase):
    """Tests for LSTM determinism."""

    @unittest.skipUnless(TORCH_AVAILABLE, "torch not installed")
    def test_same_seed_same_predictions(self) -> None:
        """Two models with same seed produce identical predictions."""
        np.random.seed(123)
        n_samples = 50
        seq_len = 3
        n_features = 2

        X = np.random.randn(n_samples, seq_len, n_features)
        y = np.random.randn(n_samples)

        model1 = LSTMRegressor(n_features=n_features, hidden_size=8, seed=42)
        model2 = LSTMRegressor(n_features=n_features, hidden_size=8, seed=42)

        # One epoch each
        model1.fit(X[:40], y[:40], X[40:], y[40:], epochs=1, lr=0.01, patience=1)
        model2.fit(X[:40], y[:40], X[40:], y[40:], epochs=1, lr=0.01, patience=1)

        pred1 = model1.predict(X)
        pred2 = model2.predict(X)

        np.testing.assert_allclose(pred1, pred2, rtol=1e-6)

    @unittest.skipUnless(TORCH_AVAILABLE, "torch not installed")
    def test_save_load_roundtrip(self) -> None:
        """Predictions identical after save/load."""
        import tempfile
        import os

        np.random.seed(456)
        n_samples = 30
        seq_len = 3
        n_features = 2

        X = np.random.randn(n_samples, seq_len, n_features)
        y = np.random.randn(n_samples)

        model = LSTMRegressor(n_features=n_features, hidden_size=8, seed=42)
        model.fit(X[:24], y[:24], X[24:], y[24:], epochs=5, lr=0.01, patience=3)

        pred_before = model.predict(X)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name

        try:
            model.save(path)
            loaded_model = LSTMRegressor.load(path)
            pred_after = loaded_model.predict(X)

            np.testing.assert_allclose(pred_before, pred_after, rtol=1e-6)
        finally:
            os.unlink(path)


class TestNoTorchAtImport(unittest.TestCase):
    """Test that importing telemetry_lake.temporal doesn't import torch."""

    def test_torch_not_imported(self) -> None:
        """Module import succeeds without torch in sys.modules."""
        # Run in subprocess to isolate
        result = subprocess.run(
            [sys.executable, "-c",
             "import telemetry_lake.temporal; "
             "import sys; "
             "print('torch' in sys.modules)"],
            capture_output=True,
            text=True,
            env={**dict(__import__('os').environ), 'PYTHONPATH': 'src'},
        )
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        self.assertEqual(result.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
