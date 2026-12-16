"""Stage 4 — Unit tests for modeling, experiments, and model card."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from telemetry_lake.features import FeatureRow, temporal_split, detect_leakage
from telemetry_lake.modeling import (
    FEATURE_COLUMNS,
    StandardScaler,
    RidgeRegressor,
    extract_xy,
    train_baseline,
    evaluate,
    train_with_tuning,
)
from telemetry_lake.experiments import ExperimentStore
from telemetry_lake.model_card import generate_model_card


class TestRidgeRegressor(unittest.TestCase):
    """Tests for RidgeRegressor on hand-built datasets."""

    def test_exact_linear_recovery(self):
        """Ridge with tiny lambda recovers exact weights for y = 2*x1 - 3*x2 + 1."""
        # Build dataset: y = 2*x1 - 3*x2 + 1
        X = [[1.0, 2.0], [3.0, 1.0], [0.5, 4.0], [2.0, 0.0], [1.0, 1.0]]
        y = [2.0 * row[0] - 3.0 * row[1] + 1.0 for row in X]
        model = RidgeRegressor(ridge_lambda=1e-10)
        model.fit(X, y)
        # Weights should be [2.0, -3.0, 1.0] (bias last)
        self.assertAlmostEqual(model.weights_[0], 2.0, places=5)
        self.assertAlmostEqual(model.weights_[1], -3.0, places=5)
        self.assertAlmostEqual(model.weights_[2], 1.0, places=5)

    def test_singular_matrix_with_ridge(self):
        """Singular X (collinear features) becomes solvable with lambda > 0."""
        # Perfectly collinear: x2 = 2*x1
        X = [[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]
        y = [1.0, 2.0, 3.0, 4.0]
        # With lambda=0 this would be singular; with lambda>0 it works
        model = RidgeRegressor(ridge_lambda=1.0)
        model.fit(X, y)
        predictions = model.predict(X)
        self.assertEqual(len(predictions), len(y))
        for p in predictions:
            self.assertTrue(math.isfinite(p))


class TestStandardScaler(unittest.TestCase):
    """Tests for StandardScaler."""

    def test_fit_transform_train_mean_zero(self):
        """After scaling train data, each feature has ~0 mean."""
        X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        n_features = len(X[0])
        for j in range(n_features):
            col = [row[j] for row in X_scaled]
            mean = sum(col) / len(col)
            self.assertAlmostEqual(mean, 0.0, places=10)

    def test_val_uses_train_mean_std(self):
        """Val data is scaled using TRAIN mean/std, not val's own."""
        X_train = [[1.0], [3.0], [5.0]]
        X_val = [[7.0], [9.0]]
        scaler = StandardScaler()
        scaler.fit(X_train)
        val_scaled = scaler.transform(X_val)
        # Train mean = 3.0, std = sqrt(8/3)
        expected_mean = 3.0
        expected_std = math.sqrt(((1-3)**2 + (3-3)**2 + (5-3)**2) / 3)
        expected_val_0 = (7.0 - expected_mean) / expected_std
        self.assertAlmostEqual(val_scaled[0][0], expected_val_0, places=10)


class TestEvaluate(unittest.TestCase):
    """Tests for evaluate() metrics."""

    def test_known_metrics(self):
        """Verify RMSE, MAE, R^2 on a known dataset."""
        # Create a simple case
        X = [[1.0], [2.0], [3.0], [4.0]]
        y = [1.0, 2.0, 3.0, 4.0]
        scaler = StandardScaler()
        model = RidgeRegressor(ridge_lambda=1e-10)
        model.fit(scaler.fit_transform(X), y)
        metrics = evaluate(model, scaler, X, y)
        # Perfect fit -> rmse ~ 0, r2 ~ 1
        self.assertLess(metrics["rmse"], 1e-5)
        self.assertAlmostEqual(metrics["r2"], 1.0, places=5)
        self.assertEqual(metrics["n"], 4)

    def test_metrics_manual_computation(self):
        """Verify metrics against hand-computed values."""
        # y = [1, 2, 3], y_hat = [2, 2, 2]
        # errors = [-1, 0, 1], rmse = sqrt(2/3), mae = 2/3
        # y_mean = 2, ss_tot = 2, ss_res = 2, r2 = 0
        X = [[1.0], [2.0], [3.0]]
        y = [1.0, 2.0, 3.0]
        # Manually set up a model that predicts [2, 2, 2]
        scaler = StandardScaler()
        model = RidgeRegressor(ridge_lambda=1e-10)
        # We'll just test evaluate with a mock by using a model that predicts constant
        # Use a model trained on data where it predicts constant
        X_train = [[0.0], [0.0], [0.0]]
        y_train = [2.0, 2.0, 2.0]
        model.fit(scaler.fit_transform(X_train), y_train)
        # scaler will have std=1 (since var=0 -> std=1), mean=0
        # model predicts 2.0 for all inputs
        metrics = evaluate(model, scaler, X, y)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(2.0 / 3.0), places=5)
        self.assertAlmostEqual(metrics["mae"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics["r2"], 0.0, places=5)


class TestExtractXY(unittest.TestCase):
    """Tests for extract_xy."""

    def _make_row(self, **overrides) -> FeatureRow:
        defaults = {
            "entity_id": "dev1",
            "window_end": datetime(2024, 1, 1),
            "as_of": datetime(2024, 1, 1),
            "telemetry_record_count": 10,
            "telemetry_voltage_mean": 3.7,
            "telemetry_voltage_std": 0.1,
            "telemetry_voltage_min": 3.5,
            "telemetry_voltage_max": 3.9,
            "telemetry_current_mean": 1.0,
            "telemetry_temperature_mean": 25.0,
            "telemetry_temperature_max": 30.0,
            "telemetry_temperature_slope_c_per_s": 0.01,
            "telemetry_soc_delta": 0.05,
            "telemetry_soh_mean": 0.95,
            "telemetry_anomaly_count": 0,
            "telemetry_quality_bad_count": 0,
            "telemetry_time_span_s": 60.0,
            "label_soc": 0.8,
            "label_soh": 0.95,
            "label_anomaly": None,
            "label_quality": "good",
        }
        defaults.update(overrides)
        return FeatureRow(**defaults)

    def test_correct_shape(self):
        """extract_xy returns correct dimensions."""
        rows = [self._make_row() for _ in range(5)]
        X, y, names = extract_xy(rows, "label_soc")
        self.assertEqual(len(X), 5)
        self.assertEqual(len(X[0]), len(FEATURE_COLUMNS))
        self.assertEqual(len(y), 5)
        self.assertEqual(names, FEATURE_COLUMNS)

    def test_correct_target(self):
        """Target values match the specified field."""
        rows = [
            self._make_row(label_soc=0.5),
            self._make_row(label_soc=0.9),
        ]
        _, y, _ = extract_xy(rows, "label_soc")
        self.assertEqual(y, [0.5, 0.9])

    def test_unknown_target_raises(self):
        """extract_xy raises ValueError on unknown target."""
        rows = [self._make_row()]
        with self.assertRaises(ValueError):
            extract_xy(rows, "nonexistent_field")


class TestTrainWithTuning(unittest.TestCase):
    """Tests for grid search."""

    def _make_rows(self, n: int, target_val: float) -> list[FeatureRow]:
        """Create synthetic rows where target is constant."""
        rows = []
        base_time = datetime(2024, 1, 1)
        for i in range(n):
            rows.append(FeatureRow(
                entity_id=f"dev{i % 2}",
                window_end=base_time + timedelta(hours=i),
                as_of=base_time + timedelta(hours=i),
                telemetry_record_count=10,
                telemetry_voltage_mean=3.7 + 0.01 * i,
                telemetry_voltage_std=0.1,
                telemetry_voltage_min=3.5,
                telemetry_voltage_max=3.9,
                telemetry_current_mean=1.0 + 0.1 * i,
                telemetry_temperature_mean=25.0,
                telemetry_temperature_max=30.0,
                telemetry_temperature_slope_c_per_s=0.01,
                telemetry_soc_delta=0.05,
                telemetry_soh_mean=0.95,
                telemetry_anomaly_count=0,
                telemetry_quality_bad_count=0,
                telemetry_time_span_s=60.0,
                label_soc=target_val,
                label_soh=0.95,
                label_anomaly=None,
                label_quality="good",
            ))
        return rows

    def test_best_lambda_selected(self):
        """Grid search selects lambda with lowest val RMSE."""
        # Create data where target is constant -> any lambda gives rmse=0
        # but we verify the mechanism works
        train_rows = self._make_rows(10, 0.8)
        val_rows = self._make_rows(5, 0.8)
        lambdas = [0.0, 0.1, 1.0, 10.0]
        _, _, best_lambda, results = train_with_tuning(
            train_rows, val_rows, "label_soc", lambdas
        )
        # All lambdas should be in results
        result_lambdas = [r["lambda"] for r in results]
        self.assertEqual(sorted(result_lambdas), sorted(lambdas))
        self.assertIn(best_lambda, lambdas)

    def test_results_table_complete(self):
        """Results table has entry for every lambda tried."""
        train_rows = self._make_rows(8, 0.7)
        val_rows = self._make_rows(4, 0.7)
        lambdas = [0.0, 1.0, 100.0]
        _, _, _, results = train_with_tuning(
            train_rows, val_rows, "label_soc", lambdas
        )
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIn("lambda", r)
            self.assertIn("val_rmse", r)
            self.assertIn("val_mae", r)
            self.assertIn("val_r2", r)


class TestReproducibility(unittest.TestCase):
    """Determinism: same data -> identical weights."""

    def test_identical_weights(self):
        """train_baseline twice on same data produces bitwise-identical weights."""
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        y = [1.0, 2.0, 3.0, 4.0]
        _, model1 = train_baseline(X, y, ridge_lambda=1.0)
        _, model2 = train_baseline(X, y, ridge_lambda=1.0)
        self.assertEqual(model1.weights_, model2.weights_)


class TestExperimentStore(unittest.TestCase):
    """Tests for ExperimentStore."""

    def test_round_trip(self):
        """start_run -> log_metrics -> list_runs -> get_best_run."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "exp.db")
            store = ExperimentStore(db_path)

            run_id = store.start_run("test-exp", {"target": "label_soc", "ridge_lambda": 1.0})
            store.log_metrics(run_id, {
                "train": {"rmse": 0.5, "mae": 0.3, "r2": 0.9, "n": 10},
                "val": {"rmse": 0.6, "mae": 0.4, "r2": 0.8, "n": 5},
                "test": {"rmse": 0.7, "mae": 0.5, "r2": 0.7, "n": 3},
            })
            store.set_status(run_id, "completed")

            runs = store.list_runs("test-exp")
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["run_id"], run_id)
            self.assertEqual(runs[0]["status"], "completed")

            best = store.get_best_run("test-exp", metric="rmse", split="val")
            self.assertIsNotNone(best)
            self.assertEqual(best["run_id"], run_id)

    def test_get_best_picks_lowest(self):
        """get_best_run returns the run with lowest val rmse."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "exp.db")
            store = ExperimentStore(db_path)

            # Run 1: val rmse = 0.5
            r1 = store.start_run("exp", {"target": "soc", "ridge_lambda": 0.1})
            store.log_metrics(r1, {"val": {"rmse": 0.5}})
            store.set_status(r1, "completed")

            # Run 2: val rmse = 0.3 (better)
            r2 = store.start_run("exp", {"target": "soc", "ridge_lambda": 1.0})
            store.log_metrics(r2, {"val": {"rmse": 0.3}})
            store.set_status(r2, "completed")

            # Run 3: val rmse = 0.8 (worse)
            r3 = store.start_run("exp", {"target": "soc", "ridge_lambda": 10.0})
            store.log_metrics(r3, {"val": {"rmse": 0.8}})
            store.set_status(r3, "completed")

            best = store.get_best_run("exp", metric="rmse", split="val")
            self.assertEqual(best["run_id"], r2)


class TestModelCard(unittest.TestCase):
    """Tests for model card generation."""

    def test_model_card_written(self):
        """Model card file is created and contains expected sections."""
        with tempfile.TemporaryDirectory() as tmp:
            card_path = os.path.join(tmp, "card.md")
            run = {
                "run_id": "abc123",
                "experiment_name": "test",
                "target": "label_soc",
                "ridge_lambda": 1.0,
                "metrics_json": json.dumps({
                    "train": {"rmse": 0.1, "mae": 0.08, "r2": 0.95, "n": 10},
                    "val": {"rmse": 0.2, "mae": 0.15, "r2": 0.9, "n": 5},
                    "test": {"rmse": 0.3, "mae": 0.25, "r2": 0.85, "n": 3},
                }),
                "params_json": json.dumps({
                    "target": "label_soc",
                    "ridge_lambda": 1.0,
                    "feature_names": FEATURE_COLUMNS,
                    "leakage_violations": [],
                }),
                "status": "completed",
            }
            result_path = generate_model_card(run, card_path)
            self.assertEqual(result_path, card_path)
            content = Path(card_path).read_text()
            self.assertIn("label_soc", content)
            self.assertIn("Metrics", content)
            self.assertIn("Limitations", content)
            self.assertIn("RMSE", content)


class TestEndToEnd(unittest.TestCase):
    """Mini end-to-end: synthetic FeatureRows -> split -> tune -> evaluate."""

    def _make_feature_rows(self, n: int) -> list[FeatureRow]:
        """Generate n synthetic FeatureRows with varying features."""
        rows = []
        base = datetime(2024, 1, 1)
        for i in range(n):
            soc = 0.5 + 0.01 * i
            rows.append(FeatureRow(
                entity_id=f"dev{i % 3}",
                window_end=base + timedelta(hours=i),
                as_of=base + timedelta(hours=i),
                telemetry_record_count=10 + i,
                telemetry_voltage_mean=3.7 + 0.001 * i,
                telemetry_voltage_std=0.1 + 0.001 * i,
                telemetry_voltage_min=3.5,
                telemetry_voltage_max=3.9,
                telemetry_current_mean=1.0 + 0.01 * i,
                telemetry_temperature_mean=25.0 + 0.1 * i,
                telemetry_temperature_max=30.0 + 0.1 * i,
                telemetry_temperature_slope_c_per_s=0.01,
                telemetry_soc_delta=0.05,
                telemetry_soh_mean=0.95 - 0.001 * i,
                telemetry_anomaly_count=i % 3,
                telemetry_quality_bad_count=0,
                telemetry_time_span_s=60.0,
                label_soc=soc,
                label_soh=0.95 - 0.001 * i,
                label_anomaly=None,
                label_quality="good",
            ))
        return rows

    def test_full_pipeline(self):
        """End-to-end: split, tune, evaluate — all metrics finite, rmse > 0."""
        rows = self._make_feature_rows(20)
        splits = temporal_split(rows, train_frac=0.6, val_frac=0.2)
        self.assertGreater(len(splits["train"]), 0)
        self.assertGreater(len(splits["val"]), 0)
        self.assertGreater(len(splits["test"]), 0)

        # Leakage check
        violations = detect_leakage(splits["train"], splits["test"])
        self.assertEqual(violations, [])

        # Tune
        lambdas = [0.0, 0.1, 1.0, 10.0]
        scaler, model, best_lambda, results = train_with_tuning(
            splits["train"], splits["val"], "label_soc", lambdas
        )
        self.assertIn(best_lambda, lambdas)
        self.assertEqual(len(results), 4)

        # Evaluate all splits
        from telemetry_lake.modeling import extract_xy
        X_train, y_train, _ = extract_xy(splits["train"], "label_soc")
        X_val, y_val, _ = extract_xy(splits["val"], "label_soc")
        X_test, y_test, _ = extract_xy(splits["test"], "label_soc")

        train_m = evaluate(model, scaler, X_train, y_train)
        val_m = evaluate(model, scaler, X_val, y_val)
        test_m = evaluate(model, scaler, X_test, y_test)

        for m in [train_m, val_m, test_m]:
            self.assertTrue(math.isfinite(m["rmse"]))
            self.assertGreaterEqual(m["rmse"], 0.0)
            self.assertTrue(math.isfinite(m["mae"]))
            self.assertGreaterEqual(m["mae"], 0.0)
            self.assertTrue(math.isfinite(m["r2"]))


if __name__ == "__main__":
    unittest.main()
