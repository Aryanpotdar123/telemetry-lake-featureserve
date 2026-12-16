"""Stage 4 — Baseline model training, evaluation, and experiment tracking.

All operations are closed-form (no randomness, no iterative optimisation).
Pure-Python linear algebra: Gaussian elimination with partial pivoting.
"""

from __future__ import annotations

import math
from typing import Optional

from telemetry_lake.features import FeatureRow

# ---------------------------------------------------------------------------
# Feature column constants
# ---------------------------------------------------------------------------
# 13 numeric telemetry_* fields used as model inputs.
# Excluded: telemetry_record_count (metadata, not a physical measurement),
#           all label_* fields (targets), entity_id / window_end / as_of.
FEATURE_COLUMNS: list[str] = [
    "telemetry_voltage_mean",
    "telemetry_voltage_std",
    "telemetry_voltage_min",
    "telemetry_voltage_max",
    "telemetry_current_mean",
    "telemetry_temperature_mean",
    "telemetry_temperature_max",
    "telemetry_temperature_slope_c_per_s",
    "telemetry_soc_delta",
    "telemetry_soh_mean",
    "telemetry_anomaly_count",
    "telemetry_quality_bad_count",
    "telemetry_time_span_s",
]


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------
def extract_xy(
    rows: list[FeatureRow], target: str
) -> tuple[list[list[float]], list[float], list[str]]:
    """Build design matrix X and target vector y from FeatureRow list.

    Args:
        rows: FeatureRow instances.
        target: Target field name, e.g. 'label_soc' or 'label_soh'.

    Returns:
        (X, y, feature_names) where feature_names == FEATURE_COLUMNS.

    Raises:
        ValueError: If target is not a valid label field on FeatureRow.
    """
    if not hasattr(rows[0] if rows else object(), target):
        raise ValueError(f"Unknown target field: {target!r}")
    X: list[list[float]] = []
    y: list[float] = []
    for row in rows:
        X.append([float(getattr(row, col)) for col in FEATURE_COLUMNS])
        y.append(float(getattr(row, target)))
    return X, y, list(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# StandardScaler — fit on TRAIN only to prevent leakage
# ---------------------------------------------------------------------------
class StandardScaler:
    """Z-score standardisation fitted on training data only.

    Leakage prevention: fit() is called exclusively on the training split;
    transform() is then applied to val/test using the same mean/std.
    """

    def __init__(self) -> None:
        self.mean_: list[float] = []
        self.std_: list[float] = []

    def fit(self, X: list[list[float]]) -> "StandardScaler":
        """Compute per-feature mean and std from training matrix."""
        n_features = len(X[0])
        n = len(X)
        self.mean_ = [sum(row[j] for row in X) / n for j in range(n_features)]
        self.std_ = []
        for j in range(n_features):
            var = sum((row[j] - self.mean_[j]) ** 2 for row in X) / n
            self.std_.append(math.sqrt(var) if var > 0 else 1.0)
        return self

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        """Apply stored mean/std to X (val/test)."""
        return [
            [(row[j] - self.mean_[j]) / self.std_[j] for j in range(len(row))]
            for row in X
        ]

    def fit_transform(self, X: list[list[float]]) -> list[list[float]]:
        """Fit then transform (convenience for training data)."""
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# RidgeRegressor — closed-form via Gaussian elimination
# ---------------------------------------------------------------------------
def _gauss_solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve A w = b via Gaussian elimination with partial pivoting.

    Pure-Python implementation; no external linear algebra library.
    """
    n = len(A)
    # Augmented matrix
    aug = [A[i][:] + [b[i]] for i in range(n)]

    for col in range(n):
        # Partial pivoting: find row with largest absolute value in column
        max_row = col
        for row in range(col + 1, n):
            if abs(aug[row][col]) > abs(aug[max_row][col]):
                max_row = row
        aug[col], aug[max_row] = aug[max_row], aug[col]

        pivot = aug[col][col]
        if abs(pivot) < 1e-15:
            raise ValueError("Singular matrix — increase ridge lambda")

        # Eliminate below pivot
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]

    # Back substitution
    w = [0.0] * n
    for i in range(n - 1, -1, -1):
        w[i] = aug[i][n]
        for j in range(i + 1, n):
            w[i] -= aug[i][j] * w[j]
        w[i] /= aug[i][i]
    return w


class RidgeRegressor:
    """Closed-form ridge regression (L2 penalty on weights, not bias).

    Deterministic: solution is unique given lambda > 0 (or full-rank X for lambda=0).
    """

    def __init__(self, ridge_lambda: float = 0.0) -> None:
        self.ridge_lambda = ridge_lambda
        self.weights_: list[float] = []  # includes bias as last element

    def fit(self, X: list[list[float]], y: list[float]) -> "RidgeRegressor":
        """Solve (X^T X + lambda*I) w = X^T y. Bias column NOT regularised."""
        n = len(X)
        p = len(X[0])
        # Add bias column (column of ones at end)
        Xb = [row + [1.0] for row in X]
        d = p + 1  # dimension including bias

        # Compute A = X^T X (d x d)
        A = [[0.0] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                s = 0.0
                for k in range(n):
                    s += Xb[k][i] * Xb[k][j]
                A[i][j] = s

        # Add lambda * I to diagonal EXCEPT bias term (last index)
        for i in range(p):
            A[i][i] += self.ridge_lambda

        # Compute b = X^T y
        b = [0.0] * d
        for i in range(d):
            s = 0.0
            for k in range(n):
                s += Xb[k][i] * y[k]
            b[i] = s

        self.weights_ = _gauss_solve(A, b)
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        """Predict y_hat = X @ weights[:-1] + weights[-1] (bias)."""
        p = len(self.weights_) - 1
        bias = self.weights_[p]
        return [
            sum(row[j] * self.weights_[j] for j in range(p)) + bias for row in X
        ]


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------
def train_baseline(
    X_train: list[list[float]], y_train: list[float], ridge_lambda: float
) -> tuple[StandardScaler, RidgeRegressor]:
    """Fit StandardScaler on X_train, then RidgeRegressor on scaled X_train.

    Deterministic: closed-form solution, no randomness.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = RidgeRegressor(ridge_lambda=ridge_lambda)
    model.fit(X_scaled, y_train)
    return scaler, model


# ---------------------------------------------------------------------------
# Evaluation metrics (all computed by hand)
# ---------------------------------------------------------------------------
def evaluate(
    model: RidgeRegressor, scaler: StandardScaler, X: list[list[float]], y: list[float]
) -> dict:
    """Compute RMSE, MAE, R^2 on given data.

    Returns:
        dict with keys: rmse, mae, r2, n
    """
    X_scaled = scaler.transform(X)
    y_hat = model.predict(X_scaled)
    n = len(y)
    if n == 0:
        return {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "n": 0}

    # RMSE
    ss_res = sum((y[i] - y_hat[i]) ** 2 for i in range(n))
    rmse = math.sqrt(ss_res / n)

    # MAE
    mae = sum(abs(y[i] - y_hat[i]) for i in range(n)) / n

    # R^2 = 1 - SS_res / SS_tot
    y_mean = sum(y) / n
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"rmse": rmse, "mae": mae, "r2": r2, "n": n}


# ---------------------------------------------------------------------------
# Grid search over ridge lambda
# ---------------------------------------------------------------------------
def train_with_tuning(
    train_rows: list[FeatureRow],
    val_rows: list[FeatureRow],
    target: str,
    lambdas: list[float],
) -> tuple[StandardScaler, RidgeRegressor, float, list[dict]]:
    """Grid search ridge lambda by validation RMSE.

    Selection rule: pick lambda with lowest val RMSE.
    Deterministic: no randomness in data or algorithm.

    Returns:
        (best_scaler, best_model, best_lambda, results_table)
        results_table: list of dicts with keys lambda, val_rmse, val_mae, val_r2.
    """
    X_train, y_train, _ = extract_xy(train_rows, target)
    X_val, y_val, _ = extract_xy(val_rows, target)

    results_table: list[dict] = []
    best_lambda: float = lambdas[0]
    best_rmse: float = float("inf")
    best_scaler: Optional[StandardScaler] = None
    best_model: Optional[RidgeRegressor] = None
    last_error: Optional[Exception] = None

    for lam in lambdas:
        try:
            scaler, model = train_baseline(X_train, y_train, lam)
            metrics = evaluate(model, scaler, X_val, y_val)
            results_table.append({
                "lambda": lam,
                "val_rmse": metrics["rmse"],
                "val_mae": metrics["mae"],
                "val_r2": metrics["r2"],
            })
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_lambda = lam
                best_scaler = scaler
                best_model = model
        except ValueError:
            # Singular matrix or similar — record as failed and continue
            results_table.append({
                "lambda": lam,
                "val_rmse": math.inf,
                "val_mae": math.inf,
                "val_r2": math.inf,
            })
            last_error = ValueError(f"Singular matrix for lambda={lam}")

    if best_scaler is None or best_model is None:
        # All lambdas failed
        raise last_error if last_error else ValueError("All lambdas failed")

    return best_scaler, best_model, best_lambda, results_table
