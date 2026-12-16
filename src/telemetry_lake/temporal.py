"""Temporal LSTM regressor for sequential battery degradation prediction.

Core correctness property: X[i] contains features from windows t-seq_len..t-1
(PAST ONLY), while y[i] is the target at window t. This guarantees no
look-ahead leakage in the temporal model.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Torch availability check (no actual import at module level)
# ---------------------------------------------------------------------------
TORCH_AVAILABLE: bool = importlib.util.find_spec("torch") is not None

# Whitelist of known columns in the feature_rows table (offline feature store).
_KNOWN_COLUMNS: frozenset = frozenset({
    "entity_id",
    "as_of",
    "window_end",
    "telemetry_record_count",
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
    "label_soc",
    "label_soh",
    "label_anomaly",
    "label_quality",
})


def _validate_columns(names: List[str]) -> List[str]:
    """Validate column names against the known whitelist to prevent SQL injection."""
    validated: List[str] = []
    for name in names:
        if name not in _KNOWN_COLUMNS:
            raise ValueError(
                f"Unknown column {name!r}. Allowed columns: {sorted(_KNOWN_COLUMNS)}"
            )
        validated.append(name)
    return validated


# ---------------------------------------------------------------------------
# Data loading helper
# ---------------------------------------------------------------------------
def load_entity_histories(
    db_path: str,
    feature_names: List[str],
    target: str,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load all entity histories from the offline SQLite store.

    Returns a dict mapping entity_id -> list of row dicts ordered by as_of.
    """
    # Validate all user-supplied column names against the whitelist
    validated_features = _validate_columns(feature_names)
    validated_target = _validate_columns([target])[0]

    # Build the column list for SELECT: entity_id, as_of, features, target
    select_cols: List[str] = ["entity_id", "as_of"]
    for col in validated_features:
        if col not in select_cols:
            select_cols.append(col)
    if validated_target not in select_cols:
        select_cols.append(validated_target)

    cols_sql = ", ".join(select_cols)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(
            "SELECT DISTINCT entity_id FROM feature_rows ORDER BY entity_id"
        )
        entity_ids = [row[0] for row in cursor.fetchall()]
    finally:
        conn.close()

    histories: Dict[str, List[Dict[str, Any]]] = {}
    for eid in entity_ids:
        rows: List[Dict[str, Any]] = []
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            cursor = conn.execute(
                f"SELECT {cols_sql} FROM feature_rows WHERE entity_id = ? ORDER BY as_of",
                (eid,),
            )
            for row in cursor.fetchall():
                rows.append(dict(row))
        finally:
            conn.close()
        if rows:
            histories[eid] = rows
    return histories


# ---------------------------------------------------------------------------
# Sequence building
# ---------------------------------------------------------------------------
def build_sequences(
    histories: Dict[str, List[Dict[str, Any]]],
    feature_names: List[str],
    target: str,
    seq_len: int,
    standardize_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Build sliding-window sequences from entity histories.

    NO-LEAKAGE GUARANTEE:
        X[i] = features from windows [t - seq_len, ..., t - 1] (PAST ONLY)
        y[i] = target value at window t (the future relative to X[i])

    Entities with fewer than seq_len + 1 observations are dropped.

    Args:
        histories: mapping entity_id -> ordered list of row dicts.
        feature_names: list of feature column names to extract.
        target: target column name for y.
        seq_len: number of past time steps per sequence.
        standardize_stats: optional (mean, std) arrays; if None, computed from data.

    Returns:
        (X, y, stats) where X shape is (n, seq_len, n_features),
        y shape is (n,), stats is (mean, std) each shape (n_features,).
    """
    all_X: List[np.ndarray] = []
    all_y: List[float] = []

    for _eid, rows in sorted(histories.items()):
        n = len(rows)
        if n < seq_len + 1:
            continue
        for t in range(seq_len, n):
            window = np.array(
                [[float(row[f]) for f in feature_names] for row in rows[t - seq_len : t]],
                dtype=np.float64,
            )
            all_X.append(window)
            all_y.append(float(rows[t][target]))

    if not all_X:
        empty = np.empty((0, seq_len, len(feature_names)), dtype=np.float64)
        return empty, np.empty(0, dtype=np.float64), (np.zeros(len(feature_names)), np.ones(len(feature_names)))

    X = np.stack(all_X, axis=0)  # (n, seq_len, n_features)
    y = np.array(all_y, dtype=np.float64)  # (n,)

    # Standardization stats
    if standardize_stats is None:
        # Compute over all timesteps across all sequences
        flat = X.reshape(-1, X.shape[2])  # (n*seq_len, n_features)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)  # avoid division by zero
    else:
        mean, std = standardize_stats

    # Apply standardization to X (y is NOT standardized to keep metrics interpretable)
    X = (X - mean) / std

    return X, y, (mean, std)


# ---------------------------------------------------------------------------
# Time-based splitting
# ---------------------------------------------------------------------------
def split_by_time(
    X: np.ndarray,
    y: np.ndarray,
    as_of_list: List[str],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Deterministic time-ordered split by as_of timestamps.

    Uses stable argsort on as_of strings (ISO format sorts lexicographically).
    Returns dict with keys 'train', 'val', 'test' mapping to (X, y) tuples.
    """
    n = len(as_of_list)
    if n == 0:
        empty_X = X.reshape(0, *X.shape[1:]) if X.ndim > 0 else X
        empty_y = np.empty(0, dtype=np.float64)
        return {"train": (empty_X, empty_y), "val": (empty_X, empty_y), "test": (empty_X, empty_y)}

    # Stable sort by as_of (ISO strings sort correctly lexicographically)
    indices = np.argsort(np.array(as_of_list), kind="stable")
    X_sorted = X[indices]
    y_sorted = y[indices]

    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    return {
        "train": (X_sorted[:train_end], y_sorted[:train_end]),
        "val": (X_sorted[train_end:val_end], y_sorted[train_end:val_end]),
        "test": (X_sorted[val_end:], y_sorted[val_end:]),
        "train_idx": indices[:train_end],
        "val_idx": indices[train_end:val_end],
        "test_idx": indices[val_end:],
    }


# ---------------------------------------------------------------------------
# Metrics (numpy-only, same output shape as modeling.evaluate)
# ---------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute regression metrics.

    Returns dict with keys: rmse, mae, r2, n.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "n": 0}

    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {"rmse": rmse, "mae": mae, "r2": r2, "n": n}


# ---------------------------------------------------------------------------
# LSTM Regressor
# ---------------------------------------------------------------------------
class LSTMRegressor:
    """Simple LSTM regressor for temporal sequence prediction.

    Architecture: LSTM -> last hidden state -> Linear head.
    Uses Adam optimizer with MSE loss and early stopping on validation RMSE.

    Torch is imported lazily inside __init__ so that importing this module
    never triggers a torch import at module level.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        seed: int = 42,
    ) -> None:
        """Initialize LSTM regressor.

        Args:
            n_features: number of input features per timestep.
            hidden_size: LSTM hidden state dimension.
            num_layers: number of LSTM layers.
            seed: random seed for reproducibility.
        """
        import torch
        import torch.nn as nn

        self._torch = torch
        self._nn = nn
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seed = seed

        torch.manual_seed(seed)

        # Build the nn.Module network as a composition attribute
        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=n_features,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                )
                self.head = nn.Linear(hidden_size, 1)

        self._net = _Net()
        self._best_val_rmse: float = float("inf")
        self._best_state: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Delegated nn.Module protocol methods
    # ------------------------------------------------------------------
    def parameters(self) -> Any:
        """Delegate to the inner nn.Module."""
        return self._net.parameters()

    def train(self) -> "LSTMRegressor":
        """Set inner network to training mode."""
        self._net.train()
        return self

    def eval(self) -> "LSTMRegressor":
        """Set inner network to evaluation mode."""
        self._net.eval()
        return self

    def state_dict(self) -> Any:
        """Return state dict from inner network."""
        return self._net.state_dict()

    def load_state_dict(self, state_dict: Any) -> Any:
        """Load state dict into inner network."""
        return self._net.load_state_dict(state_dict)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        lr: float = 1e-2,
        patience: int = 10,
    ) -> List[Dict[str, Any]]:
        """Train the LSTM model.

        Args:
            X_train: training sequences (n, seq_len, n_features).
            y_train: training targets (n,).
            X_val: validation sequences.
            y_val: validation targets.
            epochs: maximum number of training epochs.
            lr: learning rate for Adam.
            patience: early stopping patience (epochs without improvement).

        Returns:
            List of dicts with keys: epoch, train_loss, val_rmse.
        """
        import torch

        torch.manual_seed(self.seed)

        device = torch.device("cpu")
        self._net = self._net.to(device)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()

        # Convert to tensors
        X_tr = torch.tensor(X_train, dtype=torch.float32, device=device)
        y_tr = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
        y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)

        history: List[Dict[str, Any]] = []
        best_val_rmse = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            self._net.train()
            optimizer.zero_grad()
            output = self._forward(X_tr)
            loss = criterion(output, y_tr)
            loss.backward()
            optimizer.step()

            train_loss = float(loss.item())
            val_rmse = self._compute_rmse(X_val_t, y_val_t)

            history.append({"epoch": epoch, "train_loss": train_loss, "val_rmse": val_rmse})

            # Early stopping check
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state = {k: v.clone() for k, v in self._net.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        # Restore best weights
        if best_state is not None:
            self._net.load_state_dict(best_state)
            self._best_val_rmse = best_val_rmse
            self._best_state = best_state

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict targets for input sequences.

        Args:
            X: input sequences (n, seq_len, n_features).

        Returns:
            Predictions array of shape (n,).
        """
        import torch

        device = torch.device("cpu")
        X_t = torch.tensor(X, dtype=torch.float32, device=device)
        self._net.eval()
        with torch.no_grad():
            output = self._forward(X_t)
        return output.squeeze(1).numpy().astype(np.float64)

    def _forward(self, X_t: Any) -> Any:
        """Forward pass through LSTM + linear head."""
        lstm_out, _ = self._net.lstm(X_t)
        # Take last timestep output
        last_output = lstm_out[:, -1, :]
        output = self._net.head(last_output)
        return output

    def _compute_rmse(self, X_t: Any, y_t: Any) -> float:
        """Compute RMSE for validation set."""
        import torch

        self._net.eval()
        with torch.no_grad():
            output = self._forward(X_t)
            mse = torch.nn.functional.mse_loss(output, y_t)
        return float(torch.sqrt(mse).item())

    def save(self, path: str) -> None:
        """Save model weights and metadata to path."""
        import torch

        state = self._net.state_dict()
        meta = {
            "n_features": self.n_features,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "seed": self.seed,
        }
        torch.save({"state_dict": state, "meta": meta}, path)

    @classmethod
    def load(cls, path: str) -> "LSTMRegressor":
        """Load model from saved path."""
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        meta = checkpoint["meta"]
        model = cls(
            n_features=meta["n_features"],
            hidden_size=meta["hidden_size"],
            num_layers=meta["num_layers"],
            seed=meta["seed"],
        )
        model._net.load_state_dict(checkpoint["state_dict"])
        model._net.eval()
        return model
