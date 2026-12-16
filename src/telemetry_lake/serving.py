"""Model serving API for TelemetryLake + FeatureServe (Stage 5)."""

import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response
from pydantic import BaseModel, ConfigDict, field_validator


class ModelArtifactError(Exception):
    """Raised when a model artifact is missing or invalid."""


REQUIRED_KEYS = frozenset({"scaler_mean", "scaler_std", "weights", "feature_names", "ridge_lambda"})


class ModelService:
    """Loads a model artifact and provides prediction methods."""

    def __init__(self, artifact_path: str) -> None:
        self._artifact_path = artifact_path
        data = self._load_and_validate(artifact_path)
        self._feature_names: list[str] = data["feature_names"]
        self._scaler_mean: list[float] = data["scaler_mean"]
        self._scaler_std: list[float] = data["scaler_std"]
        self._weights: list[float] = data["weights"]
        self._ridge_lambda: float = data["ridge_lambda"]

    @staticmethod
    def _load_and_validate(path: str) -> dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise ModelArtifactError(f"Artifact file not found: {path}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelArtifactError(f"Artifact is not valid JSON: {exc}") from exc
        except OSError as exc:
            raise ModelArtifactError(f"Cannot read artifact: {exc}") from exc
        if not isinstance(data, dict):
            raise ModelArtifactError("Artifact must be a JSON object")
        missing = REQUIRED_KEYS - set(data.keys())
        if missing:
            raise ModelArtifactError(f"Missing keys in artifact: {sorted(missing)}")
        fn = data["feature_names"]
        sm = data["scaler_mean"]
        ss = data["scaler_std"]
        w = data["weights"]
        if not isinstance(fn, list) or len(fn) == 0:
            raise ModelArtifactError("feature_names must be a non-empty list")
        if not isinstance(sm, list) or not isinstance(ss, list) or not isinstance(w, list):
            raise ModelArtifactError("scaler_mean, scaler_std, weights must be lists")
        n = len(fn)
        if len(sm) != n or len(ss) != n:
            raise ModelArtifactError(f"Expected len(scaler_mean)==len(scaler_std)==len(feature_names)=={n}")
        if len(w) != n + 1:
            raise ModelArtifactError(f"Expected len(weights)==len(feature_names)+1=={n + 1}")
        return data

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    @property
    def ridge_lambda(self) -> float:
        return self._ridge_lambda

    @property
    def artifact_path(self) -> str:
        return self._artifact_path

    def _validate_features(self, features: dict[str, float]) -> None:
        expected = set(self._feature_names)
        provided = set(features.keys())
        missing = expected - provided
        unknown = provided - expected
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys: {sorted(missing)}")
        if unknown:
            parts.append(f"unknown keys: {sorted(unknown)}")
        if parts:
            raise ValueError("; ".join(parts))

    def _standardize_and_predict(self, features: dict[str, float]) -> float:
        self._validate_features(features)
        row = [
            (features[name] - self._scaler_mean[i]) / self._scaler_std[i]
            for i, name in enumerate(self._feature_names)
        ]
        row.append(1.0)
        return sum(r * w for r, w in zip(row, self._weights))

    def predict_one(self, features: dict[str, float]) -> float:
        """Predict a single sample. Raises ValueError on feature mismatch."""
        return self._standardize_and_predict(features)

    def predict_batch(self, items: list[dict[str, float]]) -> list[float]:
        """Predict a batch. Raises ValueError if any item is invalid."""
        return [self._standardize_and_predict(item) for item in items]


# --- Pydantic Schemas ---

FeatureVector = dict[str, float]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(strict=True)
    entity_id: str
    features: dict[str, float]

    @field_validator("entity_id")
    @classmethod
    def entity_id_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("entity_id must be non-empty")
        return v


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(strict=True)
    entity_id: str
    items: list[dict[str, float]]

    @field_validator("entity_id")
    @classmethod
    def entity_id_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("entity_id must be non-empty")
        return v

    @field_validator("items")
    @classmethod
    def items_min_length(cls, v: list[dict[str, float]]) -> list[dict[str, float]]:
        if len(v) < 1:
            raise ValueError("items must have at least 1 element")
        if len(v) > 1000:
            raise ValueError("items must have at most 1000 elements")
        return v


class PredictionResponse(BaseModel):
    entity_id: str
    prediction: float
    model_artifact: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    entity_id: str
    predictions: list[float]
    model_artifact: str
    latency_ms: float


# --- Metrics Registry ---


class MetricsRegistry:
    """Thread-safe metrics registry using stdlib only."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictions_total: int = 0
        self._prediction_errors_total: int = 0
        self._batch_requests_total: int = 0
        self._latency_sum: float = 0.0
        self._latency_count: int = 0
        self._latency_max: float = 0.0

    def record_prediction(self, latency_ms: float) -> None:
        with self._lock:
            self._predictions_total += 1
            self._latency_sum += latency_ms
            self._latency_count += 1
            if latency_ms > self._latency_max:
                self._latency_max = latency_ms

    def record_error(self) -> None:
        with self._lock:
            self._prediction_errors_total += 1

    def record_batch_request(self) -> None:
        with self._lock:
            self._batch_requests_total += 1

    @property
    def predictions_total(self) -> int:
        with self._lock:
            return self._predictions_total

    @property
    def prediction_errors_total(self) -> int:
        with self._lock:
            return self._prediction_errors_total

    @property
    def batch_requests_total(self) -> int:
        with self._lock:
            return self._batch_requests_total

    @property
    def latency_sum(self) -> float:
        with self._lock:
            return self._latency_sum

    @property
    def latency_count(self) -> int:
        with self._lock:
            return self._latency_count

    @property
    def latency_max(self) -> float:
        with self._lock:
            return self._latency_max

    def exposition_text(self, artifact: str | None, ridge_lambda: float | None) -> str:
        """Return Prometheus text exposition format v0.0.4."""
        with self._lock:
            lines: list[str] = []
            lines.append("# HELP predictions_total Total prediction requests.")
            lines.append("# TYPE predictions_total counter")
            lines.append(f"predictions_total {self._predictions_total}")
            lines.append("# HELP prediction_errors_total Total prediction errors.")
            lines.append("# TYPE prediction_errors_total counter")
            lines.append(f"prediction_errors_total {self._prediction_errors_total}")
            lines.append("# HELP batch_requests_total Total batch requests.")
            lines.append("# TYPE batch_requests_total counter")
            lines.append(f"batch_requests_total {self._batch_requests_total}")
            lines.append("# HELP prediction_latency_ms_count Count of prediction latency observations.")
            lines.append("# TYPE prediction_latency_ms_count counter")
            lines.append(f"prediction_latency_ms_count {self._latency_count}")
            lines.append("# HELP prediction_latency_ms_sum Sum of prediction latencies in ms.")
            lines.append("# TYPE prediction_latency_ms_sum counter")
            lines.append(f"prediction_latency_ms_sum {self._latency_sum}")
            lines.append("# HELP prediction_latency_ms_max Max prediction latency in ms.")
            lines.append("# TYPE prediction_latency_ms_max gauge")
            lines.append(f"prediction_latency_ms_max {self._latency_max}")
            if artifact is not None and ridge_lambda is not None:
                lines.append("# HELP model_info Model metadata.")
                lines.append("# TYPE model_info gauge")
                lines.append(f'model_info{{artifact="{artifact}",ridge_lambda="{ridge_lambda}"}} 1')
            return "\n".join(lines) + "\n"


# --- App Factory ---


def create_app(artifact_path: str) -> FastAPI:
    """Create a FastAPI application for model serving."""
    app = FastAPI()
    service: ModelService | None = None
    metrics = MetricsRegistry()

    try:
        service = ModelService(artifact_path)
    except ModelArtifactError:
        service = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = service is not None
        return {
            "status": "ok" if loaded else "error",
            "model_loaded": loaded,
            "artifact": artifact_path if loaded else None,
        }

    @app.get("/ready")
    def ready() -> Response:
        if service is None:
            return Response(status_code=503, content="Service Unavailable")
        return Response(status_code=200, content="OK")

    @app.post("/predict")
    def predict(request: PredictionRequest) -> Response:
        if service is None:
            return Response(
                status_code=404,
                content=json.dumps({"detail": "model_not_loaded"}),
                media_type="application/json",
            )
        t0 = time.perf_counter()
        try:
            pred = service.predict_one(request.features)
        except ValueError as exc:
            metrics.record_error()
            return Response(
                status_code=400,
                content=json.dumps({"detail": str(exc)}),
                media_type="application/json",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_prediction(elapsed_ms)
        body = PredictionResponse(
            entity_id=request.entity_id,
            prediction=pred,
            model_artifact=service.artifact_path,
            latency_ms=elapsed_ms,
        )
        return Response(content=body.model_dump_json(), media_type="application/json")

    @app.post("/predict/batch")
    def predict_batch(request: BatchPredictionRequest) -> Response:
        if service is None:
            return Response(
                status_code=404,
                content=json.dumps({"detail": "model_not_loaded"}),
                media_type="application/json",
            )
        t0 = time.perf_counter()
        try:
            preds = service.predict_batch(request.items)
        except ValueError as exc:
            metrics.record_error()
            return Response(
                status_code=400,
                content=json.dumps({"detail": str(exc)}),
                media_type="application/json",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record_batch_request()
        metrics.record_prediction(elapsed_ms)
        body = BatchPredictionResponse(
            entity_id=request.entity_id,
            predictions=preds,
            model_artifact=service.artifact_path,
            latency_ms=elapsed_ms,
        )
        return Response(content=body.model_dump_json(), media_type="application/json")

    @app.get("/metrics")
    def metrics_endpoint() -> Response:
        art = service.artifact_path if service else None
        rl = service.ridge_lambda if service else None
        text = metrics.exposition_text(art, rl)
        return Response(content=text, media_type="text/plain; version=0.0.4; charset=utf-8")

    return app
