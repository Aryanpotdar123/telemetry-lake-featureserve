# TelemetryLake + FeatureServe

End-to-end MLOps pipeline for battery telemetry: simulate -> ingest -> feature engineering -> feature store -> training -> serving -> load/failure testing. Built as a portfolio project for data/ML engineering roles in the autonomous-systems battery telemetry domain.

## Architecture

```
┌───────────┐    ┌───────────┐    ┌──────────────┐    ┌───────────────┐
│ Simulator │───>│  Ingest   │───>│ Offline Store │───>│   Features    │
│ (seeded,  │    │ (SQLite,  │    │  (SQLite,    │    │ (sliding win, │
│  4 anomaly│    │  idempotent│    │  event-keyed) │    │  temporal split│
│  types)   │    │  quarantine)│    └──────────────┘    │  leakage check)│
└───────────┘    └───────────┘                          └───────┬───────┘
                                                                 │
                                                                 v
┌───────────┐    ┌───────────┐    ┌──────────────┐    ┌───────────────┐
│ Monitoring│<───│  Serving  │<───│   Registry    │<───│    Training   │
│ (load test,│   │ (FastAPI,  │    │ (ExperimentStore,│  │ (ridge, closed- │
│  acceptance)│   │  Prometheus)│   │  model.json,    │  │  form, grid search│
└───────────┘    └───────────┘    │  model_card.md)│    └───────────────┘
                                  └──────────────┘
```

## Quickstart

### Prerequisites

- Python 3.12
- A virtual environment with serving dependencies:

```bash
python -m venv ~/venvs/telemetry-lake
source ~/venvs/telemetry-lake/bin/activate
pip install fastapi uvicorn httpx pydantic
```

### 1. Simulate telemetry

```bash
PYTHONPATH=src python -m telemetry_lake.cli --devices 3 --samples 60 --seed 42 --output data/telemetry.jsonl
```

### 2. Ingest into staging

```bash
PYTHONPATH=src python -m telemetry_lake.cli_ingest --input data/telemetry.jsonl --db data/staging.db --source simulator
```

Re-running the same command is a no-op (sha256 checkpoint detects replay).

### 3. Engineer features

```bash
PYTHONPATH=src python -m telemetry_lake.cli_features --db data/staging.db --window-size 10 --stride 5 --train-frac 0.7 --val-frac 0.15 --offline-out data/offline.db --online-out data/online.db
```

### 4. Train

```bash
PYTHONPATH=src python -m telemetry_lake.cli_train --offline-db data/offline.db --experiment data/experiments.db --target remaining_useful_life --out runs/exp001
```

Produces `runs/exp001/model.json` and `runs/exp001/model_card.md`.

### 5. Serve

```bash
PYTHONPATH=src python -m telemetry_lake.cli_serve --artifact runs/exp001/model.json --host 127.0.0.1 --port 8000
```

### 6. Load test

```bash
PYTHONPATH=src python -m telemetry_lake.loadtest --url http://127.0.0.1:8000/predict --payload-file data/payload.json --requests 300 --workers 10 --report data/loadtest_report.json
```

### 7. Acceptance evidence

```bash
PYTHONPATH=src python -m telemetry_lake.acceptance --root data/ --out data/acceptance.json
```

### Run tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Stage-by-Stage

| Stage | CLI Module | What It Proves | Key Engineering Properties |
|-------|-----------|----------------|---------------------------|
| Simulate | `telemetry_lake.cli` | Deterministic synthetic battery telemetry generation | Seeded RNG, 4 anomaly types, JSONL output |
| Ingest | `telemetry_lake.cli_ingest` | Idempotent event ingestion with quarantine | Natural-key idempotency (event_id), sha256 checkpoint no-op replay, envelope schema versioning, quarantine table for malformed records |
| Features | `telemetry_lake.cli_features` | Leakage-safe temporal feature engineering | 13 sliding-window features/device, temporal split (train/val/test), leakage detection, Feast-style offline/online SQLite stores, materialize + parity check |
| Train | `telemetry_lake.cli_train` | Reproducible model training with experiment tracking | Closed-form ridge regression (hand-written Gaussian elimination), train-only standardization, lambda grid search, SQLite ExperimentStore (start_run/log_metrics/get_best_run), model.json + Markdown model card |
| Serve | `telemetry_lake.cli_serve` | Production-style model serving | FastAPI app factory, /predict, /predict/batch (atomic), /health, /ready, /metrics (Prometheus text format, hand-rolled registry), Pydantic v2 validation |
| Load Test | `telemetry_lake.loadtest` | Concurrent request handling under load | Configurable workers/requests, nearest-rank percentiles, error-rate accounting |
| Acceptance | `telemetry_lake.acceptance` | Evidence collection for CI/portfolio review | JSON evidence collector, aggregates stage outputs |

## Testing

91 unittest tests passing. Coverage includes:

- Unit tests for each module (10 test files)
- End-to-end integration test exercising the full pipeline: simulate -> ingest -> features -> train -> serve -> predict -> load test
- Idempotency verification (replay produces checkpoint no-op)
- Artifact corruption handling (ModelArtifactError on corrupt/truncated model.json)
- Dead-server resilience (load test against unreachable host: 20/20 errors counted, error_rate 1.0, no crash)

## Measured Results

Measured on 2026-12-16 on a loaded workstation:

| Metric | Value |
|--------|-------|
| Unit tests passing | 91 |
| Simulation records ingested | 60 (idempotent replay = checkpoint no-op) |
| Windowed feature rows | 9 (from 3 devices) |
| Train reproducibility | Bit-identical across runs |
| Serving throughput | 300/300 requests OK at 148 req/s |
| Serving latency (p50) | 57 ms |
| Serving latency (p95) | 1131 ms |
| Serving latency (p99) | 1221 ms |
| Dead-server load test | 20/20 errors counted, error_rate 1.0, no crash |
| Corrupt artifact handling | ModelArtifactError raised correctly |

## Design Decisions

**Idempotency via natural keys.** Ingest uses event_id as a natural key. Duplicate records are rejected at the SQLite level. Re-running ingestion on the same input file produces a sha256 checkpoint no-op — zero writes, zero side effects.

**Checkpoint hashing.** Each ingest run computes a sha256 hash of the input file. If the hash matches a prior run, the stage short-circuits. This prevents accidental double-ingestion in orchestrated pipelines.

**Temporal leakage-safe splits.** Feature engineering enforces temporal ordering: train/val/test splits are strictly chronological. A leakage detection step verifies no future information contaminates training features.

**Train-only scaler fit.** Standardization statistics (mean, std) are computed exclusively on the training split and applied to val/test. No data leakage from evaluation into the scaler.

**Closed-form determinism.** Ridge regression is solved via hand-written Gaussian elimination on the normal equations. No iterative solver, no random seeds, no convergence tolerance — identical inputs produce bit-identical outputs.

**Atomic batch serving.** The /predict/batch endpoint processes all items in a single transaction. Partial failures are not possible — either all predictions succeed or the request fails.

**Hand-rolled Prometheus exposition.** The /metrics endpoint serves Prometheus text format from a hand-rolled registry (no prometheus_client dependency). This keeps the dependency surface minimal while producing standards-compliant metrics.

## Limitations + Roadmap

**Current limitations (stated honestly):**

- Model quality is illustrative only. Trained on 9 windowed rows from a 60-record synthetic simulation (test RMSE 0.169, negative R^2 on n=3). This demonstrates the pipeline mechanics, not production-grade predictive performance.
- NASA Li-ion dataset download not implemented. The pipeline is wired for it but the data source is not connected.
- Docker services (Redpanda/Spark/MinIO/Airflow) from the original plan not run locally. No Docker on the build machine. The local SQLite/JSONL path stands in for them with identical engineering semantics.
- Single-process serving. No horizontal scaling, no load balancer, no distributed inference.

**Roadmap:**

- Real NASA Li-ion battery dataset integration
- Docker-ized Kafka/Spark/MinIO/Airflow path matching the original implementation plan
- CI workflow (GitHub Actions: lint, test, e2e, artifact validation)
- Temporal deep model (LSTM or temporal convolutional network) replacing closed-form ridge
- Multi-process serving with worker pool

## Attribution

All code generated by Qwen 4 (qwen4:35b-a3b, local Ollama) under deterministic orchestration. A deterministic orchestrator wrote files and ran gates. Implementation plan generated by Qwen 4 (implementation-plan.html/pdf).
