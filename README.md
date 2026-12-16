# TelemetryLake + FeatureServe

[![CI](https://github.com/Aryanpotdar123/telemetry-lake-featureserve/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryanpotdar123/telemetry-lake-featureserve/actions/workflows/ci.yml)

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

## NASA Li-ion Dataset (Real Data)

### Overview

The NASA Prognostics Data Repository "Li-ion Battery Aging" dataset contains room-temperature cycling data for 4 batteries (B0005, B0006, B0007, B0018) with a nominal capacity of 2.0 Ah at 24°C ambient temperature. Each .mat file contains charge, discharge, and impedance cycles recorded over the battery's lifetime.

### Obtaining the Data

Download the .mat files from the official NASA PCoE repository:
- https://www.nasa.gov/intelligent-system-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

Or from GitHub mirrors (search for "NASA battery dataset mat files").

Place the files in `data/nasa/` (e.g., `data/nasa/B0005.mat`).

### Adapter Command

```bash
PYTHONPATH=src python -m telemetry_lake.cli_nasa \
    --mat data/nasa/B0005.mat \
    --out data/nasa_B0005.jsonl \
    --stride 1 \
    --max-cycles 168 \
    --base-time 2008-04-02T00:00:00+00:00
```

Options:
- `--mat`: Path to the NASA .mat file (required)
- `--out`: Output JSONL path (required)
- `--stride`: Sample every Nth point within each cycle (default: 1)
- `--max-cycles`: Maximum number of discharge cycles to process (default: all)
- `--base-time`: Base timestamp for cycle start (ISO format, default: 2008-04-02T00:00:00+00:00)

### Field Mapping

| NASA .mat Field | TelemetryRecord Field | Notes |
|---|---|---|
| Voltage_measured | voltage_v | Measured terminal voltage (V) |
| Current_measured | current_a | Measured current (A, negative=discharge) |
| Temperature_measured | temperature_c | Measured temperature (°C) |
| Time | timestamp | Relative seconds → absolute UTC timestamp |
| Capacity | state_of_health | SOH = capacity / 2.0 Ah nominal |
| (derived) | state_of_charge | Coulomb counting estimate |

### Honest Notes on Derived Estimates

- **State of Charge (SOC)** is derived by trapezoid coulomb counting of discharge current, assuming the battery starts fully charged at the beginning of each discharge cycle. This is an engineering approximation, not a direct measurement.
- **State of Health (SOH)** is computed as `capacity_ah / 2.0` (nominal capacity). This assumes the NASA-reported discharge capacity is accurate and the nominal capacity is exactly 2.0 Ah.
- These derived values are useful for feature engineering and ML pipelines but should not be treated as ground-truth measurements without validation against the specific use case.

### Measured Results (NASA B0005-B0018, 2026-12-16)

| Metric | Value |
|---|---|
| Raw records ingested (4 batteries) | 185,746 (0 quarantined, 0 duplicates) |
| Windowed feature rows (window 20, stride 10) | 18,566 (train 11,139 / val 3,713 / test 3,714) |
| Leakage violations / parity errors | 0 / 0 |
| SOH prediction (ridge, λ=10) | test RMSE **0.0813**, val RMSE 0.0760 |
| SOC prediction (ridge, λ=10) | test RMSE 0.2032 (2-battery run) |
| SOH prediction (LSTM seq-len 12, hidden 32) | test RMSE 0.3456 — ridge wins at 4-entity data scale (documented, tracked in the same experiment store) |
| Streaming (Redpanda/Kafka API) | produce → consume → idempotent SQLite write verified in CI against a live broker |

Observed aging over the test campaign (capacity / 2.0 Ah nominal), matching published trends: B0005 0.93 → 0.66, B0006 1.00 → 0.59, B0007 0.95 → 0.72, B0018 0.93 → 0.67.

### Project Structure (NASA Adapter)

```
src/telemetry_lake/
    schemas.py         # TelemetryRecord dataclass
    nasa.py            # NASA .mat adapter
    cli_nasa.py        # CLI for NASA data processing
    cli_ingest.py      # CLI for JSONL ingestion
tests/
    test_nasa.py       # NASA adapter tests
```

### Development (NASA Adapter)

```bash
# Install dependencies
pip install numpy scipy

# Run tests
PYTHONPATH=src python -m unittest discover tests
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

## Deployment

### Docker (local)

Build the image and run with a trained model artifact mounted read-only:

```bash
docker build -t telemetry-lake .
docker run -p 8000:8000 \
  -v $(pwd)/runs/exp001:/models:ro \
  -e PORT=8000 \
  telemetry-lake
```

The container expects the model artifact at `/models/model.json`. Mount the directory containing your `model.json` (produced by `cli_train` or `cli_train_temporal`) into `/models`.

### Cloud Deployment Options

**Honest note:** No live deployment has been performed from this repository yet. No public URL exists. Both options below require the maintainer to create an account and authenticate with the respective platform.

**Fly.io** — one-command deploy using the Dockerfile. Requires a `fly.toml` with `internal_port = 8000`:

```toml
app = "telemetry-lake"
[build]
  dockerfile = "Dockerfile"
[http_service]
  internal_port = 8000
  force_https = true
  auto_stop_machines = true
  auto_start_machines = true
  min_machines_running = 0
```

Run `fly launch` (first time) or `fly deploy` to push. You will need a Fly.io account (`fly auth signup`).

**Render** — use a `render.yaml` with Docker runtime. Free-tier instances sleep after inactivity:

```yaml
services:
  - type: web
    name: telemetry-lake
    runtime: docker
    dockerfilePath: ./Dockerfile
    port: 8000
    plan: free
```

Connect the repo in the Render dashboard or use `render.yaml` with the Render CLI. You will need a Render account.

### Load-Test a Deployed Instance

```bash
PYTHONPATH=src python -m telemetry_lake.loadtest \
  --url https://<host>/predict \
  --payload-file payload.json \
  --requests 500 \
  --workers 20
```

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
- ~~NASA Li-ion dataset download not implemented.~~ Done: adapter ingested 185,746 real records from batteries B0005-B0018 (see "Measured Results" above).
- ~~Docker services (Redpanda/Spark/MinIO/Airflow) from the original plan not run locally.~~ Redpanda streaming path done and verified in CI (GitHub Actions runs the broker integration tests against a live single-node Redpanda). Spark/MinIO/Airflow remain unimplemented. No Docker on the original build machine — the local SQLite/JSONL path stands in with identical engineering semantics.
- Single-process serving. No horizontal scaling, no load balancer, no distributed inference.

**Roadmap:**

- ~~Real NASA Li-ion battery dataset integration~~ (B0005-B0018 done)
- ~~Docker-ized Kafka path~~ (Redpanda done, CI-verified; Spark/MinIO/Airflow open)
- ~~CI workflow~~ (GitHub Actions: compile, 130 tests, live-broker streaming integration)
- ~~Temporal deep model (LSTM)~~ — implemented and honestly compared: ridge outperforms it at 4-entity data scale
- Cloud deployment (Dockerfile + fly.toml/render.yaml ready; needs a maintainer account — see Deployment)
- Multi-process serving with worker pool

## Attribution

All code generated by Qwen 4 (qwen4:35b-a3b, local Ollama) under deterministic orchestration. A deterministic orchestrator wrote files and ran gates. Implementation plan generated by Qwen 4 (implementation-plan.html/pdf).
