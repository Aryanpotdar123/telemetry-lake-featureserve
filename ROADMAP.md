# Roadmap — What's Remaining

Last completed state: commit `f14ec80` (2026-12-16). CI green: `test` (130 unit/e2e tests) + `streaming` (live Redpanda broker integration) jobs.
Resume context: all commands assume `cd` into the repo root with `PYTHONPATH=src`, using the venv at `~/venvs/telemetry-lake/bin/python` (fastapi, uvicorn, httpx, pydantic, numpy, scipy, kafka-python, torch-CPU installed there). The venv lives on the Linux filesystem because the repo disk is NTFS/noexec — recreate it with `python3 -m venv ~/venvs/telemetry-lake && pip install fastapi "uvicorn[standard]" httpx numpy scipy kafka-python torch --index-url https://download.pytorch.org/whl/cpu` if the machine was rebuilt.

## 1. Cloud deployment (only blocker: an account)

Everything is built; nothing is deployed. No live URL exists yet.

- [ ] Create a Fly.io account (or Render) and install `flyctl` / link GitHub.
- [ ] `fly launch` from the repo root — `Dockerfile`, `requirements.txt`, and `fly.toml` are ready. The container expects the model artifact mounted at `/models/model.json`:
  `fly deploy` then `fly ssh console -C "ls /models"` or run with a volume.
- [ ] Render alternative: `render.yaml` is ready; create a Blueprint from the repo.
- [ ] After deploy, run the load test against the public URL:
  `PYTHONPATH=src python -m telemetry_lake.loadtest --url https://<host>/predict --payload-file payload.json --requests 500 --workers 20`
- [ ] Record the real latency/throughput numbers into the README "Measured Results" table (this is the "deployed and load-tested in production" resume line).
- [ ] TLS is terminated by the platform; if self-hosting instead, add a reverse proxy (Caddy/nginx) — not needed for Fly/Render.

## 2. Demo video v2 (current video covers stages 1–6 on synthetic data only)

- [ ] Re-record `docs/demo-execution.mp4` extending `docs/demo.sh` with: NASA adapter run on a real `.mat` (obtain via the LFS mirror in README), the streaming path (`docker compose up`, `cli_stream`), and the LSTM training CLI. Record with `ffmpeg -f x11grab` as before; bump gnome-terminal font to 16pt via gsettings for readability, restore after.
- [ ] Embed the video in the README (it is currently only a file in `docs/`).

## 3. Spark / MinIO / Airflow path (from the original implementation plan)

The plan documents (`implementation-plan.html/pdf`) describe Parquet-on-MinIO storage, Spark batch backfill, GE-style quality gates, and Airflow DAGs. None of this is implemented — the SQLite/JSONL local path and the Redpanda stream stand in for it.

- [ ] Decide if this is still worth it: it adds heavyweight keywords (Spark, Airflow, object storage) but duplicates semantics the project already demonstrates. If yes, do it Docker-only and extend the CI `streaming` job pattern (boot compose services, integration-test, tear down).
- [ ] Minimal credible version: MinIO + `pyarrow` Parquet writer partitioning by `device_id`/`date`, Spark not strictly required — a `cli_export_parquet` using pyarrow alone may be enough for the resume bullet, with Spark optional.

## 4. RUL prediction (remaining-useful-life) — strongest remaining ML addition

The NASA dataset's classic task. Capacity-fade end-of-life is conventionally 70 % of nominal (1.4 Ah); the data already shows B0006 crossing below that.

- [ ] Add `label_rul` (cycles or time until capacity < 1.4 Ah) derived per battery in `nasa.py` or a new `rul.py`.
- [ ] Train ridge baseline + LSTM on the same experiment store; publish RMSE per model in the README. This turns the project from SOH regression into the prognostics domain, which is the actual NASA benchmark framing.

## 5. Model registry & promotion

- [ ] Currently "best model" selection is a manual `get_best_run` query. Add a `promote` command that writes a `registry.json` (experiment, run_id, metric, value) under `runs/`, and make `cli_serve --artifact` accept a registry reference (`experiment:best`) resolving automatically.
- [ ] Serving currently loads a static artifact path; add auto-reload on registry change (cheap: check mtime) if desired.

## 6. Data-quality gates beyond schema validation

- [ ] Great Expectations-style suites are in the plan but unimplemented. Minimal version: a `quality` module with per-batch checks (SOC bounds drift, voltage range sanity, anomaly-rate alert threshold) wired as a post-ingest gate that quarantines failing windows; tests mirror the existing ingest-quarantine pattern.

## 7. SOC model improvement (optional — RMSE 0.20 has a data ceiling)

- [ ] SOC is derived by coulomb counting from rest/step current profiles, so the label itself is approximate. Options: use discharge-pulse segments only, or drop the SOC task and keep SOH/RUL as the primary targets. Do not over-engineer against a noisy label.

## 8. Serving hardening

- [ ] API keys or basic auth on `/predict` (currently open), rate limiting, request-size cap (batch endpoint already caps at 1000).
- [ ] Multi-worker serving: `uvicorn --workers N` works with the current app (metrics registry is per-process — document or switch to a shared backend if exactness matters).
- [ ] Real Prometheus scrape + a Grafana dashboard JSON (the `/metrics` endpoint is hand-rolled exposition; Grafana provisioning YAML is a nice-to-have for the deploy story).

## Housekeeping (small)

- [ ] NASA `.mat` acquisition: document the exact working mirror URL in the README (currently says "search GitHub mirrors"; the working source was `media.githubusercontent.com/media/bluemind1285-ux/DSP/main/1. BatteryAgingARC-FY08Q4/B0005.mat` etc.).
- [ ] Action version bumps: `actions/checkout@v4` / `setup-python@v5` trigger a Node 20 deprecation notice on runners; upgrading silences it (cosmetic).
- [ ] The harmless `ResourceWarning: unclosed <socket.socket>` at test teardown (stub HTTP server in the load test) — close the server socket in `tearDown` if it bothers you.
