#!/bin/bash
# TelemetryLake + FeatureServe — full execution demo (Stage 1-6)
set -e
cd /tmp/tlfs-demo
PY=~/venvs/telemetry-lake/bin/python

cls() { command clear 2>/dev/null || printf '\033c'; }

banner() {
  cls
  echo ""
  echo "  ╔══════════════════════════════════════════════════════════╗"
  printf "  ║  %-56s║\n" "$1"
  echo "  ╚══════════════════════════════════════════════════════════╝"
  echo ""
  sleep 3
}

step() {
  echo ""
  echo "  ▶ $1"
  echo "  ────────────────────────────────────────────────────────────"
  sleep 2
}

banner "TELEMETRYLAKE + FEATURESERVE"
echo "  End-to-end MLOps pipeline for battery telemetry"
echo "  simulate → ingest → features → train → serve → load/failure test"
echo ""
echo "  91 unit tests · idempotent ingestion · leakage-safe features"
echo "  closed-form ridge training · FastAPI serving · Prometheus metrics"
sleep 5

banner "STAGE 0 · TEST SUITE (91 TESTS)"
step "python -m unittest discover -s tests"
PYTHONPATH=src $PY -m unittest discover -s tests 2>&1 | tail -4
sleep 3

banner "STAGE 1 · TELEMETRY SIMULATION"
step "Deterministic seeded simulator, 4 anomaly types"
PYTHONPATH=src $PY -m telemetry_lake.cli --devices 3 --samples 20 --seed 7 --output data/sim.jsonl
step "First 2 records (JSONL)"
head -n 2 data/sim.jsonl | cut -c1-160
sleep 3

banner "STAGE 2 · INGESTION (IDEMPOTENT)"
step "Ingest 60 records into SQLite staging"
PYTHONPATH=src $PY -m telemetry_lake.cli_ingest --input data/sim.jsonl --db data/stage2.db --source demo
step "Replay same file — must be a no-op (sha256 checkpoint)"
PYTHONPATH=src $PY -m telemetry_lake.cli_ingest --input data/sim.jsonl --db data/stage2.db --source demo
sleep 3

banner "STAGE 3 · FEATURES + FEATURE STORE"
step "Sliding windows (size 10, stride 5), temporal split, parity check"
PYTHONPATH=src $PY -m telemetry_lake.cli_features --db data/stage2.db \
  --window-size 10 --stride 5 --train-frac 0.6 --val-frac 0.2 \
  --offline-out data/offline.db --online-out data/online.db
sleep 3

banner "STAGE 4 · TRAINING + EXPERIMENT TRACKING"
step "Closed-form ridge regression, lambda grid search, tracked run"
PYTHONPATH=src $PY -m telemetry_lake.cli_train --offline-db data/offline.db \
  --experiment demo --target label_soc --out runs/
sleep 1
step "Model card (excerpt)"
ART=$(ls -d runs/demo/*/ | head -1)
head -n 14 "$ART/model_card.md"
sleep 3

banner "STAGE 5 · SERVING API (FASTAPI)"
step "Start uvicorn on 127.0.0.1:8787"
PYTHONPATH=src $PY -m telemetry_lake.cli_serve --artifact "$ART/model.json" --host 127.0.0.1 --port 8787 &
SERVER_PID=$!
sleep 4
step "GET /health"
curl -s http://127.0.0.1:8787/health
echo ""
step "POST /predict"
python3 -c "
import json
art = json.load(open('$ART/model.json'))
print(json.dumps({'entity_id': 'demo-device', 'features': {n: 0.5 for n in art['feature_names']}}))
" > /tmp/demo_payload.json
curl -s -X POST http://127.0.0.1:8787/predict -H 'Content-Type: application/json' -d @/tmp/demo_payload.json | cut -c1-200
echo ""
step "GET /metrics (Prometheus exposition)"
curl -s http://127.0.0.1:8787/metrics | grep -v '^#' | head -6
sleep 3

banner "STAGE 6 · LOAD + FAILURE INJECTION"
step "300 requests, 20 workers"
PYTHONPATH=src $PY -m telemetry_lake.loadtest --url http://127.0.0.1:8787/predict \
  --payload-file /tmp/demo_payload.json --requests 300 --workers 20 | head -9
step "Kill the server, then load the dead port — errors must be counted, never crash"
kill $SERVER_PID 2>/dev/null || true
sleep 2
PYTHONPATH=src $PY -m telemetry_lake.loadtest --url http://127.0.0.1:8787/predict \
  --payload-file /tmp/demo_payload.json --requests 20 --workers 5 \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print(f\"dead-server: total={r['total']} errors={r['errors']} error_rate={r['error_rate']}\")"
step "Acceptance evidence collector"
PYTHONPATH=src $PY -m telemetry_lake.acceptance --root . --out data/acceptance.json \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print('experiments:', len(r['experiments']), '| model artifacts:', r['artifact_inventory'])"
sleep 3

banner "COMPLETE"
echo "  Stages 1-6 executed end to end from scratch."
echo "  README.md documents architecture, measured results, and design decisions."
echo ""
sleep 8
