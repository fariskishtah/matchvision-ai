#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
RUN_DIR="$PROJECT_DIR/data/product/run"
mkdir -p "$RUN_DIR"

for program in uv node npm ffmpeg ffprobe curl; do
  if ! command -v "$program" >/dev/null 2>&1; then
    echo "MatchVision startup failed: $program is missing." >&2
    exit 1
  fi
done
if [[ ! -f models/detector/best.pt ]]; then
  echo "MatchVision startup failed: models/detector/best.pt is missing. Restore the private checkpoint." >&2
  exit 1
fi
if [[ -f "$RUN_DIR/api.pid" ]] && kill -0 "$(cat "$RUN_DIR/api.pid")" 2>/dev/null; then
  echo "MatchVision is already running at http://127.0.0.1:8765"
  exit 0
fi
if lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "MatchVision startup failed: port 8765 is in use." >&2
  exit 1
fi

echo "Preparing Python environment…"
uv sync --extra test >/dev/null
echo "Building web application…"
(
  cd frontend
  # Reinstall only when the lockfile changed: npm ci replaces node_modules, and a
  # node_modules symlink to a *.nosync folder keeps dependencies out of iCloud.
  if [[ ! -f node_modules/.package-lock.json || package-lock.json -nt node_modules/.package-lock.json ]]; then
    linked=""
    if [[ -L node_modules ]]; then linked="$(readlink node_modules)"; fi
    npm ci --no-audit --no-fund >/dev/null
    if [[ -n "$linked" && ! -L node_modules ]]; then
      rm -rf "$linked" && mv node_modules "$linked" && ln -s "$linked" node_modules
    fi
  fi
  npm run build >/dev/null
)

echo "Starting analysis worker…"
uv run python -m matchvision.product.worker >"$RUN_DIR/worker.log" 2>&1 &
WORKER_PID=$!
echo "$WORKER_PID" >"$RUN_DIR/worker.pid"
echo "Starting local API…"
uv run uvicorn matchvision.product.api:app --host 127.0.0.1 --port 8765 >"$RUN_DIR/api.log" 2>&1 &
API_PID=$!
echo "$API_PID" >"$RUN_DIR/api.pid"

for _ in {1..40}; do
  if ! kill -0 "$WORKER_PID" 2>/dev/null || ! kill -0 "$API_PID" 2>/dev/null; then
    echo "MatchVision startup failed. Check data/product/run/api.log and worker.log." >&2
    ./stop_matchvision.sh >/dev/null || true
    exit 1
  fi
  if curl -fsS --max-time 1 http://127.0.0.1:8765/api/health >/dev/null 2>&1; then
    echo "MatchVision AI is ready: http://127.0.0.1:8765"
    echo "Stop it with: ./stop_matchvision.sh"
    exit 0
  fi
  sleep 0.5
done
echo "MatchVision startup timed out. Check data/product/run/api.log and worker.log." >&2
./stop_matchvision.sh >/dev/null || true
exit 1
