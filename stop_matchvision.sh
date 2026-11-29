#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$PROJECT_DIR/data/product/run"
for service in api worker; do
  PID_FILE="$RUN_DIR/$service.pid"
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
      kill "$PID" 2>/dev/null || true
      for _ in {1..40}; do
        if ! kill -0 "$PID" 2>/dev/null || [[ "$(ps -o state= -p "$PID" | tr -d ' ')" == Z* ]]; then
          break
        fi
        sleep 0.25
      done
      if kill -0 "$PID" 2>/dev/null && [[ "$(ps -o state= -p "$PID" | tr -d ' ')" != Z* ]]; then
        echo "MatchVision $service did not exit within 10 seconds. Check the service log." >&2
        exit 1
      fi
      echo "Stopped MatchVision $service (PID $PID)"
    fi
    rm -f "$PID_FILE"
  fi
done
