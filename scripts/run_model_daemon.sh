#!/usr/bin/env bash
# Start CV5 hardware daemon (ONNX model + motor serial, persistent).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${ROOT}/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="${CONDA_PY:-$HOME/anaconda3/envs/rfdetrv41121/bin/python}"
fi

export CV5_PRELOAD_MODEL="${CV5_PRELOAD_MODEL:-0}"
export CV5_MOTOR_DAEMON="${CV5_MOTOR_DAEMON:-1}"
exec "$PY" -m align.detection.model_daemon
