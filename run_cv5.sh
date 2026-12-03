#!/usr/bin/env bash
# CV5 啟動腳本 — 優先 .venv,其次 conda rfdetrv41121 直連 Python(免 activate)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# 預設: 啟動前只檢查權重,不試推論;模型在 UI 出現後背景載入
export CV5_PRELOAD_MODEL="${CV5_PRELOAD_MODEL:-weights}"
export CV5_PRELOAD_INFER="${CV5_PRELOAD_INFER:-0}"

# daemon 在跑時自動連線(模型 + 馬達常駐)
SOCK="${CV5_MODEL_DAEMON_SOCK:-/tmp/cv5_model_daemon.sock}"
if [ -z "${CV5_MODEL_DAEMON:-}" ] && [ -S "$SOCK" ]; then
  export CV5_MODEL_DAEMON=1
  export CV5_MOTOR_DAEMON=1
fi

if [ -x "$ROOT/.venv/bin/python" ]; then
  exec "$ROOT/.venv/bin/python" main.py "$@"
fi

CONDA_PY="${CONDA_PY:-$HOME/anaconda3/envs/rfdetrv41121/bin/python}"
if [ -x "$CONDA_PY" ]; then
  exec "$CONDA_PY" main.py "$@"
fi

# fallback: 舊版 conda activate
if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck source=/dev/null
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
  conda activate rfdetrv41121
fi
exec python main.py "$@"
