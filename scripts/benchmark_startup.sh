#!/usr/bin/env bash
# 比較啟動階段耗時(不開 Tk 視窗)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${1:-python}"
bench() {
  local label="$1"
  local env="$2"
  echo "=== $label ==="
  env $env "$PY" - <<'PY'
import time, os
os.environ["USE_REAL_MOTOR"] = "0"
t0 = time.perf_counter()
from align.startup import bootstrap_workflow
from align.detection.verify import _preload_mode
mode = _preload_mode()
bootstrap_workflow(preload_model=(mode != "none"))
print(f"mode={mode} bootstrap={time.perf_counter()-t0:.3f}s")
PY
}

bench "weights (預設)" "CV5_PRELOAD_MODEL=weights"
bench "none" "CV5_PRELOAD_MODEL=0"
bench "session (載入不推論)" "CV5_PRELOAD_MODEL=session CV5_PRELOAD_INFER=0"
bench "full (載入+試推論)" "CV5_PRELOAD_MODEL=full CV5_PRELOAD_INFER=1"
