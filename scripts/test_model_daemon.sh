#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
[ -x "$PY" ] || PY="${CONDA_PY:-$HOME/anaconda3/envs/rfdetrv41121/bin/python}"

echo "=== daemon ping/load test ==="
"$PY" - <<'PY'
import os, time, sys
sys.path.insert(0, ".")
from align.config import SETTINGS
from align.detection.model_daemon import daemon_available, daemon_request, DEFAULT_SOCK

print("sock:", DEFAULT_SOCK, "exists:", os.path.exists(DEFAULT_SOCK))
if not daemon_available():
    print("daemon not running — start: ./scripts/run_model_daemon.sh")
    raise SystemExit(1)

print("ping:", daemon_request({"cmd": "ping"}))
onnx = SETTINGS.get("onnx_path")
if not onnx:
    from align.startup import bootstrap_workflow
    bootstrap_workflow(preload_model=False)
    onnx = SETTINGS.get("onnx_path")
t0 = time.perf_counter()
r = daemon_request({"cmd": "load", "onnx_path": onnx})
print(f"load ({time.perf_counter()-t0:.2f}s):", {k: r.get(k) for k in ("ok", "provider", "load_ms", "error")})
print("status:", daemon_request({"cmd": "status"}))
PY

echo "=== UI with daemon (weights only) ==="
CV5_MODEL_DAEMON=1 CV5_PRELOAD_MODEL=weights "$PY" - <<'PY'
import time, os
os.environ["USE_REAL_MOTOR"] = "0"
from align.startup import bootstrap_workflow
from align.detection.model_client import use_model_daemon, daemon_available
from align.detection.onnx import _load_onnx_session
from align.config import SETTINGS

print("daemon:", use_model_daemon(), daemon_available())
t0 = time.perf_counter()
bootstrap_workflow(preload_model=True)
print(f"bootstrap {time.perf_counter()-t0:.3f}s")
t1 = time.perf_counter()
sess = _load_onnx_session(SETTINGS["onnx_path"])
print(f"session via daemon {time.perf_counter()-t1:.3f}s provider={sess.get_providers()}")
PY
