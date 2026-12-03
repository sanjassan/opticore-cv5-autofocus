"""ONNX daemon 客戶端 — CV5_MODEL_DAEMON=1 時由 UI 連線常駐模型。"""

from __future__ import annotations

import base64
import os

from align.detection.model_daemon import DEFAULT_SOCK, daemon_available, daemon_request


def use_model_daemon() -> bool:
    return os.environ.get("CV5_MODEL_DAEMON", "").strip() in {"1", "true", "yes"}


class DaemonOnnxSession:
    """Proxy InferenceSession; run() 透過 daemon 執行。"""

    def __init__(self, onnx_path: str, meta: dict):
        self._onnx_path = onnx_path
        self._meta = meta
        self._active_provider = meta.get("provider", "?")
        self._inputs = meta.get("inputs") or ["images"]
        self._outputs = meta.get("outputs") or ["dets", "labels"]

    def get_providers(self):
        return [self._active_provider]

    def get_inputs(self):
        class _In:
            def __init__(self, name, shape):
                self.name = name
                self.shape = shape
        shape = self._meta.get("input_shape")
        return [_In(self._inputs[0], shape)]

    def get_outputs(self):
        class _Out:
            def __init__(self, name):
                self.name = name
        return [_Out(n) for n in self._outputs]

    def run(self, output_names, input_feed):
        import numpy as np
        in_name = next(iter(input_feed))
        arr = input_feed[in_name]
        resp = daemon_request({
            "cmd": "infer",
            "onnx_path": self._onnx_path,
            "input_name": in_name,
            "output_names": list(output_names),
            "shape": list(arr.shape),
            "data_b64": base64.b64encode(
                np.ascontiguousarray(arr, dtype=np.float32).tobytes()
            ).decode("ascii"),
        })
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "daemon infer failed")
        outs = []
        for name in output_names:
            o = resp["outputs"][name]
            outs.append(np.frombuffer(
                base64.b64decode(o["data_b64"]), dtype=np.float32
            ).reshape(tuple(o["shape"])))
        self._active_provider = resp.get("provider", self._active_provider)
        return outs


def load_via_daemon(onnx_path: str) -> DaemonOnnxSession | None:
    if not use_model_daemon():
        return None
    if not daemon_available():
        return None
    resp = daemon_request({"cmd": "load", "onnx_path": onnx_path})
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "daemon load failed")
    meta = {
        "provider": resp.get("provider"),
        "inputs": resp.get("inputs"),
        "outputs": resp.get("outputs"),
        "input_shape": resp.get("input_shape"),
    }
    return DaemonOnnxSession(onnx_path, meta)


def unload_via_daemon():
    if not use_model_daemon() or not daemon_available():
        return
    try:
        daemon_request({"cmd": "unload"})
    except Exception:
        pass
