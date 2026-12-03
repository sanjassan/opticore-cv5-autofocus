"""ONNX 模型常駐 daemon — Unix socket JSON RPC。"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import threading
import time

DEFAULT_SOCK = os.environ.get(
    "CV5_MODEL_DAEMON_SOCK",
    os.path.join(os.environ.get("TMPDIR", "/tmp"), "cv5_model_daemon.sock"),
)

_SESSION = None
_LOADED_PATH = None
_PROVIDER = None
_LOCK = threading.Lock()


def _send(sock: socket.socket, obj: dict) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(data)) + data)


def _recv(sock: socket.socket) -> dict:
    hdr = _read_exact(sock, 4)
    if not hdr:
        raise ConnectionError("daemon closed")
    n = struct.unpack("!I", hdr)[0]
    payload = _read_exact(sock, n)
    return json.loads(payload.decode("utf-8"))


def _read_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf


def _load_session(onnx_path: str, providers=None):
    global _SESSION, _LOADED_PATH, _PROVIDER
    from align.detection.onnx import _load_onnx_session, _onnx_providers_resolve
    with _LOCK:
        if _SESSION is not None and _LOADED_PATH == onnx_path:
            return _SESSION
        sess = _load_onnx_session(onnx_path, providers or _onnx_providers_resolve())
        _SESSION = sess
        _LOADED_PATH = onnx_path
        eps = sess.get_providers()
        _PROVIDER = eps[0] if eps else "?"
        return sess


def _unload_session():
    global _SESSION, _LOADED_PATH, _PROVIDER
    with _LOCK:
        _SESSION = None
        _LOADED_PATH = None
        _PROVIDER = None
    try:
        from align.detection.onnx import _ONNX_CACHE
        _ONNX_CACHE.clear()
    except Exception:
        pass


def _handle(req: dict) -> dict:
    cmd = req.get("cmd", "")
    if cmd.startswith("motor"):
        from align.motor.daemon import motor_handle
        motor_resp = motor_handle(req)
        if motor_resp is not None:
            return motor_resp
    if cmd.startswith("camera"):
        from align.camera.daemon import camera_handle
        cam_resp = camera_handle(req)
        if cam_resp is not None:
            return cam_resp
    if cmd == "center_cal":
        from align.motor.center_cal import center_cal_get
        return {"ok": True, "center_cal": center_cal_get()}
    if cmd == "center_cal_probe":
        from align.motor.center_cal import run_center_cal_probe
        return run_center_cal_probe()
    if cmd == "center_cal_probe_legacy":
        from align.motor.center_cal import _run_center_cal_probe_legacy
        return _run_center_cal_probe_legacy()
    if cmd == "ping":
        from align.motor.daemon import motor_status
        from align.camera.daemon import camera_status
        from align.motor.center_cal import center_cal_get
        return {
            "ok": True,
            "pid": os.getpid(),
            "motor": motor_status(),
            "camera": camera_status(),
            "model_loaded": _SESSION is not None,
            "center_cal": center_cal_get(),
        }
    if cmd == "status":
        from align.motor.daemon import motor_status
        from align.camera.daemon import camera_status
        from align.motor.center_cal import center_cal_get
        return {
            "ok": True,
            "loaded": _SESSION is not None,
            "onnx_path": _LOADED_PATH,
            "provider": _PROVIDER,
            "motor": motor_status(),
            "camera": camera_status(),
            "center_cal": center_cal_get(),
        }
    if cmd == "load":
        path = req.get("onnx_path")
        if not path or not os.path.exists(path):
            return {"ok": False, "error": f"onnx not found: {path}"}
        t0 = time.perf_counter()
        sess = _load_session(path)
        ishape = sess.get_inputs()[0].shape
        return {
            "ok": True,
            "load_ms": (time.perf_counter() - t0) * 1000.0,
            "provider": _PROVIDER,
            "inputs": [i.name for i in sess.get_inputs()],
            "outputs": [o.name for o in sess.get_outputs()],
            "input_shape": list(ishape) if ishape is not None else None,
        }
    if cmd == "unload":
        _unload_session()
        return {"ok": True}
    if cmd == "infer":
        import numpy as np
        path = req.get("onnx_path") or _LOADED_PATH
        if not path:
            return {"ok": False, "error": "no model loaded"}
        sess = _load_session(path)
        in_name = req.get("input_name") or sess.get_inputs()[0].name
        shape = tuple(req.get("shape") or [])
        b64 = req.get("data_b64")
        if not shape or not b64:
            return {"ok": False, "error": "missing shape/data_b64"}
        arr = np.frombuffer(base64.b64decode(b64), dtype=np.float32).reshape(shape)
        t0 = time.perf_counter()
        out_names = req.get("output_names") or [o.name for o in sess.get_outputs()]
        outs = sess.run(out_names, {in_name: arr})
        result = {}
        for name, val in zip(out_names, outs):
            result[name] = {
                "shape": list(val.shape),
                "data_b64": base64.b64encode(val.astype(np.float32).tobytes()).decode("ascii"),
            }
        return {
            "ok": True,
            "infer_ms": (time.perf_counter() - t0) * 1000.0,
            "provider": _PROVIDER,
            "outputs": result,
        }
    return {"ok": False, "error": f"unknown cmd: {cmd}"}


def _client(sock_path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(float(os.environ.get("CV5_DAEMON_TIMEOUT", "30")))
    s.connect(sock_path)
    return s


def daemon_request(req: dict, sock_path: str | None = None) -> dict:
    sock_path = sock_path or DEFAULT_SOCK
    with _client(sock_path) as sock:
        _send(sock, req)
        return _recv(sock)


def daemon_available(sock_path: str | None = None) -> bool:
    sock_path = sock_path or DEFAULT_SOCK
    if not os.path.exists(sock_path):
        return False
    try:
        r = daemon_request({"cmd": "ping"}, sock_path)
        return bool(r.get("ok"))
    except Exception:
        return False


def serve_forever(sock_path: str | None = None):
    sock_path = sock_path or DEFAULT_SOCK
    if os.path.exists(sock_path):
        try:
            os.unlink(sock_path)
        except OSError:
            pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)
    os.chmod(sock_path, 0o666)
    print(f"[cv5_daemon] listening {sock_path} pid={os.getpid()}", flush=True)
    try:
        from align.logging import daemon_log
        daemon_log(f"[cv5_daemon] listening {sock_path} pid={os.getpid()}")
    except Exception:
        pass
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_serve_client, args=(conn,), daemon=True).start()


def _serve_client(conn: socket.socket):
    try:
        with conn:
            while True:
                req = _recv(conn)
                if not req:
                    break
                resp = _handle(req)
                _send(conn, resp)
                if req.get("cmd") == "shutdown":
                    break
    except Exception as e:
        try:
            _send(conn, {"ok": False, "error": str(e)})
        except Exception:
            pass


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)
    from align.logging import combined_daemon_log, daemon_session_start
    daemon_session_start(
        pid=os.getpid(),
        extra=f"sock={DEFAULT_SOCK} cwd={os.getcwd()}",
    )
    from align.startup import bootstrap_workflow
    bootstrap_workflow(preload_model=False)
    if os.environ.get("CV5_MOTOR_DAEMON", "1").strip().lower() not in {"0", "false", "no", "off"}:
        try:
            from align.motor.daemon import motor_connect
            st = motor_connect()
            port = st.get("motor_port") or "?"
            combined_daemon_log(f"[cv5_daemon] motor connected ({port})")
        except Exception as e:
            combined_daemon_log(f"[cv5_daemon] motor connect failed: {e}")
    try:
        from align.camera.daemon import camera_scan
        cam = camera_scan()
        combined_daemon_log(
            f"[cv5_daemon] camera scan {cam.get('count', 0)} device(s) "
            f"({cam.get('ms', 0):.0f}ms)",
        )
    except Exception as e:
        combined_daemon_log(f"[cv5_daemon] camera scan failed: {e}")
    try:
        from align.motor.center_cal import start_center_cal_probe_background
        start_center_cal_probe_background(log=combined_daemon_log)
        combined_daemon_log("[cv5_daemon] center_cal probe scheduled (background)")
    except Exception as e:
        combined_daemon_log(f"[cv5_daemon] center_cal schedule failed: {e}")
    serve_forever()


if __name__ == "__main__":
    main()
