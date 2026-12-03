"""Camera list — cached by CV5 hardware daemon at startup."""

from __future__ import annotations

import time

_CAMERA_LIST: list = []
_SCAN_MS: float = 0.0
_SCAN_AT: float = 0.0
_MIN_GRAB_WIDTH = 1280
_GRAB_RETRIES = 2


def camera_status() -> dict:
    return {
        "scanned": bool(_CAMERA_LIST) or _SCAN_AT > 0,
        "count": len(_CAMERA_LIST),
        "scan_ms": _SCAN_MS,
        "scan_at": _SCAN_AT,
    }


def camera_scan() -> dict:
    global _CAMERA_LIST, _SCAN_MS, _SCAN_AT
    t0 = time.perf_counter()
    try:
        from camera_core import scan_cameras
        _CAMERA_LIST = scan_cameras()
        _SCAN_MS = (time.perf_counter() - t0) * 1000.0
        _SCAN_AT = time.time()
        return {
            "ok": True,
            "ms": _SCAN_MS,
            "count": len(_CAMERA_LIST),
            "list": _CAMERA_LIST,
        }
    except Exception as e:
        _SCAN_MS = (time.perf_counter() - t0) * 1000.0
        return {"ok": False, "ms": _SCAN_MS, "error": str(e), "list": []}


def camera_grab_frame(index: int = 0, *, min_width: int = _MIN_GRAB_WIDTH) -> dict:
    """短暫開啟相機取一幀(供 daemon 探針用)；協商 FHD 並驗證解析度。"""
    last_err = "unknown"
    for attempt in range(_GRAB_RETRIES + 1):
        try:
            from camera_core import (
                _try_open, _negotiate_capture_size,
                CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
            )
            if not _CAMERA_LIST and not _SCAN_AT:
                camera_scan()
            src = index
            if _CAMERA_LIST and 0 <= index < len(_CAMERA_LIST):
                src = _CAMERA_LIST[index][0]
            cap = _try_open(src, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
            if cap is None or not cap.isOpened():
                last_err = f"cannot open camera {src}"
                continue
            try:
                got_w, got_h = _negotiate_capture_size(cap, CAMERA_WIDTH, CAMERA_HEIGHT)
                for _ in range(4):
                    cap.read()
                ok, frame = cap.read()
                if not ok or frame is None:
                    last_err = "read failed"
                    continue
                fh, fw = frame.shape[:2]
                if fw < min_width:
                    last_err = (f"resolution too low {fw}x{fh} "
                                f"(need >={min_width}, attempt {attempt + 1})")
                    continue
                return {
                    "ok": True,
                    "frame": frame,
                    "width": fw,
                    "height": fh,
                    "negotiated": [got_w, got_h],
                }
            finally:
                cap.release()
        except Exception as e:
            last_err = str(e)
    return {"ok": False, "error": last_err}


def camera_handle(req: dict) -> dict | None:
    cmd = req.get("cmd", "")
    if cmd == "camera_status":
        return {"ok": True, **camera_status()}
    if cmd == "camera_list":
        if not _CAMERA_LIST and not _SCAN_AT:
            camera_scan()
        return {
            "ok": True,
            "list": _CAMERA_LIST,
            "count": len(_CAMERA_LIST),
            **camera_status(),
        }
    if cmd == "camera_scan":
        return camera_scan()
    if cmd == "camera_grab":
        idx = int(req.get("index", 0))
        r = camera_grab_frame(idx)
        if not r.get("ok"):
            return r
        import base64
        frame = r["frame"]
        return {
            "ok": True,
            "shape": list(frame.shape),
            "width": r.get("width"),
            "height": r.get("height"),
            "data_b64": base64.b64encode(frame.tobytes()).decode("ascii"),
        }
    return None
