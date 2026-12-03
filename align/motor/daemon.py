"""Motor board — held by CV5 hardware daemon (exclusive serial)."""

from __future__ import annotations

import os
import threading

_MOTOR = None
_MOTOR_LOCK = threading.Lock()
_EVENT_QUEUE: list = []
_EVENT_LOCK = threading.Lock()

ALLOWED_METHODS = frozenset({
    "forward", "reverse", "stop", "stop_all",
    "speed", "set_speed", "step", "ramp_step", "run_for",
    "set_mode", "get_control_mode", "set_limits",
    "light", "light_toggle", "mpu_on", "mpu_off", "mpu_status",
    "status", "init", "_ensure_mpu_stream_on",
})


def motor_connected() -> bool:
    return _MOTOR is not None


def motor_status() -> dict:
    if _MOTOR is None:
        return {"connected": False}
    return {
        "connected": True,
        "motor_port": getattr(_MOTOR, "motor_port", None),
        "mpu_port": getattr(_MOTOR, "mpu_port", None),
        "mpu_hw_error": bool(getattr(_MOTOR, "mpu_hw_error", False)),
        "mpu_hw_error_msg": getattr(_MOTOR, "mpu_hw_error_msg", "") or "",
        "control_mode": _safe_mode(),
    }


def _safe_mode() -> str:
    try:
        return _MOTOR.get_control_mode() if _MOTOR else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def _on_daemon_event(event):
    with _EVENT_LOCK:
        _EVENT_QUEUE.append(event)
        if len(_EVENT_QUEUE) > 500:
            del _EVENT_QUEUE[:250]


def motor_connect() -> dict:
    global _MOTOR
    with _MOTOR_LOCK:
        if _MOTOR is not None:
            return {"ok": True, **motor_status()}
        from mega_controller import MegaController, MotorControllerError
        port = os.environ.get("CV5_MOTOR_PORT", "auto")
        baud = int(os.environ.get("CV5_MOTOR_BAUD", "115200"))
        try:
            mc = MegaController(port, baud)
            mc.connect()
            mc.add_event_callback(_on_daemon_event)
            _MOTOR = mc
            st = motor_status()
            return {"ok": True, **st}
        except Exception as e:
            raise MotorControllerError(str(e)) from e


def motor_disconnect():
    global _MOTOR
    with _MOTOR_LOCK:
        if _MOTOR is None:
            return
        try:
            _MOTOR.disconnect()
        except Exception:
            pass
        _MOTOR = None


def motor_handle(req: dict) -> dict:
    cmd = req.get("cmd", "")
    if cmd == "motor_status":
        return {"ok": True, **motor_status()}
    if cmd == "motor_connect":
        try:
            return motor_connect()
        except Exception as e:
            return {"ok": False, "error": str(e)}
    if cmd == "motor_events":
        n = int(req.get("max") or 32)
        with _EVENT_LOCK:
            events = _EVENT_QUEUE[:n]
            del _EVENT_QUEUE[:n]
        return {"ok": True, "events": events}
    if cmd == "motor_invoke":
        method = req.get("method")
        if method not in ALLOWED_METHODS:
            return {"ok": False, "error": f"forbidden method: {method}"}
        if _MOTOR is None:
            return {"ok": False, "error": "motor not connected"}
        args = req.get("args") or []
        kwargs = req.get("kwargs") or {}
        try:
            with _MOTOR_LOCK:
                fn = getattr(_MOTOR, method)
                result = fn(*args, **kwargs)
            return {"ok": True, "result": result, "state": motor_status()}
        except Exception as e:
            return {"ok": False, "error": str(e)}
    return None
