"""Motor client — proxy MegaController via CV5 hardware daemon."""

from __future__ import annotations

import os
import threading
import time

from align.detection.model_daemon import DEFAULT_SOCK, daemon_available, daemon_request


def use_motor_daemon() -> bool:
    if os.environ.get("CV5_MOTOR_DAEMON", "").strip() in {"1", "true", "yes"}:
        return True
    return os.environ.get("CV5_MODEL_DAEMON", "").strip() in {"1", "true", "yes"}


class DaemonMotorProxy:
    """MegaController-compatible proxy; serial owned by daemon."""

    def __init__(self, meta: dict):
        self.motor_port = meta.get("motor_port")
        self.mpu_port = meta.get("mpu_port")
        self.port = self.motor_port
        self.mpu_hw_error = bool(meta.get("mpu_hw_error", False))
        self.mpu_hw_error_msg = meta.get("mpu_hw_error_msg") or ""
        self._callbacks: list = []
        self._poll_active = False

    def _apply_state(self, st: dict | None):
        if not st:
            return
        self.motor_port = st.get("motor_port", self.motor_port)
        self.mpu_port = st.get("mpu_port", self.mpu_port)
        self.port = self.motor_port
        self.mpu_hw_error = bool(st.get("mpu_hw_error", self.mpu_hw_error))
        self.mpu_hw_error_msg = st.get("mpu_hw_error_msg") or self.mpu_hw_error_msg

    def _invoke(self, method: str, *args, **kwargs):
        resp = daemon_request({
            "cmd": "motor_invoke",
            "method": method,
            "args": list(args),
            "kwargs": kwargs,
        })
        if not resp.get("ok"):
            from mega_controller import MotorControllerError
            raise MotorControllerError(resp.get("error") or f"motor {method} failed")
        self._apply_state(resp.get("state"))
        return resp.get("result")

    def connect(self):
        resp = daemon_request({"cmd": "motor_status"})
        if not resp.get("connected"):
            resp = daemon_request({"cmd": "motor_connect"})
        if not resp.get("ok"):
            from mega_controller import MotorControllerError
            raise MotorControllerError(resp.get("error") or "motor daemon not connected")
        self._apply_state(resp)
        return self

    def disconnect(self):
        pass

    def close(self):
        pass

    def add_event_callback(self, callback):
        self._callbacks.append(callback)
        if not self._poll_active:
            self._poll_active = True
            threading.Thread(target=self._event_poll_loop, daemon=True, name="motor-ev").start()

    def remove_event_callback(self, callback):
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def _event_poll_loop(self):
        while self._poll_active and self._callbacks:
            try:
                if not daemon_available():
                    time.sleep(0.2)
                    continue
                resp = daemon_request({"cmd": "motor_events", "max": 32})
                for ev in resp.get("events") or []:
                    for cb in list(self._callbacks):
                        try:
                            cb(ev)
                        except Exception:
                            pass
            except Exception:
                time.sleep(0.1)
            else:
                time.sleep(0.02)

    def get_control_mode(self) -> str:
        return self._invoke("get_control_mode") or "UNKNOWN"

    def forward(self, axis):
        return self._invoke("forward", axis)

    def reverse(self, axis):
        return self._invoke("reverse", axis)

    def stop(self, axis):
        return self._invoke("stop", axis)

    def stop_all(self):
        return self._invoke("stop_all")

    def speed(self, axis, value):
        return self._invoke("speed", axis, value)

    def set_speed(self, axis, value):
        return self._invoke("set_speed", axis, value)

    def step(self, axis, steps, forward=True):
        return self._invoke("step", axis, steps, forward=forward)

    def ramp_step(self, axis, steps, target_delay_us, ramp_steps=0,
                  start_delay_us=None, forward=True):
        return self._invoke(
            "ramp_step", axis, steps, target_delay_us,
            ramp_steps=ramp_steps, start_delay_us=start_delay_us, forward=forward)

    def run_for(self, axis, seconds, delay_us=None, forward=True):
        return self._invoke("run_for", axis, seconds, delay_us=delay_us, forward=forward)

    def set_mode(self, mode: str):
        return self._invoke("set_mode", mode)

    def set_limits(self, enabled: bool):
        return self._invoke("set_limits", enabled)

    def light(self, color: str):
        return self._invoke("light", color)

    def light_toggle(self, color: str):
        return self._invoke("light_toggle", color)

    def mpu_on(self):
        return self._invoke("mpu_on")

    def mpu_off(self):
        return self._invoke("mpu_off")

    def mpu_status(self):
        return self._invoke("mpu_status")

    def status(self):
        return self._invoke("status")

    def init(self):
        return self._invoke("init")

    def _ensure_mpu_stream_on(self):
        return self._invoke("_ensure_mpu_stream_on")


def connect_via_daemon() -> DaemonMotorProxy | None:
    if not use_motor_daemon() or not daemon_available():
        return None
    resp = daemon_request({"cmd": "motor_status"})
    if not resp.get("connected"):
        resp = daemon_request({"cmd": "motor_connect"})
    if not resp.get("ok") and not resp.get("connected"):
        return None
    proxy = DaemonMotorProxy(resp)
    return proxy
