"""Parallel startup tasks: camera scan, model-daemon ping, weight check."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from align.logging import det_log


def _task_camera_scan() -> dict:
    t0 = time.perf_counter()
    try:
        from align.detection.model_client import use_model_daemon
        from align.detection.model_daemon import daemon_available, daemon_request
        if use_model_daemon() and daemon_available():
            resp = daemon_request({"cmd": "camera_list"})
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.get("ok"):
                lst = resp.get("list") or []
                return {
                    "ok": True,
                    "ms": ms,
                    "count": len(lst),
                    "list": lst,
                    "from_daemon": True,
                }
        from camera_core import scan_cameras
        cams = scan_cameras()
        ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": True, "ms": ms, "count": len(cams), "list": cams}
    except Exception as e:
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000.0, "error": str(e), "list": []}


def _task_daemon_ping() -> dict:
    t0 = time.perf_counter()
    try:
        from align.detection.model_client import use_model_daemon
        from align.detection.model_daemon import daemon_available, daemon_request
        if not use_model_daemon():
            return {"ok": True, "ms": 0.0, "status": "disabled"}
        if not daemon_available():
            return {
                "ok": False,
                "ms": (time.perf_counter() - t0) * 1000.0,
                "error": "daemon socket not found",
            }
        resp = daemon_request({"cmd": "ping"})
        ms = (time.perf_counter() - t0) * 1000.0
        motor = resp.get("motor") or {}
        cal = resp.get("center_cal") or {}
        if cal.get("ok"):
            from align.motor.center_cal import apply_center_cal_dict
            apply_center_cal_dict(cal)
        x_tag = "OK" if cal.get("x_measured") else ("FAIL" if cal.get("ok") else "?")
        y_tag = "OK" if cal.get("y_measured") else ("FAIL" if cal.get("ok") else "?")
        return {
            "ok": bool(resp.get("ok")),
            "ms": ms,
            "pid": resp.get("pid"),
            "motor_connected": bool(motor.get("connected")),
            "motor_port": motor.get("motor_port"),
            "center_cal_ok": bool(cal.get("ok")),
            "pps_x": cal.get("pps_x"),
            "pps_y": cal.get("pps_y"),
            "center_cal_x": x_tag,
            "center_cal_y": y_tag,
            "center_cal_partial": cal.get("partial"),
            "error": resp.get("error"),
        }
    except Exception as e:
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000.0, "error": str(e)}


def _task_weights_check() -> dict:
    t0 = time.perf_counter()
    try:
        from align.detection.verify import check_model_weights
        r = dict(check_model_weights(import_ort=True))
        r["ms"] = (time.perf_counter() - t0) * 1000.0
        return r
    except Exception as e:
        return {"ok": False, "ms": (time.perf_counter() - t0) * 1000.0, "error": str(e)}


class StartupCoordinator:
    """Run independent I/O startup checks in a small thread pool."""

    def __init__(self, *, max_workers: int = 3):
        self.max_workers = max_workers
        self.results: dict = {}
        self.total_ms: float = 0.0

    def run(self) -> dict:
        t0 = time.perf_counter()
        tasks = {
            "camera": _task_camera_scan,
            "daemon": _task_daemon_ping,
            "weights": _task_weights_check,
        }
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(fn): name for name, fn in tasks.items()}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    self.results[name] = fut.result()
                except Exception as e:
                    self.results[name] = {"ok": False, "error": str(e)}
        self.total_ms = (time.perf_counter() - t0) * 1000.0
        self._log_results()
        return self.results

    def _log_results(self):
        cam = self.results.get("camera", {})
        daemon = self.results.get("daemon", {})
        weights = self.results.get("weights", {})
        det_log(
            f"STARTUP parallel total={self.total_ms:.0f}ms "
            f"camera={cam.get('count', '?')} ({cam.get('ms', 0):.0f}ms"
            f"{' daemon' if cam.get('from_daemon') else ''}) "
            f"daemon={'OK' if daemon.get('ok') else 'FAIL'} ({daemon.get('ms', 0):.0f}ms) "
            f"motor={'OK' if daemon.get('motor_connected') else 'off'} "
            f"weights={'OK' if weights.get('ok') else 'FAIL'} ({weights.get('ms', 0):.0f}ms)"
        )
        if not cam.get("ok"):
            det_log(f"STARTUP camera_scan error={cam.get('error')}")
        if not daemon.get("ok") and daemon.get("status") != "disabled":
            det_log(f"STARTUP daemon_ping error={daemon.get('error')}")
        if not weights.get("ok"):
            det_log(f"STARTUP weights_check error={weights.get('error')}")
        if daemon.get("center_cal_ok"):
            det_log(f"STARTUP center_cal pps_x={daemon.get('pps_x')} "
                    f"pps_y={daemon.get('pps_y')} "
                    f"X={daemon.get('center_cal_x', '?')} Y={daemon.get('center_cal_y', '?')}")
        else:
            try:
                from align.motor.center_cal import center_cal_apply_to_settings
                center_cal_apply_to_settings()
            except Exception:
                pass
        print(
            f"[startup] parallel checks {self.total_ms:.0f}ms — "
            f"cam={cam.get('count', '?')} "
            f"daemon={'off' if daemon.get('status') == 'disabled' else ('OK' if daemon.get('ok') else 'FAIL')} "
            f"motor={'OK' if daemon.get('motor_connected') else '—'} "
            f"weights={'OK' if weights.get('ok') else 'FAIL'}",
            flush=True,
        )


def run_startup_parallel() -> dict:
    """Convenience entry: run all parallel startup tasks and return results."""
    return StartupCoordinator().run()
