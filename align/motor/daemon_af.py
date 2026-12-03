"""Daemon 內建 AF：探針前確保 Z 對焦（無 UI 時也能跑 center_cal）。"""

from __future__ import annotations

import time

from align.config import SETTINGS

# 與 ui/app.py Sync Z 相同
_SYNC_Z_RATIO = 120.0 / 21.0
# Arduino SPD 用 int 解析；>32767 會溢位成 ERR SPD TOO LOW
_SYNC_Z_MAX_SPEED_US = 30000


def run_daemon_autofocus(*, log=print, max_seconds: float | None = None) -> dict:
    """用既有 AutofocusController + daemon 馬達/相機跑一輪 AF。"""
    from align.motor.daemon import motor_connected, _MOTOR
    from align.camera.daemon import camera_grab_frame
    from camera_core import compute_focus_score
    from autofocus_controller import (
        AutofocusController, AutofocusState, apply_af_profile,
    )

    if not motor_connected() or _MOTOR is None:
        return {"ok": False, "error": "motor not connected"}

    max_seconds = float(max_seconds or SETTINGS.get("center_probe_af_max_s", 90.0))
    apply_af_profile()
    af = AutofocusController(motor_ctrl=_MOTOR)

    def _sync_move(run_s: float, speed_us: int, forward: bool) -> None:
        mc = _MOTOR
        v3_speed = min(
            _SYNC_Z_MAX_SPEED_US,
            int(round(int(speed_us) * _SYNC_Z_RATIO)),
        )
        mc.set_speed("V2", int(speed_us))
        mc.set_speed("V3", v3_speed)
        if forward:
            mc.forward("V2")
            mc.forward("V3")
        else:
            mc.reverse("V2")
            mc.reverse("V3")
        remain = max(0.0, float(run_s))
        while remain > 0:
            abort = getattr(af, "_motor_abort", None)
            if abort is not None and abort.is_set():
                break
            sl = min(0.02, remain)
            time.sleep(sl)
            remain -= sl
        try:
            mc.stop("V2")
        except Exception:
            pass
        try:
            mc.stop("V3")
        except Exception:
            pass

    af.sync_move_fn = _sync_move
    af.start()
    log("[center_cal] daemon AF start (SyncZ V2+V3)")

    t0 = time.time()
    last_score = 0.0
    while time.time() - t0 < max_seconds:
        if af.state == AutofocusState.DONE:
            break
        if af.state == AutofocusState.IDLE and not af.enabled:
            break
        grab = camera_grab_frame(0)
        if not grab.get("ok") or grab.get("frame") is None:
            time.sleep(0.12)
            continue
        last_score = float(compute_focus_score(grab["frame"]))
        af.update(last_score)
        time.sleep(0.04)

    ok = af.state == AutofocusState.DONE
    if af.enabled and not ok:
        af.stop()

    lap_var = None
    focus_score = None
    grab = camera_grab_frame(0)
    if grab.get("ok") and grab.get("frame") is not None:
        try:
            from align.motor.center_cal import _frame_focus_score, _phase_roi_lap_var
            lap_var = _phase_roi_lap_var(grab["frame"])
            focus_score = _frame_focus_score(grab["frame"])
        except Exception:
            lap_var = None
            focus_score = None

    log(f"[center_cal] daemon AF {'OK' if ok else 'end'} "
        f"state={af.state} score={last_score:.0f} lap_var={lap_var} focus={focus_score}")
    return {
        "ok": ok,
        "state": str(af.state),
        "score": last_score,
        "lap_var": lap_var,
        "focus_score": focus_score,
        "elapsed_s": round(time.time() - t0, 1),
    }


def ensure_focus_before_probe(grab_fn, log=print) -> dict | None:
    """若 ROI lap_var 不足，先在 daemon 跑 AF；已清晰則跳過。"""
    if not SETTINGS.get("center_probe_af_before_cal", True):
        return None
        from align.motor.shift_measure import select_shift_patch_rect, texture_precheck_passes

        grab = grab_fn()
        if grab.get("ok") and grab.get("frame") is not None:
            frame = grab["frame"]
            fs = _frame_focus_score(frame)
            _, tex, meta = select_shift_patch_rect(frame)
            ok, reason = texture_precheck_passes(meta, focus_score=fs)
            if ok:
                log(f"[center_cal] prefocus skip AF ({reason} focus={fs:.0f})")
                return {"ok": True, "skipped": True, "lap_var": meta.get("lap_var"),
                        "texture_score": tex, "focus_score": fs}
            min_focus = float(SETTINGS.get("center_probe_min_focus_score", 80.0))
            if fs is not None and fs >= min_focus:
                log(f"[center_cal] prefocus skip AF (focus={fs:.0f} texture={tex:.0f})")
                return {"ok": True, "skipped": True, "lap_var": meta.get("lap_var"),
                        "texture_score": tex, "focus_score": fs}
    return run_daemon_autofocus(log=log)
