"""馬達置中 pps 探針 — daemon 啟動時執行,UI 讀快取。"""

from __future__ import annotations

import json
import os
import re
import threading
import time

import numpy as np

from align.config import SETTINGS
from align.logging import daemon_log, det_log as _det_log
from align.detection.helpers import _unpack_overlay
from align.detection.tracking import AnchorIoUTracker
from align.view_coords import (
    ProbeAnchorLock, bbox_clip_sides_roi, deskew_view_context, geom_offset_from_point,
    geom_offset_in_view,
)
from align.roi import crop_center_roi

try:
    from camera_core import OUTPUT_DIR
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "captures")

_CAL_PATH = os.path.join(OUTPUT_DIR, "center_cal.json")
_ATTEMPT_PATH = os.path.join(OUTPUT_DIR, "center_cal_attempt.json")
_HISTORY_PATH = os.path.join(OUTPUT_DIR, "center_cal_history.jsonl")
_CENTER_CAL: dict = {}
_CENTER_CAL_LOCK = threading.Lock()
_PROBE_RUNNING = False
_PROBE_PROGRESS: dict = {"running": False, "step": 0, "total": 0, "label": "", "detail": {}}
_PPS_MIN_DELTA_PX = 2.0
_MATCH_IOU_MIN = 0.12
_PATCH_HALF = 96


class PhaseRoiLock:
    """純影像探針：以 ROI 中心紋理 patch 追蹤位移，不依賴 ONNX 檢測框。"""

    def __init__(self, frame):
        crop, x0, y0 = crop_center_roi(frame)
        ch, cw = crop.shape[:2]
        self.frozen_stable_full = (float(x0) + cw * 0.5, float(y0) + ch * 0.5)
        self.clip_sides: set[str] = set()
        self.ox = 0.0
        self.oy = 0.0


def center_cal_probe_progress() -> dict:
    with _CENTER_CAL_LOCK:
        return dict(_PROBE_PROGRESS)


def center_cal_get() -> dict:
    with _CENTER_CAL_LOCK:
        out = dict(_CENTER_CAL)
        if _PROBE_PROGRESS.get("running"):
            out["probe_progress"] = dict(_PROBE_PROGRESS)
        return out


def apply_center_cal_dict(cal: dict) -> None:
    """僅套用本次有量測到的軸；partial cal 不寫入未量測軸的 sign/pps。"""
    if not cal.get("ok"):
        return
    if cal.get("x_measured") and cal.get("pps_x") is not None:
        SETTINGS["center_pps_x"] = float(cal["pps_x"])
    else:
        SETTINGS.pop("center_pps_x", None)
    if cal.get("y_measured") and cal.get("pps_y") is not None:
        SETTINGS["center_pps_y"] = float(cal["pps_y"])
    else:
        SETTINGS.pop("center_pps_y", None)
    if cal.get("x_measured") and cal.get("sign_x") is not None:
        SETTINGS["center_sign_x"] = int(cal["sign_x"])
    else:
        SETTINGS.pop("center_sign_x", None)
    if cal.get("y_measured") and cal.get("sign_y") is not None:
        SETTINGS["center_sign_y"] = int(cal["sign_y"])
    else:
        SETTINGS.pop("center_sign_y", None)


def center_cal_apply_to_settings() -> None:
    apply_center_cal_dict(center_cal_get())


def _load_cal_file() -> None:
    global _CENTER_CAL
    try:
        if os.path.isfile(_CAL_PATH):
            with open(_CAL_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                with _CENTER_CAL_LOCK:
                    _CENTER_CAL = data
    except Exception:
        pass


def _save_cal(data: dict) -> None:
    global _CENTER_CAL
    with _CENTER_CAL_LOCK:
        _CENTER_CAL = dict(data)
    try:
        os.makedirs(os.path.dirname(_CAL_PATH), exist_ok=True)
        with open(_CAL_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _save_attempt(data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_ATTEMPT_PATH), exist_ok=True)
        with open(_ATTEMPT_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _append_history(data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_HISTORY_PATH), exist_ok=True)
        with open(_HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    except Exception:
        pass


_load_cal_file()


def _deskew_ctx_from_parts(frame, parts):
    if parts is None or frame is None:
        return None
    rot = parts[6] if len(parts) > 6 else None
    ang = None
    if rot is not None:
        ang = rot[0] if isinstance(rot, (tuple, list)) else rot
    if ang is None:
        return None
    return deskew_view_context(frame, ang)


def _clip_sides_from_label(label: str) -> set[str]:
    m = re.search(r"\[clip-([LRTB]+)\]", str(label or ""))
    return set(m.group(1)) if m else set()


def _anchor_classes() -> set[str]:
    try:
        import models_config as mc
        return set(mc.ANCHOR_CLASSES)
    except ImportError:
        return {"nmos", "dienumber"}


def _freeze_lock_refs(lock: ProbeAnchorLock, bbox_full) -> None:
    """探針全程用初始框追蹤,中途不更新 ref。"""
    lock.frozen_ref_bbox_roi = tuple(lock.ref_bbox_roi)
    lock.frozen_stable_full = lock.stable_point_full(bbox_full)
    lock.frozen_area = max(
        0.0,
        (lock.frozen_ref_bbox_roi[2] - lock.frozen_ref_bbox_roi[0])
        * (lock.frozen_ref_bbox_roi[3] - lock.frozen_ref_bbox_roi[1]),
    )


def _bbox_full_from_roi(bb_roi, roi_x0: float, roi_y0: float):
    rx1, ry1, rx2, ry2 = bb_roi
    return (rx1 + roi_x0, ry1 + roi_y0, rx2 + roi_x0, ry2 + roi_y0)


def _match_locked_bbox(aln, frame, lock: ProbeAnchorLock):
    """IoU 追蹤同一 anchor；失敗時用穩定點距離 fallback。"""
    aln._onnx_match(frame)
    boxes = getattr(aln, "_last_boxes_roi", None) or []
    x0, y0 = getattr(aln, "_last_roi_offset", (0, 0))
    anchors = _anchor_classes()
    frozen = getattr(lock, "frozen_ref_bbox_roi", lock.ref_bbox_roi)
    min_area = max(8000.0, getattr(lock, "frozen_area", 0.0) * 0.35)
    stable0 = getattr(lock, "frozen_stable_full", None)

    best_iou = None
    best_dist = None
    for (label, _cid, x1, y1, x2, y2, _conf) in boxes:
        if label not in anchors:
            continue
        bb = (float(x1), float(y1), float(x2), float(y2))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area < min_area:
            continue
        iou = AnchorIoUTracker._iou(bb, frozen)
        if best_iou is None or iou > best_iou[0] or (iou == best_iou[0] and area > best_iou[1]):
            best_iou = (iou, area, bb)
        if stable0 is not None:
            bb_full = _bbox_full_from_roi(bb, x0, y0)
            sp = lock.stable_point_full(bb_full)
            dist = (sp[0] - stable0[0]) ** 2 + (sp[1] - stable0[1]) ** 2
            if best_dist is None or dist < best_dist[0]:
                best_dist = (dist, area, bb)

    pick = None
    if best_iou is not None and best_iou[0] >= _MATCH_IOU_MIN:
        pick = best_iou[2]
    elif best_dist is not None:
        pick = best_dist[2]
    if pick is None:
        return None
    return _bbox_full_from_roi(pick, x0, y0)


def _stable_offset(frame, lock: ProbeAnchorLock, bbox_full, ctx):
    if bbox_full is None:
        return None, None
    return lock.offset_in_view(bbox_full, frame, ctx)


def _image_delta_for_probe(axis: str, gdx0, gdy0, gdx1, gdy1) -> float:
    """axis_swap 時 V4↔影像 Y、V5↔影像 X；pps 須對應 auto_center 的 gdx/gdy。"""
    dgx = float(gdx1) - float(gdx0)
    dgy = float(gdy1) - float(gdy0)
    swap = bool(SETTINGS.get("axis_swap"))
    if axis == "X":
        return dgy if swap else dgx
    return dgx if swap else dgy


def _phase_offset(frame_a, frame_b, lock: ProbeAnchorLock, ctx):
    """偵測失敗時用相位相關量測穩定點位移。"""
    try:
        import cv2
    except ImportError:
        return None, None
    if frame_a is None or frame_b is None:
        return None, None
    sx, sy = getattr(lock, "frozen_stable_full", (None, None))
    if sx is None:
        return None, None
    h, w = frame_a.shape[:2]
    x0 = int(max(0, min(w - 1, sx - _PATCH_HALF)))
    y0 = int(max(0, min(h - 1, sy - _PATCH_HALF)))
    x1 = int(min(w, sx + _PATCH_HALF))
    y1 = int(min(h, sy + _PATCH_HALF))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None, None
    g0 = cv2.cvtColor(frame_a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(frame_b[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if g0.shape != g1.shape:
        return None, None
    try:
        (shift_x, shift_y), _ = cv2.phaseCorrelate(g0, g1)
    except cv2.error:
        return None, None
    px = sx + shift_x
    py = sy + shift_y
    from align.view_coords import geom_offset_from_point
    return geom_offset_from_point(px, py, frame_b, ctx)


def _measure_offset(aln, hold, lock, ctx, baseline_frame, *, phase_only: bool = False):
    """phase_only：僅相位相關；否則優先 ONNX+鎖框，失敗則相位相關 fallback。"""
    frame = hold["frame"]
    if phase_only:
        if baseline_frame is not None:
            return _phase_offset(baseline_frame, frame, lock, ctx)
        return None, None
    bbox = _match_locked_bbox(aln, frame, lock)
    if bbox is not None:
        return _stable_offset(frame, lock, bbox, ctx)
    if baseline_frame is not None:
        gdx, gdy = _phase_offset(baseline_frame, frame, lock, ctx)
        if gdx is not None:
            return gdx, gdy
    return None, None


def _try_probe_axis_steps(aln, axis: str, steps: int) -> tuple[bool, str | None]:
    """走步並回傳是否成功（限位/逾時不拋例外）。"""
    steps = int(steps)
    if steps == 0:
        return True, None
    try:
        aln._step_axis(axis, abs(steps), forward=(steps > 0))
        return True, None
    except RuntimeError as e:
        err = str(e)
        if aln.jig and aln.jig.last_error:
            err = f"{axis} 移動失敗:{aln.jig.last_error}"
        return False, err


def _probe_axis_steps(aln, axis: str, steps: int) -> None:
    """探針走步：直接 _step_axis，不經 plan_move 背隙補償。"""
    ok, err = _try_probe_axis_steps(aln, axis, steps)
    if not ok:
        raise RuntimeError(err or f"{axis} move failed")


def _motor_axis_name(axis: str) -> str:
    if axis == "X":
        return "V4" if SETTINGS.get("axis_swap") else "V5"
    return "V5" if SETTINGS.get("axis_swap") else "V4"


def _probe_step_sizes(base: int) -> list[int]:
    mul = max(1, int(SETTINGS.get("center_probe_retry_mul", 2)))
    max_n = int(SETTINGS.get("center_probe_max_steps", 48))
    sizes: list[int] = []
    n = max(4, int(base))
    while n <= max_n:
        if n not in sizes:
            sizes.append(n)
        n *= mul
    if max_n not in sizes:
        sizes.append(max_n)
    return sizes


def _probe_precheck(frame, parts, ctx, log=print) -> tuple[str | None, list[str]]:
    """通過回 (None, warnings)；硬失敗回 (error, warnings)。"""
    warnings: list[str] = []
    if parts is None or parts[4] is None:
        return "no anchor detection for probe", warnings
    label = str(parts[3] or "")
    clip_tag = _clip_sides_from_label(label)
    if clip_tag:
        warnings.append(f"clip={''.join(sorted(clip_tag))} (stable anchor lock)")
    x1, y1, x2, y2 = parts[4]
    area = max(0.0, float(x2) - x1) * max(0.0, float(y2) - y1)
    min_area = float(SETTINGS.get("center_lock_min_area", 150000))
    min_for_clip = min_area * 0.55 if clip_tag else min_area * 0.85
    if area < min_for_clip:
        return f"anchor area {area:.0f} < {min_for_clip:.0f}", warnings
    gdx, gdy = geom_offset_in_view(parts[4], frame, ctx)
    crop, _, _ = crop_center_roi(frame)
    crh, crw = crop.shape[:2]
    if abs(gdx) > crw * 0.4 or abs(gdy) > crh * 0.4:
        return f"anchor off-center gdx={gdx:+.0f} gdy={gdy:+.0f} roi={crw}x{crh}", warnings
    fh, fw = frame.shape[:2]
    warn_txt = f" warn={';'.join(warnings)}" if warnings else ""
    log(f"[center_cal] precheck ok anchor={label.split(':')[-1].split('[')[0]} "
        f"area={area:.0f} frame={fw}x{fh} roi={crw}x{crh} gdx={gdx:+.1f} gdy={gdy:+.1f}"
        f"{warn_txt}")
    return None, warnings


def _phase_roi_lap_var(frame) -> float | None:
    """最佳 patch 的 texture_score（lap + 0.15×tenengrad）。"""
    if bool(SETTINGS.get("center_probe_adaptive_patch", True)):
        from align.motor.shift_measure import select_shift_patch_rect
        _, tex, _ = select_shift_patch_rect(frame)
        return float(tex) if tex >= 0 else None
    try:
        import cv2
    except ImportError:
        return None
    crop, _, _ = crop_center_roi(frame)
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    half = min(_PATCH_HALF, w // 4, h // 4)
    if half < 16:
        return None
    cx, cy = w // 2, h // 2
    patch = gray[cy - half:cy + half, cx - half:cx + half]
    if patch.shape[0] < 32 or patch.shape[1] < 32:
        return None
    return float(cv2.Laplacian(patch, cv2.CV_64F).var())


def _frame_focus_score(frame) -> float | None:
    """與 AF 相同的全畫面中心銳利度（compute_focus_score）。"""
    try:
        from camera_core import compute_focus_score
        return float(compute_focus_score(frame))
    except Exception:
        return None


def _acquire_precheck_frame(grab_fn, log=print) -> tuple[dict | None, float, float]:
    """多次取幀，挑 lap_var 最高者；並記錄最佳 focus_score。"""
    n = max(1, int(SETTINGS.get("center_probe_precheck_grabs", 10)))
    delay = float(SETTINGS.get("center_probe_precheck_grab_delay_s", 0.45))
    best_grab: dict | None = None
    best_lap = -1.0
    best_focus = -1.0
    for i in range(n):
        if i > 0 and delay > 0:
            time.sleep(delay)
        g = grab_fn()
        if not g.get("ok") or g.get("frame") is None:
            log(f"[center_cal] precheck grab {i + 1}/{n} FAIL "
                f"{g.get('error', 'no frame')}")
            continue
        lap = _phase_roi_lap_var(g["frame"])
        from align.motor.shift_measure import select_shift_patch_rect
        _, tex, tmeta = select_shift_patch_rect(g["frame"])
        fs = _frame_focus_score(g["frame"])
        lap_v = tmeta.get("lap_var")
        lap_s = f"{float(lap_v):.1f}" if lap_v is not None else "?"
        fs_s = f"{fs:.0f}" if fs is not None else "?"
        log(f"[center_cal] precheck grab {i + 1}/{n} lap_var={lap_s} "
            f"texture={tex:.0f} focus={fs_s}")
        score = float(tex) if tex is not None else -1.0
        if score > best_lap:
            best_lap = score
            best_grab = g
        if fs is not None and fs > best_focus:
            best_focus = fs
    return best_grab, best_lap, best_focus


def _phase_roi_precheck(frame, log=print) -> tuple[str | None, list[str]]:
    """純影像探針 precheck：畫面內須有足夠紋理供位移量測。"""
    warnings: list[str] = []
    from align.motor.shift_measure import select_shift_patch_rect, texture_precheck_passes

    rect, tex, meta = select_shift_patch_rect(frame)
    focus_score = _frame_focus_score(frame)
    lap_var = float(meta.get("lap_var") or 0.0)
    ten = float(meta.get("tenengrad") or 0.0)
    src = meta.get("source", "?")
    ok, reason = texture_precheck_passes(meta, focus_score=focus_score)
    if ok:
        warnings.append(f"mode=adaptive_patch {reason} src={src}")
        log(f"[center_cal] phase_roi precheck ok {reason} "
            f"lap_var={lap_var:.1f} tenengrad={ten:.0f} texture={tex:.0f} "
            f"src={src} patch={rect}")
        return None, warnings
    min_lap = float(SETTINGS.get("center_phase_min_lap_var", 8.0))
    min_tex = float(SETTINGS.get("center_probe_min_texture_score", 30.0))
    fs_part = f" focus_score={focus_score:.0f}" if focus_score is not None else ""
    return (
        f"ROI texture too weak lap_var={lap_var:.1f} texture={tex:.1f} "
        f"(need lap>{min_lap:.0f} or texture>{min_tex:.0f}){fs_part} "
        f"src={src} — 請用 UI 搖桿把 die 邊緣移進視野"
    ), warnings


def _probe_one_axis(
    *,
    aln,
    axis: str,
    hold: dict,
    lock: ProbeAnchorLock,
    ctx,
    baseline_frame,
    default_sign: int,
    step_sizes: list[int],
    settle: float,
    grab_fn,
    log=print,
    phase_only: bool = False,
) -> dict:
    """單軸探針：自動加大步數、翻轉方向，直到 |Δ|≥門檻。"""
    attempts: list[dict] = []
    for probe_n in step_sizes:
        for sign in (default_sign, -default_sign):
            steps = int(sign * probe_n)
            gdx0, gdy0 = _measure_offset(
                aln, hold, lock, ctx, baseline_frame, phase_only=phase_only)
            if gdx0 is None:
                attempts.append({"probe_n": probe_n, "sign": sign, "error": "baseline measure failed"})
                continue
            mode_tag = " phase_roi" if phase_only else ""
            log(f"[center_cal] {axis} probe{mode_tag} {_motor_axis_name(axis)} "
                f"steps={steps} (try n={probe_n})")
            _probe_axis_steps(aln, axis, steps)
            time.sleep(settle)
            g = grab_fn()
            if not g.get("ok"):
                _probe_axis_steps(aln, axis, -steps)
                attempts.append({"probe_n": probe_n, "sign": sign, "error": "camera grab failed"})
                continue
            hold["frame"] = g["frame"]
            gdx1, gdy1 = _measure_offset(
                aln, hold, lock, ctx, baseline_frame, phase_only=phase_only)
            _probe_axis_steps(aln, axis, -steps)
            time.sleep(settle * 0.6)
            g_back = grab_fn()
            if g_back.get("ok"):
                hold["frame"] = g_back["frame"]
            if gdx1 is None:
                attempts.append({"probe_n": probe_n, "sign": sign, "error": "post-move measure failed"})
                continue
            delta = _image_delta_for_probe(axis, gdx0, gdy0, gdx1, gdy1)
            img_ax = "gdy" if (axis == "X" and SETTINGS.get("axis_swap")) else (
                "gdx" if (axis == "Y" and SETTINGS.get("axis_swap")) else (
                    "gdx" if axis == "X" else "gdy"))
            att = {
                "probe_n": probe_n,
                "sign": sign,
                "delta_px": round(delta, 2),
                "image_axis": img_ax,
                "gdx": [round(gdx0, 2), round(gdx1, 2)],
                "gdy": [round(gdy0, 2), round(gdy1, 2)],
            }
            attempts.append(att)
            log(f"[center_cal] {axis} try n={probe_n} sign={sign:+d} "
                f"Δ{img_ax}={delta:+.1f}px motor={_motor_axis_name(axis)}")
            if abs(delta) >= _PPS_MIN_DELTA_PX:
                return {
                    "ok": True,
                    "pps": abs(delta) / probe_n,
                    "sign": sign,
                    "probe_n": probe_n,
                    "delta_px": abs(delta),
                    "image_axis": img_ax,
                    "gdx": att["gdx"],
                    "gdy": att["gdy"],
                    "attempts": attempts,
                }
    return {"ok": False, "attempts": attempts}


class _ProbeMotorState:
    """探針馬達狀態：換向時經 plan_move 補背隙。"""

    def __init__(self, aln):
        self.aln = aln
        self.last_dir = {"X": 0, "Y": 0}

    def move(self, dx: int, dy: int) -> None:
        from alignment import plan_move

        dx, dy = int(round(dx)), int(round(dy))
        if dx == 0 and dy == 0:
            return
        cmds, self.last_dir = plan_move(dx, dy, self.last_dir, self.aln.backlash)
        for axis, cmd_steps, forward in cmds:
            self.aln._step_axis(axis, cmd_steps, forward)

    def move_axis(self, axis: str, signed_steps: int) -> None:
        signed_steps = int(signed_steps)
        if signed_steps == 0:
            return
        if axis == "X":
            self.move(signed_steps, 0)
        else:
            self.move(0, signed_steps)


def _median_float(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def _aggregate_axis_trials(trials: list[dict], *, probe_n: int) -> dict:
    """三次試量：中位數 pps，剔除離群。"""
    good = [t for t in trials if t.get("pps") is not None and not t.get("rejected")]
    if len(good) < 2:
        return {"ok": False, "trials": trials, "error": "insufficient valid trials"}
    med = _median_float([float(t["pps"]) for t in good])
    kept: list[dict] = []
    for t in good:
        pps = float(t["pps"])
        if med > 0.05 and abs(pps - med) / med > 0.45:
            t = {**t, "rejected": True, "reject_reason": "outlier"}
        else:
            kept.append(t)
    if len(kept) < 2:
        kept = good[:]
    pps_vals = [float(t["pps"]) for t in kept]
    deltas = [float(t["delta_px"]) for t in kept]
    pps = _median_float(pps_vals)
    delta_med = _median_float([abs(d) for d in deltas])
    sign = 1 if _median_float(deltas) >= 0 else -1
    return {
        "ok": True,
        "pps": pps,
        "sign": sign,
        "probe_n": probe_n,
        "delta_px": delta_med,
        "trials": trials,
        "kept": len(kept),
        "pps_spread": round(max(pps_vals) - min(pps_vals), 3) if pps_vals else None,
    }


def _pps_sanity_check(
    pps_x: float,
    pps_y: float,
    prev_cal: dict,
    *,
    x_measured: bool = True,
    y_measured: bool = True,
) -> str | None:
    max_pps = float(SETTINGS.get("center_probe_max_pps", 5.0))
    if pps_x > max_pps or pps_y > max_pps:
        return f"pps exceeds max ({max_pps}): x={pps_x:.2f} y={pps_y:.2f}"
    ratio_max = float(SETTINGS.get("center_probe_pps_ratio_max", 3.0))
    checks = []
    if x_measured:
        checks.append(("pps_x", pps_x))
    if y_measured:
        checks.append(("pps_y", pps_y))
    if prev_cal.get("ok"):
        prev_x_ok = bool(prev_cal.get("x_measured"))
        prev_y_ok = bool(prev_cal.get("y_measured"))
        for key, val in checks:
            if key == "pps_x" and not prev_x_ok:
                continue
            if key == "pps_y" and not prev_y_ok:
                continue
            prev = prev_cal.get(key)
            if prev is None or float(prev) <= 0.05:
                continue
            prev_f = float(prev)
            if prev_f > max_pps:
                continue
            r = max(float(val) / prev_f, prev_f / float(val))
            if r > ratio_max:
                return f"{key} {r:.1f}x vs previous ({prev})"
    return None


def _probe_steps_for_axis(axis: str, probe_n_x: int) -> int:
    """Y 軸探針步數預設為 X 的 center_probe_steps_y_mul 倍。"""
    if axis != "Y":
        return int(probe_n_x)
    explicit = SETTINGS.get("center_probe_steps_y")
    if explicit is not None:
        return max(4, int(explicit))
    mul = float(SETTINGS.get("center_probe_steps_y_mul", 2.0))
    return max(int(probe_n_x) + 4, int(round(int(probe_n_x) * mul)))


def _probe_axis_order() -> tuple[str, str]:
    """backlash_fast 探針軸順序，預設先 Y 再 X（避免 X 長距離移動後 Y 量不到）。"""
    order = str(SETTINGS.get("center_probe_axis_order", "y_first")).lower()
    if order in ("y_first", "y", "yx", "y_then_x"):
        return "Y", "X"
    return "X", "Y"


def _probe_progress_reset(total: int) -> None:
    with _CENTER_CAL_LOCK:
        _PROBE_PROGRESS.clear()
        _PROBE_PROGRESS.update({
            "running": True, "step": 0, "total": int(total),
            "label": "starting", "detail": {}, "ts": time.time(),
        })


def _probe_progress_tick(log, step: int, total: int, label: str, **detail) -> None:
    detail = dict(detail)
    parts = " ".join(f"{k}={v}" for k, v in detail.items())
    msg = f"[center_cal] PROGRESS {step}/{total} {label}"
    if parts:
        msg += f" | {parts}"
    log(msg)
    with _CENTER_CAL_LOCK:
        _PROBE_PROGRESS.update({
            "running": True, "step": int(step), "total": int(total),
            "label": str(label), "detail": detail, "ts": time.time(),
        })


def _probe_progress_done(log, ok: bool, error: str | None = None) -> None:
    label = "done" if ok else "failed"
    with _CENTER_CAL_LOCK:
        total = int(_PROBE_PROGRESS.get("total") or 0)
        step = int(_PROBE_PROGRESS.get("step") or 0)
        if ok and total:
            step = total
        _PROBE_PROGRESS.update({
            "running": False, "step": step, "total": total,
            "label": label, "ok": bool(ok),
            "error": error, "ts": time.time(),
        })
    if ok:
        log(f"[center_cal] PROGRESS {step}/{total} done")
    else:
        log(f"[center_cal] PROGRESS {step}/{total} failed"
            + (f" | {error}" if error else ""))


def _texture_retry_hint(result: dict) -> tuple[str, str]:
    """依 lap_var / focus 判斷重試原因與建議。"""
    bl = result.get("best_lap")
    bf = result.get("best_focus_score")
    lap = float(bl) if bl is not None and float(bl) >= 0 else None
    focus = float(bf) if bf is not None and float(bf) >= 0 else None
    min_lap = float(SETTINGS.get("center_phase_min_lap_var", 20.0))
    min_focus = float(SETTINGS.get("center_probe_min_focus_score", 80.0))

    parts = []
    if lap is not None:
        parts.append(f"lap_var≈{lap:.0f}")
    if focus is not None:
        parts.append(f"focus≈{focus:.0f}")
    metric = " ".join(parts) if parts else "畫質不足"

    if focus is not None and focus >= min_focus and (lap is None or lap < min_lap):
        tex = result.get("best_texture_score")
        tex_s = f" texture≈{float(tex):.0f}" if tex is not None else ""
        return (
            f"紋理不足 {metric}{tex_s}（focus 已夠，需 lap>{min_lap:.0f} 或 texture>{float(SETTINGS.get('center_probe_min_texture_score', 30)):.0f}）",
            "請用 UI 搖桿 J/K/I/L 把 die 或邊緣移進視野",
        )
    if focus is not None and focus < min_focus:
        return (
            f"失焦 {metric}（需 focus>{min_focus:.0f} 且 lap>{min_lap:.0f}）",
            "請開 run_cv5.sh 按 Start autofocus",
        )
    return (
        f"畫面不適合探針 {metric}（需 lap>{min_lap:.0f}）",
        "請 AF 後用搖桿把有圖案區域移進黃框",
    )


def _is_focus_precheck_error(err: str | None) -> bool:
    if not err:
        return False
    e = err.lower()
    return "texture too flat" in e or "lap_var" in e or "best_lap_var" in e


def _is_limit_probe_error(err: str | None) -> bool:
    if not err:
        return False
    e = err.lower()
    return "限位" in e or "limit" in e


def _seat_axis_with_limit_fallback(
    aln, axis: str, preload: int, log,
) -> int:
    """斜角預壓單軸：優先 +preload；撞限位則改 -preload。"""
    preload = int(preload)
    if preload == 0:
        return 0
    ok, err = _try_probe_axis_steps(aln, axis, preload)
    if ok:
        return preload
    alt = -preload
    log(f"[center_cal] diagonal seat {axis}{preload:+d} failed ({err}) → try {alt:+d}")
    ok2, err2 = _try_probe_axis_steps(aln, axis, alt)
    if ok2:
        log(f"[center_cal] diagonal seat {axis} used {alt:+d} (away from limit)")
        return alt
    raise RuntimeError(
        f"{axis} diagonal seat failed both ±{abs(preload)}: {err}; {err2} "
        f"— 請用 UI 將平台移離限位後重試")


def _diagonal_seat_raw(aln, preload_x: int, preload_y: int,
                       settle: float, grab_fn, hold: dict, log) -> None:
    """斜角預壓（原始步進，撞限位自動反向）。"""
    sx = _seat_axis_with_limit_fallback(aln, "X", preload_x, log) if preload_x else 0
    sy = _seat_axis_with_limit_fallback(aln, "Y", preload_y, log) if preload_y else 0
    log(f"[center_cal] diagonal seat raw X{sx:+d} Y{sy:+d}")
    time.sleep(settle)
    g = grab_fn()
    if g.get("ok"):
        hold["frame"] = g["frame"]


def _eat_backlash_raw(aln, axis: str, sign: int, takeup_n: int, log) -> int:
    """單向吃背隙：朝探測方向走 raw 步（不走 plan_move）。"""
    bl = int(aln.backlash.get(axis, 0) or 0)
    eat = int(max(takeup_n, bl + max(4, takeup_n // 2)))
    steps = int(sign * eat)
    log(f"[center_cal] {axis} raw backlash takeup {steps} (bl={bl}) motor={_motor_axis_name(axis)}")
    _probe_axis_steps(aln, axis, steps)
    return eat


def _probe_one_axis_unidir_multi(
    *,
    aln,
    axis: str,
    sign: int,
    hold: dict,
    probe_n: int,
    takeup_n: int,
    repeats: int,
    settle: float,
    grab_fn,
    log,
    progress: tuple | None = None,
) -> dict:
    """單向累積探針：吃背隙後連續 N 段等步，多演算法量每段 ROI 位移。"""
    from align.motor.shift_measure import measure_roi_shift

    img_ax = "gdy" if (axis == "X" and SETTINGS.get("axis_swap")) else (
        "gdx" if (axis == "Y" and SETTINGS.get("axis_swap")) else (
            "gdx" if axis == "X" else "gdy"))
    max_seg = SETTINGS.get("center_probe_max_seg_jump_px")
    max_jump = float(max_seg if max_seg is not None else max(probe_n * 2.8, 12.0))
    motor_name = _motor_axis_name(axis)
    trials: list[dict] = []

    if progress is not None:
        base_step, total, tick = progress
        tick(log, base_step, total, f"{axis}_takeup",
             motor=_motor_axis_name(axis), steps=sign * max(takeup_n, int(aln.backlash.get(axis, 0) or 0)))

    eaten = _eat_backlash_raw(aln, axis, sign, takeup_n, log)
    time.sleep(settle * 1.15)
    g0 = grab_fn()
    if not g0.get("ok"):
        return {"ok": False, "trials": trials, "error": "grab after takeup"}
    hold["frame"] = g0["frame"]
    prev_frame = g0["frame"].copy()

    for seg_i in range(repeats):
        seg_no = seg_i + 1
        if progress is not None:
            base_step, total, tick = progress
            tick(log, base_step + seg_no, total, f"{axis}_seg",
                 seg=f"{seg_no}/{repeats}", motor=motor_name, steps=sign * probe_n)
        log(f"[center_cal] {axis} seg {seg_no}/{repeats} raw {sign * probe_n:+d} motor={motor_name}")
        _probe_axis_steps(aln, axis, sign * probe_n)
        time.sleep(settle)
        g1 = grab_fn()
        if not g1.get("ok"):
            trials.append({"segment": seg_no, "error": "grab after move"})
            continue
        hold["frame"] = g1["frame"]
        cur_frame = g1["frame"]

        fused, method_details = measure_roi_shift(
            prev_frame, cur_frame, axis=axis,
            patch_rect=hold.get("shift_patch_rect"),
        )
        if fused is None:
            trials.append({"segment": seg_no, "error": "all shift methods failed",
                           "methods": method_details})
            prev_frame = cur_frame.copy()
            continue

        delta = fused.axis_delta(axis)
        cross_dx, cross_dy = fused.dx, fused.dy
        if abs(delta) < _PPS_MIN_DELTA_PX and max(abs(cross_dx), abs(cross_dy)) >= _PPS_MIN_DELTA_PX:
            log(f"[center_cal] {axis} seg {seg_no} WARN expected Δ{img_ax}≈0 "
                f"but shift dx={cross_dx:+.1f} dy={cross_dy:+.1f} — check axis_swap / motor coupling")
        rejected = False
        reject_reason = None
        if abs(delta) < _PPS_MIN_DELTA_PX:
            rejected = True
            reject_reason = f"delta {delta:+.1f}px < {_PPS_MIN_DELTA_PX}"
        elif abs(delta) > max_jump:
            rejected = True
            reject_reason = f"jump {delta:+.1f}px > {max_jump:.0f}"

        pps = abs(delta) / probe_n if probe_n else None
        att = {
            "segment": seg_no,
            "probe_n": probe_n,
            "delta_px": round(delta, 2),
            "pps": round(pps, 4) if pps is not None else None,
            "image_axis": img_ax,
            "shift_method": fused.method,
            "shift_response": round(fused.response, 3),
            "shift_dx": round(fused.dx, 2),
            "shift_dy": round(fused.dy, 2),
            "methods": method_details,
            "rejected": rejected,
            "reject_reason": reject_reason,
        }
        trials.append(att)
        pps_txt = f"{pps:.3f}" if pps is not None else "?"
        log(f"[center_cal] {axis} seg {seg_no} Δ{img_ax}={delta:+.1f}px pps={pps_txt} "
            f"fuse={fused.method} resp={fused.response:.2f}"
            f"{' REJECT' if rejected else ''}")
        for md in method_details:
            log(f"[center_cal]   {md.get('method')}: Δ{img_ax}={md.get('axis_delta', 0):+.1f} "
                f"resp={md.get('response', 0):.2f}{'*' if md.get('in_fusion') else ''}")
        prev_frame = cur_frame.copy()

    res = _aggregate_axis_trials(trials, probe_n=probe_n)
    if res.get("ok"):
        res["takeup_eaten"] = eaten
        res["shift_method"] = _pick_dominant_method(trials)
    return res


def _axis_probe_max_motion(trials: list[dict]) -> float:
    best = 0.0
    for t in trials:
        d = t.get("delta_px")
        if d is not None:
            best = max(best, abs(float(d)))
    return best


def _probe_one_axis_unidir_auto_sign(
    *,
    aln,
    axis: str,
    sign: int,
    hold: dict,
    probe_n: int,
    takeup_n: int,
    repeats: int,
    settle: float,
    grab_fn,
    log,
    progress: tuple | None = None,
) -> dict:
    """單向探針；若該 sign 幾乎無位移，自動反向重試一次。"""
    auto_flip = bool(SETTINGS.get("center_probe_auto_flip_sign", True))

    def _run(s: int, prog: tuple | None) -> dict:
        res = _probe_one_axis_unidir_multi(
            aln=aln, axis=axis, sign=s, hold=hold,
            probe_n=probe_n, takeup_n=takeup_n, repeats=repeats,
            settle=settle, grab_fn=grab_fn, log=log, progress=prog,
        )
        res["sign"] = s
        return res

    res = _run(sign, progress)
    if res.get("ok"):
        return res
    if not auto_flip:
        return res
    if _axis_probe_max_motion(res.get("trials") or []) >= _PPS_MIN_DELTA_PX:
        return res

    alt = -int(sign)
    log(f"[center_cal] {axis} sign={sign:+d} no image motion → retry sign={alt:+d}")
    retry_n = probe_n
    if axis == "Y":
        retry_n = int(min(96, max(probe_n + 20, int(probe_n * 1.5))))
        log(f"[center_cal] {axis} retry probe_n={retry_n} (sign-flip boost)")
    res2 = _probe_one_axis_unidir_multi(
        aln=aln, axis=axis, sign=alt, hold=hold,
        probe_n=retry_n, takeup_n=takeup_n, repeats=repeats,
        settle=settle, grab_fn=grab_fn, log=log, progress=None,
    )
    res2["sign"] = alt
    res2["sign_flipped"] = True
    res2["first_sign_trial"] = res
    if res2.get("ok"):
        return res2
    if _axis_probe_max_motion(res2.get("trials") or []) > _axis_probe_max_motion(res.get("trials") or []):
        return res2
    return res


def _pick_dominant_method(trials: list[dict]) -> str | None:
    good = [t for t in trials if t.get("shift_method") and not t.get("rejected")]
    if not good:
        return None
    from collections import Counter
    parts: list[str] = []
    for t in good:
        parts.extend(str(t["shift_method"]).split("+"))
    if not parts:
        return None
    return Counter(parts).most_common(1)[0][0]


def _probe_one_axis_backlash_fast(
    *,
    motor: _ProbeMotorState,
    axis: str,
    sign: int,
    hold: dict,
    lock,
    ctx,
    probe_n: int,
    takeup_n: int,
    repeats: int,
    settle: float,
    settle_ret: float,
    grab_fn,
    log,
) -> dict:
    """單軸快速背隙探針：每輪 takeup→走步→量測→退回，至少 repeats 次取中位數。"""
    max_jump = float(SETTINGS.get("center_probe_max_jump_px", 45.0))
    img_ax = "gdy" if (axis == "X" and SETTINGS.get("axis_swap")) else (
        "gdx" if (axis == "Y" and SETTINGS.get("axis_swap")) else (
            "gdx" if axis == "X" else "gdy"))
    trials: list[dict] = []
    motor_name = _motor_axis_name(axis)

    for trial_i in range(repeats):
        trial_no = trial_i + 1
        log(f"[center_cal] {axis} trial {trial_no}/{repeats} takeup={sign * takeup_n:+d} "
            f"probe={sign * probe_n:+d} motor={motor_name}")
        motor.move_axis(axis, sign * takeup_n)
        time.sleep(settle * 0.65)
        g0 = grab_fn()
        if not g0.get("ok"):
            motor.move_axis(axis, -sign * takeup_n)
            trials.append({"trial": trial_no, "error": "grab before probe"})
            continue
        local_base = g0["frame"].copy()

        motor.move_axis(axis, sign * probe_n)
        time.sleep(settle)
        g1 = grab_fn()
        if not g1.get("ok"):
            motor.move_axis(axis, -sign * (takeup_n + probe_n))
            time.sleep(settle_ret)
            trials.append({"trial": trial_no, "error": "grab after probe"})
            continue
        hold["frame"] = g1["frame"]

        gdx0, gdy0 = _phase_offset(local_base, local_base, lock, ctx)
        gdx1, gdy1 = _phase_offset(local_base, g1["frame"], lock, ctx)
        if gdx0 is None or gdx1 is None:
            motor.move_axis(axis, -sign * (takeup_n + probe_n))
            time.sleep(settle_ret)
            trials.append({"trial": trial_no, "error": "phase measure failed"})
            continue

        delta = _image_delta_for_probe(axis, gdx0, gdy0, gdx1, gdy1)
        rejected = False
        reject_reason = None
        if abs(delta) < _PPS_MIN_DELTA_PX:
            rejected = True
            reject_reason = f"delta {delta:+.1f}px < {_PPS_MIN_DELTA_PX}"
        elif abs(delta) > max_jump:
            rejected = True
            reject_reason = f"jump {delta:+.1f}px > {max_jump:.0f}"

        motor.move_axis(axis, -sign * (takeup_n + probe_n))
        time.sleep(settle_ret)
        g_back = grab_fn()
        if g_back.get("ok"):
            hold["frame"] = g_back["frame"]

        pps = abs(delta) / probe_n if probe_n else None
        att = {
            "trial": trial_no,
            "takeup": sign * takeup_n,
            "probe_n": probe_n,
            "delta_px": round(delta, 2),
            "pps": round(pps, 4) if pps is not None else None,
            "image_axis": img_ax,
            "rejected": rejected,
            "reject_reason": reject_reason,
            "gdx": [round(gdx0, 2), round(gdx1, 2)],
            "gdy": [round(gdy0, 2), round(gdy1, 2)],
        }
        trials.append(att)
        pps_txt = f"{pps:.3f}" if pps is not None else "?"
        log(f"[center_cal] {axis} trial {trial_no} Δ{img_ax}={delta:+.1f}px "
            f"pps={pps_txt}{' REJECT' if rejected else ''}")

    return _aggregate_axis_trials(trials, probe_n=probe_n)


def _build_cal_axis_summary(result: dict) -> dict:
    """每軸校正狀態（馬達軸、影像軸、是否本次量測）。"""
    swap = bool(result.get("axis_swap"))

    def _motor(axis: str) -> str:
        return "V4" if axis == "X" else "V5"

    def _image_axis(axis: str) -> str:
        if swap:
            return "gdy" if axis == "X" else "gdx"
        return "gdx" if axis == "X" else "gdy"

    summary: dict = {}
    for axis in ("X", "Y"):
        ax_l = axis.lower()
        measured = bool(result.get(f"{ax_l}_measured"))
        probe = result.get(f"{ax_l}_probe") or {}
        entry = {
            "ok": measured,
            "motor": _motor(axis),
            "image_axis": _image_axis(axis),
            "pps": result.get(f"pps_{ax_l}"),
            "sign": result.get(f"sign_{ax_l}"),
            "source": "probe" if measured else "previous",
        }
        if not measured:
            entry["error"] = probe.get("error") or "not measured"
        summary[axis] = entry
    return summary


def _cal_overall_summary_text(x_ok: bool, y_ok: bool) -> str:
    if x_ok and y_ok:
        return "雙軸校正完成"
    if x_ok:
        return "部分校正：X 成功、Y 失敗"
    if y_ok:
        return "部分校正：Y 成功、X 失敗"
    return "雙軸皆未校正"


def _log_cal_axis_summary(result: dict, log) -> None:
    summary = result.get("cal_axis_summary") or _build_cal_axis_summary(result)
    for axis in ("X", "Y"):
        e = summary[axis]
        tag = "OK" if e.get("ok") else "FAIL"
        src = "本次量測" if e.get("source") == "probe" else "沿用舊值"
        sign = e.get("sign")
        sign_txt = f"{int(sign):+d}" if sign is not None else "?"
        pps = e.get("pps")
        pps_txt = f"{float(pps):.3f}" if pps is not None else "?"
        err = e.get("error")
        err_txt = f" — {err}" if err and not e.get("ok") else ""
        log(f"[center_cal] AXIS {axis}({e['motor']}→{e['image_axis']}): {tag} "
            f"pps={pps_txt} sign={sign_txt} ({src}){err_txt}")
    log(f"[center_cal] SUMMARY {_cal_overall_summary_text(bool(result.get('x_measured')),
                                                         bool(result.get('y_measured')))}")


def _finalize_probe_result(
    *,
    result: dict,
    prev_cal: dict,
    t0: float,
    fw0: int,
    fh0: int,
    log,
) -> dict:
    ok = bool(result.get("ok"))
    partial = bool(SETTINGS.get("center_probe_allow_partial", True))
    x_ok = bool(result.get("x_measured"))
    y_ok = bool(result.get("y_measured"))
    if ok and partial and x_ok != y_ok:
        result = {**result, "partial": True,
                  "warning": f"partial cal X={x_ok} Y={y_ok}"}
    elif not ok and partial and (x_ok or y_ok):
        if x_ok and y_ok:
            result = {**result, "ok": True, "partial": False}
        else:
            result = {**result, "ok": True, "partial": True,
                        "error": None,
                        "warning": f"partial cal X={x_ok} Y={y_ok}"}
        ok = True
    result = {**result, "cal_axis_summary": _build_cal_axis_summary(result)}
    _save_attempt(result)
    _append_history({**result, "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
    mode = result.get("probe_mode", "?")
    if ok:
        sanity = _pps_sanity_check(
            float(result["pps_x"]), float(result["pps_y"]), prev_cal,
            x_measured=bool(result.get("x_measured")),
            y_measured=bool(result.get("y_measured")),
        )
        if sanity:
            result = {**result, "ok": False, "error": f"sanity: {sanity}",
                      "sanity_error": sanity}
            ok = False
    if ok:
        _save_cal(result)
        center_cal_apply_to_settings()
        x_ok = bool(result.get("x_measured"))
        y_ok = bool(result.get("y_measured"))
        _log_cal_axis_summary(result, log)
        log(f"[center_cal] OK mode={mode} pps_x={result['pps_x']:.3f} pps_y={result['pps_y']:.3f} "
            f"frame={fw0}x{fh0} Xn={result.get('probe_steps')} Yn={result.get('probe_steps_y')} "
            f"X={'OK' if x_ok else 'FAIL'} Y={'OK' if y_ok else 'FAIL'} "
            f"partial={result.get('partial', False)} "
            f"({result.get('probe_ms', round((time.time() - t0) * 1000.0, 1)):.0f}ms)")
        _det_log(f"CENTER_CAL ok mode={mode} X={'OK' if x_ok else 'FAIL'} Y={'OK' if y_ok else 'FAIL'} "
                 f"pps=({result['pps_x']},{result['pps_y']}) "
                 f"steps=({result.get('probe_steps')},{result.get('probe_steps_y')}) "
                 f"frame={fw0}x{fh0} swap={result['axis_swap']} "
                 f"summary={_cal_overall_summary_text(x_ok, y_ok)}")
    else:
        _log_cal_axis_summary(result, log)
        log(f"[center_cal] FAILED {result.get('error')} — keeping previous cal "
            f"(see {os.path.basename(_ATTEMPT_PATH)} & _daemon_logs/daemon_latest.log)")
        _det_log(f"CENTER_CAL fail {result.get('error')} frame={fw0}x{fh0} "
                 f"mode={mode} lock={result.get('anchor_lock')}")
    result["probe_ms"] = round((time.time() - t0) * 1000.0, 1)
    return result


def run_center_cal_probe_backlash_fast(*, log=print) -> dict:
    """背隙感知快速探針：單向累積 + 多演算法 ROI 位移 + 中位數融合。"""
    global _PROBE_RUNNING

    def _log(msg):
        log(msg)
        daemon_log(msg)

    with _CENTER_CAL_LOCK:
        if _PROBE_RUNNING:
            return {"ok": False, "error": "probe already running", **center_cal_get()}
        _PROBE_RUNNING = True
    t0 = time.time()
    prev_cal = center_cal_get()
    result = {"ok": False, "error": "unknown"}
    try:
        from align.motor.daemon import motor_connected
        if not motor_connected():
            return {"ok": False, "error": "motor not connected"}

        from align.camera.daemon import camera_grab_frame
        from align.motor.daemon import _MOTOR
        import calibrate_xy as cal
        from align.aligner import Aligner

        probe_n = int(SETTINGS.get("center_probe_steps", 20))
        probe_n_y = _probe_steps_for_axis("Y", probe_n)
        takeup_n = int(SETTINGS.get("center_probe_takeup_steps", 8))
        preload = int(SETTINGS.get("center_probe_preload_steps", 16))
        repeats = max(2, int(SETTINGS.get("center_probe_backlash_repeats", 3)))
        shift_methods = SETTINGS.get("center_probe_shift_methods")
        settle = float(SETTINGS.get("center_probe_settle_fast_s", 0.16))
        prog_total = 2 + 2 * (1 + repeats) + 1
        _probe_progress_reset(prog_total)

        def _grab():
            return camera_grab_frame(0)

        from align.motor.daemon_af import ensure_focus_before_probe
        from align.motor.shift_measure import select_shift_patch_rect
        ensure_focus_before_probe(_grab, log=_log)

        grab, best_lap, best_focus = _acquire_precheck_frame(_grab, log=_log)
        if not grab or grab.get("frame") is None:
            err = grab.get("error") if grab else "no camera frame for precheck"
            _probe_progress_tick(_log, 1, prog_total, "precheck_fail", error=err)
            _probe_progress_done(_log, False, err)
            return {"ok": False, "error": err, "probe_mode": "backlash_fast"}

        frame0 = grab["frame"]
        fw0, fh0 = frame0.shape[1], frame0.shape[0]
        hold = {"frame": frame0}

        jig = cal.MotorJig(_MOTOR, dry_run=False)
        jig.speed_us = int(SETTINGS.get("center_motor_speed_us", 11000))
        aln = Aligner(jig, lambda: hold["frame"], {}, {}, log=_log)

        phase_err, phase_warn = _phase_roi_precheck(hold["frame"], log=_log)
        if phase_err:
            n_grabs = int(SETTINGS.get("center_probe_precheck_grabs", 10))
            extra = []
            if best_lap >= 0:
                extra.append(f"texture={best_lap:.0f}")
            _, _, tmeta = select_shift_patch_rect(grab["frame"])
            if tmeta.get("lap_var") is not None:
                extra.append(f"lap_var={float(tmeta['lap_var']):.1f}")
            if best_focus >= 0:
                extra.append(f"focus={best_focus:.0f}")
            if extra:
                phase_err = f"{phase_err} (best of {n_grabs} grabs: {', '.join(extra)})"
            _probe_progress_tick(_log, 1, prog_total, "precheck_fail",
                                 lap_var=round(best_lap, 1) if best_lap >= 0 else None)
            _probe_progress_done(_log, False, phase_err)
            return {"ok": False, "error": phase_err, "probe_mode": "backlash_fast",
                    "best_lap": best_lap, "best_texture_score": best_lap,
                    "best_focus_score": best_focus,
                    "frame": [fw0, fh0]}

        _probe_progress_tick(_log, 1, prog_total, "precheck_ok",
                             roi=f"{fw0}x{fh0}", methods=shift_methods)

        patch_rect, patch_tex, patch_meta = select_shift_patch_rect(hold["frame"])
        hold["shift_patch_rect"] = tuple(patch_rect)
        hold["shift_patch_meta"] = patch_meta
        _log(f"[center_cal] shift patch locked src={patch_meta.get('source')} "
             f"lap_var={patch_meta.get('lap_var')} texture={patch_tex:.0f} "
             f"rect={patch_rect}")

        ctx = None
        lock = PhaseRoiLock(hold["frame"])
        sx, sy = lock.frozen_stable_full
        gdx0, gdy0 = geom_offset_from_point(sx, sy, hold["frame"], ctx)

        sign_x = -1 if SETTINGS.get("center_negate_x", True) else 1
        sign_y = -1 if SETTINGS.get("center_negate_y", True) else 1

        axis_first, axis_second = _probe_axis_order()
        axis_order_tag = f"{axis_first.lower()}_then_{axis_second.lower()}"

        _log(f"[center_cal] backlash_fast unidir multi-shift stable=({gdx0:+.1f},{gdy0:+.1f}) "
             f"order={axis_order_tag} probe_n X={probe_n} Y={probe_n_y} takeup={takeup_n} "
             f"segs={repeats} methods={shift_methods} "
             f"backlash=({aln.backlash['X']},{aln.backlash['Y']}) "
             f"axis_swap={bool(SETTINGS.get('axis_swap'))}")

        _probe_progress_tick(_log, 2, prog_total, "diagonal_seat",
                             X=preload, Y=preload)
        _diagonal_seat_raw(aln, preload, preload, settle, _grab, hold, _log)

        def _axis_probe_n(ax: str) -> int:
            return probe_n_y if ax == "Y" else probe_n

        def _axis_default_sign(ax: str) -> int:
            return sign_y if ax == "Y" else sign_x

        first_res = _probe_one_axis_unidir_auto_sign(
            aln=aln, axis=axis_first, sign=_axis_default_sign(axis_first), hold=hold,
            probe_n=_axis_probe_n(axis_first), takeup_n=takeup_n, repeats=repeats,
            settle=settle, grab_fn=_grab, log=_log,
            progress=(3, prog_total, _probe_progress_tick),
        )
        second_base = 3 + 1 + repeats + 1
        _probe_progress_tick(_log, second_base - 1, prog_total, f"{axis_second}_reseat",
                             X=preload, Y=preload)
        _diagonal_seat_raw(aln, preload, preload, settle * 0.9, _grab, hold, _log)

        second_res = _probe_one_axis_unidir_auto_sign(
            aln=aln, axis=axis_second, sign=_axis_default_sign(axis_second), hold=hold,
            probe_n=_axis_probe_n(axis_second), takeup_n=takeup_n, repeats=repeats,
            settle=settle, grab_fn=_grab, log=_log,
            progress=(second_base, prog_total, _probe_progress_tick),
        )

        x_res = first_res if axis_first == "X" else second_res
        y_res = first_res if axis_first == "Y" else second_res

        x_ok = bool(x_res.get("ok"))
        y_ok = bool(y_res.get("ok"))
        pps_x = x_res.get("pps") if x_ok else prev_cal.get("pps_x")
        pps_y = y_res.get("pps") if y_ok else prev_cal.get("pps_y")
        ok = (x_ok and y_ok and pps_x is not None and pps_y is not None)
        if not ok and SETTINGS.get("center_probe_allow_partial", True):
            ok = (x_ok and pps_x is not None) or (y_ok and pps_y is not None)

        ang = None
        result = {
            "ok": ok,
            "pps_x": round(float(pps_x), 3) if pps_x is not None else None,
            "pps_y": round(float(pps_y), 3) if pps_y is not None else None,
            "x_measured": x_ok,
            "y_measured": y_ok,
            "sign_x": x_res.get("sign", sign_x),
            "sign_y": y_res.get("sign", sign_y),
            "probe_steps": probe_n,
            "probe_steps_y": probe_n_y,
            "axis_swap": bool(SETTINGS.get("axis_swap")),
            "deskew_angle": ang,
            "probe_mode": "backlash_fast",
            "shift_method_x": x_res.get("shift_method"),
            "shift_method_y": y_res.get("shift_method"),
            "anchor_lock": {
                "mode": "phase_roi_unidir",
                "stable": [round(sx, 1), round(sy, 1)],
                "backlash": dict(aln.backlash),
                "segments": repeats,
                "takeup": takeup_n,
                "preload": preload,
                "probe_steps_y_mul": SETTINGS.get("center_probe_steps_y_mul", 2.0),
                "axis_order": axis_order_tag,
                "shift_methods": list(shift_methods) if shift_methods else None,
            },
            "warnings": phase_warn,
            "frame": [fw0, fh0],
            "gdx": [round(gdx0, 2), None],
            "gdy": [None, None],
            "x_probe": {k: v for k, v in x_res.items() if k != "ok"},
            "y_probe": {k: v for k, v in y_res.items() if k != "ok"},
            "probed_at": time.time(),
            "error": None if ok else (
                f"backlash_fast failed X={x_ok} Y={y_ok} "
                f"x_err={x_res.get('error')} y_err={y_res.get('error')}"),
        }
        _probe_progress_tick(_log, prog_total, prog_total, "finalize",
                             ok=ok, X="OK" if x_ok else "FAIL", Y="OK" if y_ok else "FAIL",
                             pps_x=result.get("pps_x"), pps_y=result.get("pps_y"))
        out = _finalize_probe_result(
            result=result, prev_cal=prev_cal, t0=t0, fw0=fw0, fh0=fh0, log=_log)
        _probe_progress_done(_log, bool(out.get("ok")), out.get("error"))
        return out
    except Exception as e:
        result = {"ok": False, "error": str(e), "probe_mode": "backlash_fast",
                  "probed_at": time.time()}
        _save_attempt(result)
        _det_log(f"CENTER_CAL fail: {e}")
        daemon_log(f"[center_cal] exception: {e}")
        _probe_progress_done(_log, False, str(e))
        return result
    finally:
        with _CENTER_CAL_LOCK:
            _PROBE_RUNNING = False


def _run_center_cal_probe_legacy(*, log=print) -> dict:
    """探針量測 px/step；需 daemon 馬達 + 相機 + ONNX。"""
    global _PROBE_RUNNING

    def _log(msg):
        log(msg)
        daemon_log(msg)

    with _CENTER_CAL_LOCK:
        if _PROBE_RUNNING:
            return {"ok": False, "error": "probe already running", **center_cal_get()}
        _PROBE_RUNNING = True
    t0 = time.time()
    prev_cal = center_cal_get()
    result = {"ok": False, "error": "unknown"}
    try:
        from align.motor.daemon import motor_connected
        if not motor_connected():
            result = {"ok": False, "error": "motor not connected"}
            return result

        from align.camera.daemon import camera_grab_frame

        grab = None
        for _ in range(3):
            grab = camera_grab_frame(0)
            if grab.get("ok") and grab.get("frame") is not None:
                break
            time.sleep(0.3)
        if not grab or not grab.get("ok") or grab.get("frame") is None:
            result = {"ok": False, "error": grab.get("error") if grab else "no camera frame"}
            return result

        from align.motor.daemon import _MOTOR
        import calibrate_xy as cal
        from align.aligner import Aligner

        probe_base = int(SETTINGS.get("center_probe_steps", 12))
        settle = float(SETTINGS.get("center_probe_settle_s", 0.45))
        step_sizes = _probe_step_sizes(probe_base)

        frame0 = grab["frame"]
        fw0, fh0 = frame0.shape[1], frame0.shape[0]
        baseline_frame = frame0.copy()
        hold = {"frame": frame0}

        def _grab():
            return camera_grab_frame(0)

        jig = cal.MotorJig(_MOTOR, dry_run=False)
        jig.speed_us = int(SETTINGS.get("center_motor_speed_us", 11000))
        aln = Aligner(jig, lambda: hold["frame"], {}, {}, log=_log)

        ov0 = aln._onnx_match(hold["frame"])
        parts0 = _unpack_overlay(ov0)
        ctx = _deskew_ctx_from_parts(hold["frame"], parts0)
        pre_err, pre_warn = _probe_precheck(hold["frame"], parts0, ctx, log=_log)

        phase_only = False
        lock = None
        gdx0 = gdy0 = None
        anchor_lock_meta: dict = {}

        if pre_err:
            if not SETTINGS.get("center_probe_phase_fallback", True):
                result = {"ok": False, "error": pre_err, "frame": [fw0, fh0],
                          "warnings": pre_warn, "probe_mode": "anchor"}
                return result
            phase_err, phase_warn = _phase_roi_precheck(hold["frame"], log=_log)
            if phase_err:
                result = {
                    "ok": False,
                    "error": f"{pre_err}; phase_roi: {phase_err}",
                    "frame": [fw0, fh0],
                    "warnings": pre_warn + phase_warn,
                    "probe_mode": "anchor+phase_roi",
                    "anchor_precheck_error": pre_err,
                }
                return result
            phase_only = True
            pre_warn = pre_warn + phase_warn
            lock = PhaseRoiLock(hold["frame"])
            sx, sy = lock.frozen_stable_full
            gdx0, gdy0 = geom_offset_from_point(sx, sy, hold["frame"], ctx)
            anchor_lock_meta = {
                "mode": "phase_roi",
                "stable": [round(sx, 1), round(sy, 1)],
                "anchor_precheck_error": pre_err,
            }
            _log(f"[center_cal] anchor precheck failed ({pre_err}) → phase_roi "
                 f"stable=({gdx0:+.1f},{gdy0:+.1f}) axis_swap={bool(SETTINGS.get('axis_swap'))}")
        else:
            label0 = str(parts0[3] or "")
            clip_sides = _clip_sides_from_label(label0)
            if not clip_sides and parts0[4]:
                crop, x0, y0 = crop_center_roi(hold["frame"])
                b = parts0[4]
                clip_sides = bbox_clip_sides_roi(
                    b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0,
                    crop.shape[1], crop.shape[0],
                )

            lock = ProbeAnchorLock(parts0[4], hold["frame"], clip_sides)
            _freeze_lock_refs(lock, parts0[4])
            gdx0, gdy0 = _stable_offset(hold["frame"], lock, parts0[4], ctx)
            if gdx0 is None:
                result = {"ok": False, "error": "stable anchor lock failed", "frame": [fw0, fh0]}
                return result
            anchor_lock_meta = {
                "mode": "anchor",
                "clip": sorted(lock.clip_sides),
                "ox": round(lock.ox, 2),
                "oy": round(lock.oy, 2),
            }
            _log(f"[center_cal] anchor lock clip={''.join(sorted(lock.clip_sides)) or 'none'} "
                 f"ox={lock.ox:.1f} oy={lock.oy:.1f} stable=({gdx0:+.1f},{gdy0:+.1f}) "
                 f"axis_swap={bool(SETTINGS.get('axis_swap'))}")

        sign_x = -1 if SETTINGS.get("center_negate_x", True) else 1
        sign_y = -1 if SETTINGS.get("center_negate_y", True) else 1
        probe_mode = "phase_roi" if phase_only else "anchor"

        x_res = _probe_one_axis(
            aln=aln, axis="X", hold=hold, lock=lock, ctx=ctx,
            baseline_frame=baseline_frame, default_sign=sign_x,
            step_sizes=step_sizes, settle=settle, grab_fn=_grab, log=_log,
            phase_only=phase_only,
        )

        g_mid = _grab()
        if g_mid.get("ok"):
            hold["frame"] = g_mid["frame"]
            baseline_frame = hold["frame"].copy()

        y_res = _probe_one_axis(
            aln=aln, axis="Y", hold=hold, lock=lock, ctx=ctx,
            baseline_frame=baseline_frame, default_sign=sign_y,
            step_sizes=step_sizes, settle=settle, grab_fn=_grab, log=_log,
            phase_only=phase_only,
        )

        x_measured = bool(x_res.get("ok"))
        y_measured = bool(y_res.get("ok"))
        pps_x = x_res.get("pps") if x_measured else prev_cal.get("pps_x")
        pps_y = y_res.get("pps") if y_measured else prev_cal.get("pps_y")

        ang = ctx.get("angle") if ctx else None
        def _best_delta(res: dict) -> float:
            best = 0.0
            for att in res.get("attempts") or []:
                d = att.get("delta_px")
                if d is not None:
                    best = max(best, abs(float(d)))
            return best

        ok = x_measured and y_measured
        result = {
            "ok": ok,
            "pps_x": round(float(pps_x), 3) if pps_x is not None else None,
            "pps_y": round(float(pps_y), 3) if pps_y is not None else None,
            "x_measured": x_measured,
            "y_measured": y_measured,
            "sign_x": x_res.get("sign", sign_x),
            "sign_y": y_res.get("sign", sign_y),
            "probe_steps": x_res.get("probe_n") if x_measured else probe_base,
            "probe_steps_y": y_res.get("probe_n") if y_measured else probe_base,
            "axis_swap": bool(SETTINGS.get("axis_swap")),
            "deskew_angle": ang,
            "probe_mode": probe_mode,
            "anchor_lock": anchor_lock_meta,
            "warnings": pre_warn,
            "frame": [fw0, fh0],
            "gdx": x_res.get("gdx", [round(gdx0, 2), None]),
            "gdy": y_res.get("gdy", [None, None]),
            "x_probe": {k: v for k, v in x_res.items() if k != "ok"},
            "y_probe": {k: v for k, v in y_res.items() if k != "ok"},
            "probed_at": time.time(),
            "error": None if ok else (
                f"measurement failed X={x_measured} Y={y_measured} "
                f"dx={_best_delta(x_res):.1f}px dy={_best_delta(y_res):.1f}px"),
        }
        return _finalize_probe_result(
            result=result, prev_cal=prev_cal, t0=t0, fw0=fw0, fh0=fh0, log=_log)
    except Exception as e:
        result = {"ok": False, "error": str(e), "probed_at": time.time()}
        _save_attempt(result)
        _det_log(f"CENTER_CAL fail: {e}")
        daemon_log(f"[center_cal] exception: {e}")
        return result
    finally:
        with _CENTER_CAL_LOCK:
            _PROBE_RUNNING = False


def run_center_cal_probe(*, log=print) -> dict:
    """探針量測 px/step；mode=backlash_fast（預設）或 legacy。"""
    mode = str(SETTINGS.get("center_probe_mode", "backlash_fast")).lower()
    if mode == "backlash_fast":
        return run_center_cal_probe_backlash_fast(log=log)
    return _run_center_cal_probe_legacy(log=log)


def start_center_cal_probe_background(log=print) -> None:
    def _worker():
        delay = float(SETTINGS.get("center_probe_startup_delay_s", 5.0))
        wait_s = float(SETTINGS.get("center_probe_precheck_retry_wait_s", 20.0))
        max_cycles = max(1, int(SETTINGS.get("center_probe_precheck_max_cycles", 30)))
        try:
            if delay > 0:
                log(f"[center_cal] probe starts in {delay:.0f}s "
                    f"(紋理不足會每 {wait_s:.0f}s 自動重試；請開 UI 搖桿對準 die)")
                time.sleep(delay)
            for cycle in range(max_cycles):
                if cycle > 0:
                    log(f"[center_cal] precheck retry {cycle + 1}/{max_cycles}")
                result = run_center_cal_probe(log=log)
                if result.get("ok"):
                    return
                err = str(result.get("error") or "")
                if not _is_focus_precheck_error(err) and not _is_limit_probe_error(err):
                    return
                if cycle + 1 >= max_cycles:
                    hint = ("請用 UI 搖桿把 die 移進視野" if _is_focus_precheck_error(err)
                            else "請將平台移離限位後重試")
                    log(f"[center_cal] 探針 precheck/限位 已重試 {max_cycles} 次仍失敗 — {hint}")
                    return
                if _is_limit_probe_error(err):
                    log(f"[center_cal] 限位阻擋探針，{wait_s:.0f}s 後重試 "
                        f"({cycle + 2}/{max_cycles}) — 請用 UI 將 V4/V5 移離邊界")
                else:
                    reason, action = _texture_retry_hint(result)
                    log(f"[center_cal] {reason}，{wait_s:.0f}s 後重試 "
                        f"({cycle + 2}/{max_cycles}) — {action}")
                time.sleep(wait_s)
        except Exception as e:
            msg = f"[center_cal] background probe error: {e}"
            log(msg)
            daemon_log(msg)

    threading.Thread(target=_worker, daemon=True, name="center_cal_probe").start()
