"""Aligner — 馬達對位與偵測閉環。"""

import os
import time

import cv2
import numpy as np

import alignment as aln
import calibrate_xy as cal

from align.config import SETTINGS, X_AXIS, Y_AXIS
from align.logging import det_log as _det_log
from align.roi import (
    box_inside_roi_strict as _box_inside_roi_strict,
    box_anchor_visible as _box_anchor_visible,
    crop_center_roi as _crop_center_roi,
)
from align.centering import compute_center_offset, pause_deskew_updates
from align.overlay import center_status_set
from align.deskew import estimate_box_rotation_best, estimate_deskew_weighted
from align.detection.tracking import AnchorByteTracker, AnchorIoUTracker
from align.detection.onnx import (
    _IMAGENET_MEAN, _IMAGENET_STD,
    _onnx_providers_resolve, _load_onnx_session, _onnx_class_names,
)
from align.view_coords import (
    deskew_view_context, geom_offset_in_view, view_offset_magnitude,
    map_bbox_to_view, map_boxes_to_view, deskew_view_frame,
    ProbeAnchorLock, bbox_clip_sides_roi, anchor_center_offset,
)
from align.detection.helpers import _unpack_overlay
from align.detection.models import (
    _load_yolo, _load_rfdetr, _rfdetr_cache_key, _rfdetr_class_names,
)

try:
    import models_config as _MC
except ImportError:
    _MC = None


def _gray(frame):
    from align.imaging import _gray as _g
    return _g(frame)


def find_template(frame_gray, template):
    from align.imaging import find_template as _ft
    return _ft(frame_gray, template)


class Aligner:
    """
    不含 UI。執行「找模板 -> 置中 -> 量向量」的全部邏輯。
    get_frame_fn: 呼叫即回傳最新 BGR frame(或 None 若尚無畫面)。
    """

    def __init__(self, jig, get_frame_fn, calib: dict, templates: dict, log=print):
        self.jig       = jig
        self._get_fn   = get_frame_fn
        self.templates = templates
        self.log       = log
        calib          = calib or {}
        self.calib     = calib

        # 偵測模式(rfdetr/onnx/yolo)的 Live match 不需要 motor 校正向量,
        # 所以 calib 缺欄位時給安全預設,讓「只做物件辨識」也能建立 Aligner。
        self.vec_a_est  = list(calib.get("vec_a_steps") or [0, 0])
        self.vec_b_est  = list(calib.get("vec_b_steps") or [0, 0])
        bl_x = calib.get("backlash_x_steps") or 60
        bl_y = calib.get("backlash_y_steps") or 180

        # ── 套用測試設定 SETTINGS ──
        if SETTINGS.get("axis_swap"):
            # 把校正向量 X/Y 分量對調，配合 _resolve_motor 把 X->V4，保持物理動作不變
            self.vec_a_est = [self.vec_a_est[1], self.vec_a_est[0]]
            self.vec_b_est = [self.vec_b_est[1], self.vec_b_est[0]]
            bl_x, bl_y = bl_y, bl_x
        if SETTINGS.get("backlash_x") is not None:
            bl_x = int(SETTINGS["backlash_x"])
        if SETTINGS.get("backlash_y") is not None:
            bl_y = int(SETTINGS["backlash_y"])

        self.backlash   = {"X": bl_x, "Y": bl_y}
        self.acc        = {"X": 0, "Y": 0}   # 指令座標(相對原點的步數)
        self.last_dir   = {"X": 0, "Y": 0}   # 各軸上次方向 +1/-1/0(點動補背隙用)
        self.seated     = self.last_dir       # 相容舊欄位名
        # 單向進接:最後一定往收尾邊走「背隙 + 餘量」步,確保座緊在同一邊
        self.seat_margin = int(SETTINGS.get("seat_margin", 40))
        if SETTINGS.get("use_byte_track", True):
            self._anchor_tracker = AnchorByteTracker()
        else:
            self._anchor_tracker = AnchorIoUTracker()
        self._center_target_lock = None   # {until, label, bbox, area} bbox=full-frame
        self._center_probe_lock = None    # 凍結穩定點,貼邊框置中用
        self._center_lock_mode = False    # True during auto_center_platform
        self._last_centered_anchor = None  # step-4 成功後保留,供 step-5 量測

    def _center_step_scales(self):
        """讀取置中步距比例；fallback 用較大預設(舊程序未重啟時仍有效)。"""
        return (
            float(SETTINGS.get("center_step_per_px_x", 1.5)),
            float(SETTINGS.get("center_step_per_px_y", 1.5)),
        )

    @staticmethod
    def _center_signs():
        neg_x = -1 if SETTINGS.get("center_negate_x", True) else 1
        neg_y = -1 if SETTINGS.get("center_negate_y", True) else 1
        cal: dict = {}
        try:
            from align.motor.center_cal import center_cal_get
            cal = center_cal_get()
        except Exception:
            pass
        sx = SETTINGS.get("center_sign_x")
        sy = SETTINGS.get("center_sign_y")
        if cal.get("x_measured") and sx is not None:
            out_x = int(sx)
        elif sx is not None and not cal.get("ok"):
            out_x = int(sx)
        else:
            out_x = neg_x
        if cal.get("y_measured") and sy is not None:
            out_y = int(sy)
        elif sy is not None and not cal.get("ok"):
            out_y = int(sy)
        else:
            out_y = neg_y
        return out_x, out_y

    def _init_center_probe_lock(self, frame_bgr, bbox_full):
        """凍結穩定錨點(與 center_cal 探針相同),避免貼邊 bbox 中心漂移。"""
        if frame_bgr is None or bbox_full is None:
            self._center_probe_lock = None
            return
        from align.roi import crop_center_roi
        crop, rx0, ry0 = crop_center_roi(frame_bgr)
        x1, y1, x2, y2 = (float(v) for v in bbox_full)
        rx1, ry1, rx2, ry2 = x1 - rx0, y1 - ry0, x2 - rx0, y2 - ry0
        clip_sides = bbox_clip_sides_roi(
            rx1, ry1, rx2, ry2, crop.shape[1], crop.shape[0])
        pl = ProbeAnchorLock(bbox_full, frame_bgr, clip_sides)
        pl.frozen_ref_bbox_roi = tuple(pl.ref_bbox_roi)
        pl.frozen_stable_full = pl.stable_point_full(bbox_full)
        pl.frozen_area = max(
            0.0,
            (pl.frozen_ref_bbox_roi[2] - pl.frozen_ref_bbox_roi[0])
            * (pl.frozen_ref_bbox_roi[3] - pl.frozen_ref_bbox_roi[1]),
        )
        self._center_probe_lock = pl
        clip_txt = "".join(sorted(clip_sides)) or "none"
        _det_log(f"CENTER anchor freeze clip={clip_txt} "
                 f"stable=({pl.frozen_stable_full[0]:+.1f},{pl.frozen_stable_full[1]:+.1f})")

    def _stable_center_offset(self, frame_bgr, dsk_ctx=None):
        """穩定點相對 view 中心偏移；無 lock 時回 None。"""
        lk = getattr(self, "_center_target_lock", None)
        pl = getattr(self, "_center_probe_lock", None)
        if lk is None or pl is None or frame_bgr is None:
            return None
        bbox = lk.get("bbox")
        if not bbox:
            return None
        return pl.offset_in_view(bbox, frame_bgr, dsk_ctx)

    def _center_measure_parts(self, frame_bgr, dsk_ctx, ov, thr):
        """置中量測：用鎖定 bbox 的 anchor 偏移（與 HIT/畫面十字一致）。"""
        lk = getattr(self, "_center_target_lock", None)
        label = (lk or {}).get("label", "nmos")
        bbox = (lk or {}).get("bbox") if lk else None
        score = 1.0
        if ov is not None:
            op = _unpack_overlay(ov)
            if op is not None:
                score = float(op[2])
                label = op[3]
                if bbox is None and op[4] is not None:
                    bbox = op[4]
        if frame_bgr is not None and bbox is not None:
            crop, rx0, ry0 = _crop_center_roi(frame_bgr)
            crh, crw = crop.shape[:2]
            x1, y1, x2, y2 = (float(v) for v in bbox)
            rx1, ry1, rx2, ry2 = x1 - rx0, y1 - ry0, x2 - rx0, y2 - ry0
            base_lbl = self._base_anchor_label(label)
            gdx, gdy = anchor_center_offset(
                rx1, ry1, rx2, ry2, crw, crh, label=base_lbl)
            if score >= thr:
                return (gdx, gdy, score, label, bbox, [], None)
        if ov is not None and frame_bgr is not None:
            parts = _unpack_overlay(ov)
            if parts is not None:
                return self._geometric_center_parts(parts, frame_bgr, dsk_ctx)
        if lk and lk.get("bbox") and frame_bgr is not None:
            gdx, gdy = geom_offset_in_view(lk["bbox"], frame_bgr, dsk_ctx)
            return (gdx, gdy, 1.0, lk.get("label", "nmos"), lk["bbox"], [], None)
        return None

    def _motor_steps_from_image_offset(
        self, gdx, gdy, *, pps_x, pps_y, sign_x, sign_y,
        cover_x=1.0, cover_y=1.0, gain=1.0, use_step_scale=False,
    ):
        """影像 gdx/gdy → _execute_delta(X,Y) 步數。
        axis_swap 時 V4(馬達X) 主要動影像 Y、V5(馬達Y) 主要動影像 X（與 center_cal 探針一致）。"""
        swap = bool(SETTINGS.get("axis_swap"))
        if use_step_scale:
            sx, sy = self._center_step_scales()
            g = float(gain)
            if swap:
                off_mx, off_my = float(gdy), float(gdx)
                steps_x = sign_x * g * off_mx * sy
                steps_y = sign_y * g * off_my * sx
            else:
                off_mx, off_my = float(gdx), float(gdy)
                steps_x = sign_x * g * off_mx * sx
                steps_y = sign_y * g * off_my * sy
        else:
            if swap:
                off_mx, off_my = float(gdy), float(gdx)
                pps_mx, pps_my = float(pps_x), float(pps_y)
            else:
                off_mx, off_my = float(gdx), float(gdy)
                pps_mx, pps_my = float(pps_x), float(pps_y)
            steps_x = sign_x * (off_mx * cover_x * gain / max(pps_mx, 0.2))
            steps_y = sign_y * (off_my * cover_y * gain / max(pps_my, 0.2))
        return steps_x, steps_y, off_mx, off_my

    def _center_cover_frac(self, off_mx: float, off_my: float) -> float:
        """單次移動覆蓋偏移的比例；大偏移時自動縮小，避免一次甩到隔壁 die。"""
        base = float(SETTINGS.get("center_cover_frac", 0.35))
        mag = max(abs(float(off_mx)), abs(float(off_my)))
        taper_px = float(SETTINGS.get("center_large_off_px", 180.0))
        if taper_px > 0 and mag > taper_px:
            base *= max(0.12, taper_px / mag)
        return base

    def _clamp_center_steps(self, off_px, steps, tol_px, learned_sign):
        """套用單軸最小步數與絕對安全上限；不壓成固定步距（步數已依 offset×cover/pps 比例算出）。"""
        min_s = int(SETTINGS.get("center_min_steps", 4))
        abs_max = int(SETTINGS.get("center_max_steps", 80))
        if abs(off_px) <= tol_px:
            return 0.0
        if min_s > 0 and abs(steps) < min_s:
            if steps != 0:
                steps = min_s if steps > 0 else -min_s
            else:
                steps = min_s * (1 if learned_sign > 0 else -1)
        if abs_max > 0 and abs(steps) > abs_max:
            steps = abs_max if steps > 0 else -abs_max
        return steps

    @staticmethod
    def _base_anchor_label(tag):
        return str(tag or "").split(":", 1)[-1].split("[", 1)[0]

    @staticmethod
    def _center_min_lock_area() -> float:
        return float(SETTINGS.get("center_lock_min_area", 150000))

    @staticmethod
    def bbox_area(bbox) -> float:
        if bbox is None:
            return 0.0
        x1, y1, x2, y2 = (float(v) for v in bbox)
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def begin_center_lock(self, frame_bgr, det=None, overlay_bbox=None,
                          overlay_label=None, deskew_ctx=None):
        """鎖定單一 anchor 物件(全畫面 bbox),置中流程期間以 IoU 追蹤、不切換目標。"""
        import time
        min_area = self._center_min_lock_area()
        secs = float(SETTINGS.get("center_lock_secs", 60.0))
        base_lbl = self._base_anchor_label(overlay_label)
        if overlay_bbox is not None and base_lbl:
            x1, y1, x2, y2 = overlay_bbox
            area = self.bbox_area((x1, y1, x2, y2))
            if area >= min_area:
                self._center_target_lock = {
                    "until": time.time() + secs,
                    "label": base_lbl,
                    "bbox": (float(x1), float(y1), float(x2), float(y2)),
                    "area": area,
                }
                self.log(f"[center] lock overlay {base_lbl} area={area:.0f} for {secs:.0f}s")
                _det_log(f"CENTER lock {base_lbl} area={area:.0f} secs={secs:.0f} src=overlay")
                self._init_center_probe_lock(frame_bgr, (float(x1), float(y1), float(x2), float(y2)))
                return True
            self.log(f"[center] overlay {base_lbl} area={area:.0f} < {min_area:.0f} — skip")
            _det_log(f"CENTER reject overlay area={area:.0f} min={min_area:.0f}")
        cands = self._collect_anchor_candidates(frame_bgr, det=det)
        if not cands:
            self._center_target_lock = None
            _det_log("CENTER abort: no anchor candidates")
            return False
        big = [c for c in cands if c[0] >= min_area]
        if not big:
            best_area = max(c[0] for c in cands)
            self.log(f"[center] no anchor >= {min_area:.0f} (largest={best_area:.0f})")
            _det_log(f"CENTER reject all anchors largest={best_area:.0f} min={min_area:.0f}")
            self._center_target_lock = None
            return False
        pool = big

        def _lock_key(t):
            area, x1, y1, x2, y2, _conf, _label = t
            mag = view_offset_magnitude((x1, y1, x2, y2), frame_bgr, deskew_ctx)
            return (area, -mag)

        best = max(pool, key=_lock_key)
        area, x1, y1, x2, y2, conf, label = best
        self._center_target_lock = {
            "until": time.time() + secs,
            "label": label,
            "bbox": (x1, y1, x2, y2),
            "area": area,
        }
        self.log(f"[center] lock largest {label} area={area:.0f} for {secs:.0f}s")
        _det_log(f"CENTER lock {label} area={area:.0f} secs={secs:.0f} src=detect")
        self._init_center_probe_lock(frame_bgr, (x1, y1, x2, y2))
        return True

    def _collect_anchor_candidates(self, frame_bgr, det=None):
        """回傳 [(area,x1,y1,x2,y2,conf,label), ...] 全畫面座標。"""
        det = det or SETTINGS.get("detector", "rfdetr_onnx")
        if det in ("rfdetr_onnx", "rfdetr", "yolo"):
            if det == "rfdetr_onnx":
                self._onnx_match(frame_bgr)
            elif det == "rfdetr":
                self._rfdetr_match(frame_bgr)
            else:
                self._yolo_match(frame_bgr)
            boxes = getattr(self, "_last_boxes_roi", None) or []
            x0, y0 = getattr(self, "_last_roi_offset", (0, 0))
        else:
            return []
        if _MC is not None:
            anchors = list(_MC.ANCHOR_CLASSES)
        else:
            anchors = ["nmos", "dienumber"]
        tracks = [str(t) for t in (SETTINGS.get("track_classes") or anchors)]
        fh, fw = frame_bgr.shape[:2]
        allow_clip = bool(SETTINGS.get("anchor_allow_clipped", True))
        box_ok = _box_anchor_visible if allow_clip else _box_inside_roi_strict
        out = []
        for (label, cid, x1, y1, x2, y2, conf) in boxes:
            gx1, gy1, gx2, gy2 = x1 + x0, y1 + y0, x2 + x0, y2 + y0
            if label not in tracks and str(cid) not in tracks:
                continue
            if not box_ok(gx1, gy1, gx2, gy2, fw, fh):
                continue
            area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
            out.append((area, gx1, gy1, gx2, gy2, conf, label))
        return out

    def clear_center_lock(self):
        self._center_target_lock = None
        self._center_probe_lock = None
        self._center_lock_mode = False

    def _match_for_center(self, frame_bgr, det=None):
        """置中迴圈專用偵測:強制 IoU 鎖框,不走 ByteTrack 換目標。"""
        if frame_bgr is None:
            return None
        if len(frame_bgr.shape) == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        det = det or SETTINGS.get("detector", "rfdetr_onnx")
        if det == "rfdetr_onnx":
            return self._onnx_match(frame_bgr)
        if det == "rfdetr":
            return self._rfdetr_match(frame_bgr)
        if det == "yolo":
            return self._yolo_match(frame_bgr)
        return self._best_match(frame_bgr, det=det)

    # ── 軸->馬達對映（含 axis_swap）───────────────────────────────────────────
    def _resolve_motor(self, axis_label):
        if SETTINGS.get("axis_swap"):
            return "V4" if axis_label == "X" else "V5"
        return X_AXIS if axis_label == "X" else Y_AXIS

    # ── 底層移動 ──────────────────────────────────────────────────────────────
    def _apply_center_speed(self):
        """置中專用較慢馬達速度(較大 delay_us → 步距更細)。"""
        if self.jig is None:
            return None
        prev = self.jig.speed_us
        self.jig.speed_us = int(SETTINGS.get("center_motor_speed_us", 11000))
        return prev

    def _restore_jig_speed(self, prev):
        if self.jig is not None and prev is not None:
            self.jig.speed_us = prev

    def _center_gain(self, mag_px: float, base_gain: float) -> float:
        """大偏移直接全增益；< 20px 才細調避免過頭。"""
        mag = max(float(mag_px), 1.0)
        # ≥ 50px: 用全增益(0.85)；< 50px 線性降至 0.45；< 5px 微調
        return min(base_gain, max(0.45, mag / 50.0))

    def _center_motor_dirs(self, steps_x: float, steps_y: float) -> str:
        """Human-readable motor hint (axis_swap aware)."""
        x_ax = "V4" if SETTINGS.get("axis_swap") else "V5"
        y_ax = "V5" if SETTINGS.get("axis_swap") else "V4"
        parts = []
        if abs(steps_x) >= 0.5:
            parts.append(f"{x_ax}{'+' if steps_x > 0 else '-'}")
        if abs(steps_y) >= 0.5:
            parts.append(f"{y_ax}{'+' if steps_y > 0 else '-'}")
        return " ".join(parts) if parts else "hold"

    def _step_axis(self, axis_label, n, forward):
        ax = self._resolve_motor(axis_label)
        # 方向反轉設定
        if (axis_label == "X" and SETTINGS.get("flip_x")) or \
           (axis_label == "Y" and SETTINGS.get("flip_y")):
            forward = not forward
        if not self.jig.step(ax, abs(int(n)), forward=forward):
            raise RuntimeError(f"{axis_label} 移動失敗:{self.jig.last_error}")

    def _raw_step(self, axis_label, signed_n):
        signed_n = int(round(signed_n))
        if signed_n != 0:
            self._step_axis(axis_label, abs(signed_n), forward=(signed_n > 0))

    def _execute_delta(self, dx, dy):
        """點動用:同向直接走;反向時馬達多送 backlash 步補回,acc 只加真實位移。"""
        dx, dy = int(round(dx)), int(round(dy))
        if dx == 0 and dy == 0:
            return
        cmds, self.last_dir = aln.plan_move(dx, dy, self.last_dir, self.backlash)
        for axis, cmd_steps, forward in cmds:
            self._step_axis(axis, cmd_steps, forward)
        self.acc["X"] += dx
        self.acc["Y"] += dy

    def move_to(self, tx, ty):
        """
        精準定位:每軸一律「先到 目標−O,再收尾 O」(O = 背隙 + 餘量)。
        收尾邊由 SETTINGS['seat_side'] 決定(+/-)。
        物理位置只由目標座標決定,不依賴精準背隙值 -> 回原點/掃描每次都一致。
        """
        sign = 1 if SETTINGS.get("seat_side", "+") == "+" else -1
        for axis, t in (("X", tx), ("Y", ty)):
            t = int(round(t))
            c = self.acc[axis]
            O = (self.backlash[axis] + self.seat_margin) * sign
            self._raw_step(axis, (t - O) - c)   # 先到收尾邊的另一側
            self._raw_step(axis, O)             # 朝收尾邊收尾 -> 座緊同一邊
            self.acc[axis] = t
            self.last_dir[axis] = sign
        if SETTINGS.get("closed_loop"):
            self._closed_loop_center()

    def move_by(self, dx, dy):
        self._execute_delta(dx, dy)
        if SETTINGS.get("closed_loop"):
            self._closed_loop_center()

    # 舊名相容:GUI 仍呼叫 _move
    def _move(self, dx, dy):
        self.move_by(dx, dy)

    def _get_frame(self):
        t0 = time.time()
        while time.time() - t0 < 4.0:
            f = self._get_fn()
            if f is not None:
                return f
            time.sleep(0.05)
        raise RuntimeError("等待畫面逾時(4s)")

    # ── 相機自動量背隙(單軸)──────────────────────────────────────────────────
    def measure_backlash(self, axis_label, probe=10, max_probes=30, settle=0.4):
        """先往 + 咬死齒隙 -> 再往 - 一格格走,用相機看畫面何時開始動,
        空走步數 ≈ 背隙。回傳 (backlash_steps 或 None, detail)。"""
        def roi():
            t0 = time.time()
            while time.time() - t0 < 4.0:
                f = self._get_fn()
                if f is not None:
                    return cal._center_roi_gray(f)
                time.sleep(0.05)
            raise RuntimeError("Timed out waiting for frame")
        for _ in range(3):
            self._step_axis(axis_label, probe, forward=True)
        time.sleep(settle)
        ref = roi(); moved_at = None; total = 0; detail = []
        for i in range(max_probes):
            self._step_axis(axis_label, probe, forward=False)
            total += probe; time.sleep(settle)
            dx, dy, resp = cal.measure_shift(ref, roi())
            mag = (dx*dx + dy*dy) ** 0.5
            detail.append((total, mag, resp))
            if mag > 2.0:
                moved_at = total; break
        return ((moved_at - probe) if moved_at else None), detail

    # ── 偵測後端:回傳 (dx_px, dy_px, score, label) = 目標相對畫面中心的偏移 ──────
    #   template 與 yolo 兩種後端輸出同一格式,_closed_loop_center 不必改就能切換。
    def _best_match(self, frame_gray, det=None):
        det = det or SETTINGS.get("detector", "rfdetr_onnx")
        if det in ("yolo", "rfdetr", "rfdetr_onnx"):
            frame = self._get_frame()          # 偵測模型要彩色原圖,自己抓最新一張
            if frame is None:
                return None
            if det == "yolo":        return self._yolo_match(frame)
            if det == "rfdetr_onnx": return self._onnx_match(frame)
            return self._rfdetr_match(frame)
        best = None
        for label, templ in (self.templates or {}).items():
            dx, dy, sc = find_template(frame_gray, templ)
            if best is None or sc > best[2]:
                best = (dx, dy, sc, label)
        return best

    def _yolo_match(self, frame_bgr):
        """用 YOLO 偵測模型找目標框中心相對畫面中心的偏移。
        回傳 (dx_px, dy_px, score, label),格式同 _best_match;找不到回 None。"""
        mp = SETTINGS.get("model_path")
        if not mp:
            self.log("[YOLO] model_path not set (fill model .pt path in (2)-2)"); return None
        try:
            model = _load_yolo(mp)
        except Exception as e:
            self.log(f"[YOLO] model load failed (needs pip install ultralytics torch): {e}")
            return None
        try:
            res = model.predict(frame_bgr, verbose=False,
                                conf=float(SETTINGS.get("yolo_conf", 0.25)))
        except Exception as e:
            self.log(f"[YOLO] inference failed: {e}"); return None
        if not res:
            return None
        r = res[0]
        boxes = getattr(r, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None
        names = getattr(r, "names", {}) or {}
        target = SETTINGS.get("target_class")
        best = None     # (conf, cx, cy, label, x1, y1, x2, y2)
        for b in boxes:
            cls_id = int(b.cls[0]); conf = float(b.conf[0])
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            if target not in (None, "", "*") and str(target) not in (label, str(cls_id)):
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cx = (x1 + x2) / 2.0; cy = (y1 + y2) / 2.0
            if best is None or conf > best[0]:
                best = (conf, cx, cy, label, x1, y1, x2, y2)
        if best is None:
            return None
        conf, cx, cy, label, x1, y1, x2, y2 = best
        fh, fw = frame_bgr.shape[:2]
        return (cx - fw / 2.0), (cy - fh / 2.0), conf, f"yolo:{label}", (x1, y1, x2, y2)

    # ── ROI 與「挑最大框 + 切邊處理」共用邏輯(rfdetr / rfdetr_onnx 都用)──────
    def _apply_center_roi(self, frame_bgr):
        """只取畫面正中央 ROI(如 1920×1080 取中央 992×992 的黃框)。
        ROI 與整張畫面同心,故框中心相對「ROI 中心」的偏移 == 相對「整張畫面中心」
        的偏移,dx/dy 直接可用;影像變小、且只看你關心的中央區。"""
        cropped, _, _ = _crop_center_roi(frame_bgr)
        return cropped

    def _pick_track_box(self, boxes, fw, fh, prefix):
        """只從 nmos / dienumber 挑面積最大者 → 馬達前後左右置中 + 比例切邊。
        回傳 (dx, dy, conf, tag, bbox, sub_boxes);沒有合格框回 None。"""
        if _MC is not None:
            anchors = list(_MC.ANCHOR_CLASSES)
            overlay_allowed = set(_MC.OVERLAY_CLASSES)
        else:
            anchors = ["nmos", "dienumber"]
            overlay_allowed = {"nmos", "nmos_number", "xerror", "yerror", "dienumber"}
        tracks = SETTINGS.get("track_classes") or anchors
        tracks = [str(t) for t in tracks]
        inset = max(8, int(min(fw, fh) * float(SETTINGS.get("roi_inner_margin_frac", 0.02))))
        allow_clip = bool(SETTINGS.get("anchor_allow_clipped", True))
        box_ok = _box_anchor_visible if allow_clip else _box_inside_roi_strict
        candidates = []
        n_anchor = 0
        n_inside = 0
        n_clipped = 0
        for (label, cid, x1, y1, x2, y2, conf) in boxes:
            if label not in tracks and str(cid) not in tracks:
                continue
            n_anchor += 1
            if not box_ok(x1, y1, x2, y2, fw, fh):
                continue
            if not _box_inside_roi_strict(x1, y1, x2, y2, fw, fh):
                n_clipped += 1
            else:
                n_inside += 1
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            candidates.append((area, x1, y1, x2, y2, conf, label))
        if not candidates:
            if n_anchor:
                if allow_clip and n_clipped:
                    _det_log(f"{prefix} {n_anchor} anchor(s) visible=0 "
                             f"({fw}x{fh} allow_clip={allow_clip})")
                else:
                    _det_log(f"{prefix} {n_anchor} anchor(s) but 0 fully inside ROI "
                             f"({fw}x{fh} inset>={inset}px) — skip edge/clipped boxes")
            elif boxes:
                try:
                    self.log(f"[box] {len(boxes)} detections but no anchor in {tracks}")
                except Exception:
                    pass
            return None
        best = None
        lock = getattr(self, "_center_target_lock", None)
        center_mode = bool(getattr(self, "_center_lock_mode", False))
        if lock is not None:
            import time
            if time.time() > lock.get("until", 0):
                self._center_target_lock = None
                lock = None
        if lock is not None:
            lock_label = self._base_anchor_label(lock.get("label", ""))
            x0, y0 = getattr(self, "_last_roi_offset", (0, 0))
            lb = lock["bbox"]
            pl = getattr(self, "_center_probe_lock", None)
            frozen_roi = getattr(pl, "frozen_ref_bbox_roi", None) if pl else None
            if frozen_roi is not None:
                lock_bbox_roi = frozen_roi
            else:
                lock_bbox_roi = (lb[0] - x0, lb[1] - y0, lb[2] - x0, lb[3] - y0)
            same = [c for c in candidates if self._base_anchor_label(c[6]) == lock_label]
            if same:
                iou_min = float(SETTINGS.get("center_lock_iou_min", 0.15))
                best = max(same, key=lambda c: (
                    AnchorIoUTracker._iou(lock_bbox_roi, tuple(c[1:5])), c[0]))
                iou = AnchorIoUTracker._iou(lock_bbox_roi, tuple(best[1:5]))
                if iou < iou_min:
                    _det_log(f"CENTER lock miss iou={iou:.2f}<{iou_min:.2f} label={lock_label}")
                    return None
                lock["bbox"] = (best[1] + x0, best[2] + y0, best[3] + x0, best[4] + y0)
                lock["area"] = best[0]
                _det_log(f"CENTER lock hold {best[6]} area={best[0]:.0f} iou={iou:.2f}")
            else:
                _det_log(f"CENTER lock {lock_label} lost ({len(candidates)} other anchors)")
                return None
        elif center_mode:
            return None
        else:
            area_max = max(c[0] for c in candidates)
            frac = float(SETTINGS.get("anchor_area_pool_frac", 0.92))
            pool = [c for c in candidates if c[0] >= area_max * frac] or candidates
            best = max(pool, key=lambda t: t[0])
            if SETTINGS.get("use_byte_track", True):
                self._anchor_tracker.annotate_pick(best, fw, fh, candidates)
            elif hasattr(self._anchor_tracker, "annotate_pick"):
                self._anchor_tracker.annotate_pick(best)
        if best is None:
            return None
        area, x1, y1, x2, y2, conf, label = best
        sub_boxes = []
        m = int(SETTINGS.get("clip_margin", 3))
        push = float(SETTINGS.get("clip_push_frac", 0.30))
        margin = float(SETTINGS.get("sub_box_anchor_margin", 0.05))
        ax1, ay1, ax2, ay2 = x1, y1, x2, y2
        mw = (ax2 - ax1) * margin
        mh = (ay2 - ay1) * margin
        ax1 -= mw; ay1 -= mh; ax2 += mw; ay2 += mh
        for (sl, sc, sx1, sy1, sx2, sy2, scf) in boxes:
            if sl not in overlay_allowed or sl == label:
                continue
            if not _box_inside_roi_strict(sx1, sy1, sx2, sy2, fw, fh):
                continue
            scx = (sx1 + sx2) * 0.5
            scy = (sy1 + sy2) * 0.5
            if not (ax1 <= scx <= ax2 and ay1 <= scy <= ay2):
                continue
            sub_boxes.append((sx1, sy1, sx2, sy2, sl, scf))
        dx, dy = anchor_center_offset(x1, y1, x2, y2, fw, fh, label=label)
        bw = max(0.0, x2 - x1); bh = max(0.0, y2 - y1)
        cx = (x1 + x2) / 2.0; cy = (y1 + y2) / 2.0
        ratio = bw / bh if bh > 0 else 0.0
        ratio_hw = bh / bw if bw > 0 else 0.0
        clip_l = x1 <= m;        clip_r = x2 >= fw - m
        clip_t = y1 <= m;        clip_b = y2 >= fh - m
        clipped = ""
        if clip_l and not clip_r: clipped += "L"
        elif clip_r and not clip_l: clipped += "R"
        if clip_t and not clip_b: clipped += "T"
        elif clip_b and not clip_t: clipped += "B"

        ratio_clip = ""
        rf = float(SETTINGS.get("ratio_clip_frac", 0.0) or 0.0)
        near_l = x1 <= m * 3
        near_r = x2 >= fw - m * 3
        near_t = y1 <= m * 3
        near_b = y2 >= fh - m * 3
        if rf > 0 and not clipped:
            cr = SETTINGS.get("class_ratios") or {}
            rng = cr.get(label)
            if rng and ratio > 0 and ratio < float(rng[0]) * rf and (near_l or near_r):
                if near_r or cx >= fw / 2.0:
                    ratio_clip = "R"
                else:
                    ratio_clip = "L"
        if rf > 0 and not clipped and "T" not in clipped and "B" not in clipped:
            hr = (SETTINGS.get("class_ratios_hw") or {}).get(label)
            if hr and ratio_hw > 0 and ratio_hw < float(hr[0]) * rf and (near_t or near_b):
                if near_b or cy >= fh / 2.0:
                    ratio_clip += "B"
                elif near_t or cy < fh / 2.0:
                    ratio_clip += "T"

        try:
            self.log(
                f"[box] {label} conf={conf:.3f} area={area:.0f} "
                f"ratio(W/H)={ratio:.2f} ratio(H/W)={ratio_hw:.2f} "
                f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) "
                f"邊距 L={x1:.0f} R={fw-x2:.0f} T={y1:.0f} B={fh-y2:.0f} "
                f"center=({cx:.0f},{cy:.0f}) frame=({fw}x{fh})"
                + (f" 觸邊切={clipped}" if clipped else "")
                + (f" 比例切={ratio_clip}" if ratio_clip else "")
            )
        except Exception:
            pass

        tag = f"{prefix}:{label}"
        if clipped:
            tag += f"[clip-{clipped}]"
        if ratio_clip:
            tag += f"[hint-{ratio_clip}]"
        tid = getattr(self._anchor_tracker, "track_id", 0)
        if tid:
            tag += f"[id={tid}]"
        if n_clipped and not _box_inside_roi_strict(x1, y1, x2, y2, fw, fh) and not clipped:
            _det_log(f"{prefix} anchor {label} near edge (show with clip/hint)")
        return dx, dy, conf, tag, (x1, y1, x2, y2), sub_boxes

    def _attach_rotation(self, frame_full, bbox, label=None):
        """在完整畫面座標的 bbox 上估計旋轉角,回傳 (angle, corners, method) 或 None。"""
        if not bbox:
            return None
        est = estimate_box_rotation_best(frame_full, bbox, label=label)
        if est is None:
            return None
        return (est[0], est[1], est[2])

    def _rfdetr_match(self, frame_bgr):
        """用 RF-DETR(使用者既有 nmosv8 pipeline / torch)找目標框中心相對畫面中心的偏移。
        回傳 (dx_px, dy_px, score, label),格式同 _best_match;找不到回 None。"""
        mp = SETTINGS.get("model_path")
        if not mp:
            self.log("[RF-DETR] model_path not set (fill .pth weight path in (2)-2)"); return None
        try:
            model = _load_rfdetr(mp, SETTINGS.get("rfdetr_model_type", "small"),
                                 SETTINGS.get("rfdetr_predict_py"),
                                 SETTINGS.get("rfdetr_src"))
        except Exception as e:
            self.log(f"[RF-DETR] model load failed (run with rfdetrv41121 env): {e}")
            return None
        frame_full = frame_bgr
        frame_bgr, x0, y0 = _crop_center_roi(frame_bgr)
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # rfdetr 吃 RGB
            det = model.predict(rgb, threshold=float(SETTINGS.get("yolo_conf", 0.5)))
        except Exception as e:
            self.log(f"[RF-DETR] inference failed: {e}"); return None
        if det is None or len(det) == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        key = _rfdetr_cache_key(mp, SETTINGS.get("rfdetr_model_type", "small"),
                                SETTINGS.get("rfdetr_predict_py"), SETTINGS.get("rfdetr_src"))
        names = _rfdetr_class_names(model, key)
        boxes = []
        for i in range(len(det)):
            cid  = int(det.class_id[i]); conf = float(det.confidence[i])
            label = names[cid] if (names and 0 <= cid < len(names)) else str(cid)
            x1, y1, x2, y2 = (float(v) for v in det.xyxy[i])
            boxes.append((label, cid, x1, y1, x2, y2, conf))
        result = self._pick_track_box(boxes, fw, fh, "rfdetr")
        if result is None:
            if boxes:
                mc = max(b[6] for b in boxes)
                _det_log(f"RF-DETR raw={len(boxes)} max_conf={mc:.3f} no_anchor thr="
                         f"{float(SETTINGS.get('yolo_conf', 0.25))}")
            return None
        dx, dy, conf, tag, bbox, sub_boxes = result
        track_label = tag.split(":", 1)[-1].split("[", 1)[0]
        if bbox and (x0 or y0):
            bx1, by1, bx2, by2 = bbox
            bbox = (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)
            sub_boxes = [(a + x0, b + y0, c + x0, d + y0, lb, cf)
                         for a, b, c, d, lb, cf in sub_boxes]
        rot = self._deskew_rot_from_boxes(frame_full, boxes, x0, y0, bbox, track_label)
        self._last_boxes_roi = list(boxes)
        self._last_roi_offset = (int(x0), int(y0))
        return dx, dy, conf, tag, bbox, sub_boxes, rot

    def _deskew_rot_from_boxes(self, frame_full, boxes_roi, x0, y0, anchor_bbox, track_label):
        """deskew 角:優先錨點框(與早期版本一致、較準),多類加權僅作備援。"""
        if anchor_bbox:
            est = self._attach_rotation(frame_full, anchor_bbox, label=track_label)
            if est:
                _det_log(f"DESKEW rot anchor={track_label} method={est[2]} raw={est[0]:.2f}")
                return (est[0], est[1], est[2], track_label)
        fh, fw = frame_full.shape[:2]
        boxes_g = [(lb, cid, x1 + x0, y1 + y0, x2 + x0, y2 + y0, cf)
                   for (lb, cid, x1, y1, x2, y2, cf) in boxes_roi]
        w = estimate_deskew_weighted(frame_full, boxes_g, fw, fh)
        if w is not None:
            corr, corners, method, dlbl = w[0], w[1], w[2], w[3]
            _det_log(f"DESKEW rot fallback weighted={dlbl} method={method} raw={corr:.2f}")
            return (corr, corners, method, dlbl)
        return None

    def _onnx_match(self, frame_bgr):
        """(v6.2)用 onnxruntime-gpu 跑匯出的 RF-DETR ONNX,輸出同 _rfdetr_match 格式。
        前處理(resize+ImageNet 正規化)與後處理(sigmoid->topk->cxcywh->xyxy)以 numpy 複刻
        原 pipeline,精度與 torch fp32 相同,但走 CUDA EP 更快。"""
        import numpy as np
        onnx_path = SETTINGS.get("onnx_path")
        if not onnx_path or not os.path.exists(onnx_path):
            self.log("[ONNX] onnx_path not set (run export_rfdetr_onnx.py to make .onnx)"); return None
        try:
            sess = _load_onnx_session(onnx_path, _onnx_providers_resolve())
        except Exception as e:
            self.log(f"[ONNX] session build failed (needs onnxruntime-gpu): {e}"); return None
        frame_full = frame_bgr
        frame_bgr, x0, y0 = _crop_center_roi(frame_bgr)
        fh, fw = frame_bgr.shape[:2]
        # 解析度取 ONNX 輸入(匯出時固定);動態則退回 rfdetr_res 或 512
        from align.detection.verify import _onnx_input_resolution
        res = _onnx_input_resolution(sess)
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rs = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LINEAR)
            rs = (rs - np.array(_IMAGENET_MEAN, np.float32)) / np.array(_IMAGENET_STD, np.float32)
            inp = np.ascontiguousarray(rs.transpose(2, 0, 1)[None])   # 1,3,res,res
            iname = sess.get_inputs()[0].name
            onames = [o.name for o in sess.get_outputs()]   # ['dets','labels']
            dets, logits = sess.run(onames, {iname: inp})
        except Exception as e:
            self.log(f"[ONNX] inference failed: {e}"); return None
        # 後處理(複刻 PostProcess):sigmoid -> topk(num_select) -> cxcywh->xyxy -> 還原像素
        prob = 1.0 / (1.0 + np.exp(-logits[0]))           # [N,C]
        C = prob.shape[1]
        ns = min(int(SETTINGS.get("onnx_num_select", 300)), prob.size)
        flat = prob.reshape(-1)
        idx = np.argpartition(flat, -ns)[-ns:]
        scores = flat[idx]; qb = idx // C; lab = idx % C
        cx, cy, bw, bh = dets[0, :, 0], dets[0, :, 1], dets[0, :, 2], dets[0, :, 3]
        x1 = (cx - bw / 2) * fw; y1 = (cy - bh / 2) * fh
        x2 = (cx + bw / 2) * fw; y2 = (cy + bh / 2) * fh
        thr = float(SETTINGS.get("yolo_conf", 0.25))
        names = _onnx_class_names()
        boxes = []
        for k in range(ns):
            if scores[k] <= thr:
                continue
            q = int(qb[k]); cid = int(lab[k])
            label = names[cid] if (names and 0 <= cid < len(names)) else str(cid)
            boxes.append((label, cid, float(x1[q]), float(y1[q]),
                          float(x2[q]), float(y2[q]), float(scores[k])))
        if not boxes:
            _det_log(f"ONNX raw=0 roi={fw}x{fh} thr={thr}")
            return None
        max_conf = max(b[6] for b in boxes)
        result = self._pick_track_box(boxes, fw, fh, "rfdetr_onnx")
        if result is None:
            _det_log(f"ONNX raw={len(boxes)} max_conf={max_conf:.3f} no_anchor "
                     f"labels={[b[0] for b in boxes[:5]]} thr={thr}")
            return None
        dx, dy, conf, tag, bbox, sub_boxes = result
        track_label = tag.split(":", 1)[-1].split("[", 1)[0]
        if bbox and (x0 or y0):
            bx1, by1, bx2, by2 = bbox
            bbox = (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0)
            sub_boxes = [(a + x0, b + y0, c + x0, d + y0, lb, cf)
                         for a, b, c, d, lb, cf in sub_boxes]
        rot = self._deskew_rot_from_boxes(frame_full, boxes, x0, y0, bbox, track_label)
        self._last_boxes_roi = list(boxes)
        self._last_roi_offset = (int(x0), int(y0))
        return dx, dy, conf, tag, bbox, sub_boxes, rot

    def measure_centerlines_on_frame(self, frame_bgr, anchor_bbox=None, deskew_ctx=None):
        """AF+deskew+置中完成後:在 deskew 黃框影像上量測中心線。"""
        boxes = getattr(self, "_last_boxes_roi", None)
        if not boxes or frame_bgr is None:
            return None, "no cached detections"
        x0, y0 = getattr(self, "_last_roi_offset", (0, 0))
        boxes_g = [(lb, cid, x1 + x0, y1 + y0, x2 + x0, y2 + y0, cf)
                   for (lb, cid, x1, y1, x2, y2, cf) in boxes]
        try:
            from scripts.centerline_measure import measure_centerlines
        except Exception:
            import importlib.util
            _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            _p = os.path.join(_root, "scripts", "centerline_measure.py")
            if not os.path.isfile(_p):
                return None, f"centerline script missing: {_p}"
            _spec = importlib.util.spec_from_file_location("centerline_measure", _p)
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            measure_centerlines = _mod.measure_centerlines
        if deskew_ctx and deskew_ctx.get("mode") == "deskew":
            frame_m = deskew_view_frame(frame_bgr, deskew_ctx)
            boxes_m = map_boxes_to_view(boxes_g, deskew_ctx)
            anchor_m = map_bbox_to_view(anchor_bbox, deskew_ctx) if anchor_bbox else None
        else:
            frame_m, boxes_m, anchor_m = frame_bgr, boxes_g, anchor_bbox
        offsets, img = measure_centerlines(frame_m, boxes_m, anchor_bbox=anchor_m)
        return offsets, img

    def _closed_loop_center(self, max_iter=4, tol_px=3.0, gain=0.7):
        # 只有 template 後端才需要載入模板;yolo/rfdetr/rfdetr_onnx 用模型不需模板
        if SETTINGS.get("detector") in (None, "template") and not self.templates:
            self.log("[closed-loop] no template, skip centering (press Live match to load templates)")
            return
        try:
            probe = 25
            g0 = _gray(self._get_frame()); b0 = self._best_match(g0)
            if b0 is None:
                self.log("[closed-loop] template not found, skip"); return
            self._execute_delta(probe, 0); time.sleep(0.3)
            bx = self._best_match(_gray(self._get_frame()))
            self._execute_delta(0, probe); time.sleep(0.3)
            by = self._best_match(_gray(self._get_frame()))
            self._execute_delta(-probe, -probe); time.sleep(0.3)
            spx_x = probe / ((bx[0]-b0[0]) or 1e-6)
            spx_y = probe / ((by[1]-b0[1]) or 1e-6)
            for it in range(max_iter):
                b = self._best_match(_gray(self._get_frame()))
                if b is None:
                    break
                dxp, dyp, sc, label, _bbox, _sub, _rot = _unpack_overlay(b)
                mag = (dxp*dxp + dyp*dyp) ** 0.5
                self.log(f"[closed-loop] iter{it} {label} offset=({dxp:+.0f},{dyp:+.0f})px sc={sc:.2f}")
                if mag <= tol_px:
                    self.log(f"[closed-loop] centered [OK] {label}"); return
                self._execute_delta(gain*dxp*spx_x, gain*dyp*spx_y); time.sleep(0.3)
        except Exception as e:
            self.log(f"[closed-loop] centering skipped: {e}")

    def center_from_overlay(self, dx_px, dy_px, tol_px=5.0, gain=0.85, *, pause_deskew=True):
        """依偵測偏移單次置中(手動確認用,不連續閉環)。"""
        if self.jig is None:
            raise RuntimeError("motor not connected")
        if pause_deskew:
            pause_deskew_updates(6.0)
            self.log("[center] deskew updates paused 6s during XY move")
        dx_px = float(dx_px)
        dy_px = float(dy_px)
        mag = (dx_px * dx_px + dy_px * dy_px) ** 0.5
        if mag <= tol_px:
            self.log(f"[center] OK offset=({dx_px:+.0f},{dy_px:+.0f})px")
            return True
        g = self._center_gain(mag, gain)
        sign_x, sign_y = self._center_signs()
        steps_x, steps_y, off_mx, off_my = self._motor_steps_from_image_offset(
            dx_px, dy_px, pps_x=0.0, pps_y=0.0, sign_x=sign_x, sign_y=sign_y,
            gain=g, use_step_scale=True,
        )
        steps_x, steps_y = (
            self._clamp_center_steps(off_mx, steps_x, tol_px, sign_x),
            self._clamp_center_steps(off_my, steps_y, tol_px, sign_y),
        )
        motor = self._center_motor_dirs(steps_x, steps_y)
        _det_log(f"CENTER cfg gain={g:.2f} negate=({sign_x:+d},{sign_y:+d}) "
                 f"swap={bool(SETTINGS.get('axis_swap'))}")
        self.log(f"[center] offset=({dx_px:+.0f},{dy_px:+.0f})px "
                 f"gain={g:.2f} motor={motor} "
                 f"→ X={steps_x:+.1f} Y={steps_y:+.1f} steps "
                 f"@ {int(SETTINGS.get('center_motor_speed_us', 11000))}µs")
        _det_log(f"CENTER move offset=({dx_px:+.0f},{dy_px:+.0f}) motor={motor} "
                 f"steps=({steps_x:+.1f},{steps_y:+.1f})")
        prev_spd = self._apply_center_speed()
        try:
            self._execute_delta(steps_x, steps_y)
        finally:
            self._restore_jig_speed(prev_spd)
        return False

    def _geometric_center_parts(self, parts, frame_bgr, deskew_ctx=None):
        """bbox 中心 vs view 中心(deskew 黃框或全畫面),不用 clip 啟發式。"""
        if parts is None or frame_bgr is None:
            return parts
        dx, dy, score, label, bbox, sub, rot = parts
        if bbox is None:
            return parts
        gdx, gdy = geom_offset_in_view(bbox, frame_bgr, deskew_ctx)
        return gdx, gdy, score, label, bbox, sub, rot

    def _resolve_pps_initial(self):
        """px/step：優先 daemon 探針快取，其次 config step_scale。"""
        sx0, sy0 = self._center_step_scales()
        def_px = 1.0 / sx0 if sx0 else 1.67
        pps_x = SETTINGS.get("center_pps_x")
        pps_y = SETTINGS.get("center_pps_y")
        return (
            float(pps_x) if pps_x is not None else def_px,
            float(pps_y) if pps_y is not None else def_px,
        )

    def auto_center_platform(self, overlay_getter=None, *, frame_getter=None,
                             max_iter=None, tol_px=None,
                             gain=0.85, settle_s=0.55, initial_overlay=None,
                             deskew_ctx_getter=None):
        """全自動 XY 置中:鎖定最大物件,閉環『量測→移動→再量測』。
        每軸自我學習方向(sign)與每步位移(px/step);若某軸偏移沒變小就翻轉方向,
        每次只走偏移的 COVER(欠步)以保證單調收斂、不過衝。"""
        import time
        if self.jig is None:
            raise RuntimeError("motor not connected")
        max_iter = int(max_iter or SETTINGS.get("auto_center_iters", 20))
        tol_px = float(tol_px if tol_px is not None else SETTINGS.get("auto_center_tol_px", 5.0))
        lock_secs = float(SETTINGS.get("center_lock_secs", 60.0))
        pause_deskew_updates(6.0 + max_iter * settle_s)
        SETTINGS["deskew_freeze_display"] = True
        det = SETTINGS.get("detector", "rfdetr_onnx")
        thr = float(SETTINGS.get("yolo_conf", 0.25))
        pps_x, pps_y = self._resolve_pps_initial()
        pps_ema = float(SETTINGS.get("center_pps_ema_alpha", 0.4))
        sign_x, sign_y = self._center_signs()
        axis_swap = bool(SETTINGS.get("axis_swap"))
        try:
            from align.motor.center_cal import center_cal_get
            _cal = center_cal_get()
            if _cal.get("ok") and not (_cal.get("x_measured") and _cal.get("y_measured")):
                _xw = "OK" if _cal.get("x_measured") else "未量測"
                _yw = "OK" if _cal.get("y_measured") else "未量測"
                self.log(f"[center] WARN partial cal: X={_xw} Y={_yw} "
                         f"(未量測軸用 center_negate 預設 sign)")
                _det_log(f"CENTER partial_cal X={_xw} Y={_yw}")
        except Exception:
            pass
        coord_mode = "deskew" if (deskew_ctx_getter and deskew_ctx_getter()) else "full"
        self.log(f"[center] auto loop up to {max_iter} iters tol={tol_px:.0f}px "
                 f"pps0=({pps_x:.2f},{pps_y:.2f})px/step lock={lock_secs:.0f}s "
                 f"coord={coord_mode} swap={axis_swap} "
                 f"speed={int(SETTINGS.get('center_motor_speed_us', 11000))}µs")
        _det_log(f"CENTER start jig={'OK' if self.jig is not None else 'NONE'} "
                 f"max_iter={max_iter} tol={tol_px:.0f} coord={coord_mode} "
                 f"swap={axis_swap}")
        miss_streak = 0
        MISS_LIMIT = 5
        prev_dx = prev_dy = None
        cmd_x = cmd_y = 0
        ok_result = False
        stable_iters = 0
        auto_flip = bool(SETTINGS.get("center_auto_flip", True))
        just_moved = False
        pre_move_mag = None
        init_parts = _unpack_overlay(initial_overlay) if initial_overlay else None
        frame0 = frame_getter() if frame_getter is not None else None
        if frame0 is None:
            self.log("[center] abort: no camera frame")
            _det_log("CENTER abort: no frame")
            center_status_set(active=False)
            SETTINGS["deskew_freeze_display"] = False
            return False
        ov_bbox = ov_lbl = None
        if init_parts and init_parts[4] is not None:
            ov_bbox, ov_lbl = init_parts[4], init_parts[3]
        if not self.begin_center_lock(
                frame0, det=det,
                overlay_bbox=ov_bbox, overlay_label=ov_lbl,
                deskew_ctx=None):
            self.log("[center] abort: could not lock anchor")
            _det_log(f"CENTER abort: anchor lock failed "
                     f"(need area>={self._center_min_lock_area():.0f})")
            center_status_set(active=False)
            SETTINGS["deskew_freeze_display"] = False
            return False
        self._center_lock_mode = True
        center_status_set(active=True, iter=0, max=max_iter, dx=0.0, dy=0.0,
                          label="", motor="", ok=False, done_until=0.0)
        try:
            for it in range(max_iter):
                frame = frame_getter() if frame_getter is not None else None
                dsk_ctx = deskew_ctx_getter() if deskew_ctx_getter else None
                ov = None
                if frame is not None:
                    try:
                        ov = self._match_for_center(frame, det=det)
                    except Exception as e:
                        self.log(f"[center] iter{it} detect err: {e}")
                elif overlay_getter is not None:
                    ov = overlay_getter()
                parts = self._center_measure_parts(frame, dsk_ctx, ov, thr)
                if frame is None:
                    miss_streak += 1
                    _det_log(f"CENTER iter{it} no frame ({miss_streak}/{MISS_LIMIT})")
                elif parts is None or parts[2] < thr:
                    miss_streak += 1
                    self.log(f"[center] iter{it} no/low detection ({miss_streak}/{MISS_LIMIT})")
                    if miss_streak >= MISS_LIMIT:
                        break
                    time.sleep(settle_s)
                    continue
                miss_streak = 0
                dx_px, dy_px, score, label, bbox, _sub, _rot = parts
                lbl = str(label)
                # Center on geometric bbox offset (matches purple vs yellow cross on preview)
                dx_px, dy_px = float(parts[0]), float(parts[1])
                jump_lim = float(SETTINGS.get("center_offset_jump_px", 80.0))
                if not just_moved:
                    if prev_dx is not None and abs(dx_px - prev_dx) > jump_lim:
                        self.log(f"[center] iter{it} skip offset jump X "
                                 f"{prev_dx:+.0f}→{dx_px:+.0f}")
                        _det_log(f"CENTER skip jump dx {prev_dx:+.0f}->{dx_px:+.0f}")
                        time.sleep(settle_s * 0.5)
                        continue
                    if prev_dy is not None and abs(dy_px - prev_dy) > jump_lim:
                        self.log(f"[center] iter{it} skip offset jump Y "
                                 f"{prev_dy:+.0f}→{dy_px:+.0f}")
                        _det_log(f"CENTER skip jump dy {prev_dy:+.0f}->{dy_px:+.0f}")
                        time.sleep(settle_s * 0.5)
                        continue
                just_moved = False
                mag = (dx_px * dx_px + dy_px * dy_px) ** 0.5

                # 移動後該軸偏移變大 → 只翻轉惡化的軸（避免 X/Y 連帶翻錯）
                if pre_move_mag is not None and (abs(cmd_x) >= 1 or abs(cmd_y) >= 1):
                    off_mx_chk = dy_px if axis_swap else dx_px
                    off_my_chk = dx_px if axis_swap else dy_px
                    prev_off_mx_chk = prev_dy if axis_swap else prev_dx
                    prev_off_my_chk = prev_dx if axis_swap else prev_dy
                    flipped = []
                    if (abs(cmd_x) >= 1 and prev_off_mx_chk is not None
                            and abs(off_mx_chk) > abs(prev_off_mx_chk) + max(6.0, abs(prev_off_mx_chk) * 0.15)):
                        sign_x = -sign_x
                        flipped.append(f"X->{sign_x:+d}")
                    if (abs(cmd_y) >= 1 and prev_off_my_chk is not None
                            and abs(off_my_chk) > abs(prev_off_my_chk) + max(6.0, abs(prev_off_my_chk) * 0.15)):
                        sign_y = -sign_y
                        flipped.append(f"Y->{sign_y:+d}")
                    if flipped:
                        self.log(
                            f"[center] iter{it} 發散 off=({dx_px:+.0f},{dy_px:+.0f}) "
                            f"翻轉 {' '.join(flipped)}")
                        _det_log(
                            f"CENTER diverge flip {' '.join(flipped)} "
                            f"off=({dx_px:+.0f},{dy_px:+.0f})")
                        stable_iters = 0
                    elif mag < pre_move_mag - 5.0:
                        stable_iters += 1
                    pre_move_mag = None

                prev_off_mx = prev_dy if axis_swap else prev_dx
                prev_off_my = prev_dx if axis_swap else prev_dy
                off_mx = dy_px if axis_swap else dx_px
                off_my = dx_px if axis_swap else dy_px

                # 移動後偏移變大 → 立刻翻轉該軸方向
                if prev_off_mx is not None and abs(cmd_x) >= 3:
                    if abs(off_mx) > abs(prev_off_mx) + max(6.0, abs(prev_off_mx) * 0.15):
                        sign_x = -sign_x
                        self.log(f"[center] motor-X 偏移變大({prev_off_mx:+.0f}→{off_mx:+.0f}) → 翻轉")
                        _det_log(f"CENTER flip motor-X sign -> {sign_x:+d}")
                if prev_off_my is not None and abs(cmd_y) >= 3:
                    if abs(off_my) > abs(prev_off_my) + max(6.0, abs(prev_off_my) * 0.15):
                        sign_y = -sign_y
                        self.log(f"[center] motor-Y 偏移變大({prev_off_my:+.0f}→{off_my:+.0f}) → 翻轉")
                        _det_log(f"CENTER flip motor-Y sign -> {sign_y:+d}")

                # 自我學習方向(穩定多輪後微調 pps)
                if auto_flip and stable_iters >= 2:
                    if prev_off_mx is not None and abs(cmd_x) >= 6:
                        worse_thr = max(8.0, abs(prev_off_mx) * 0.30)
                        if abs(off_mx) > abs(prev_off_mx) + worse_thr:
                            sign_x = -sign_x
                            self.log(f"[center] motor-X 偏移變大({prev_off_mx:+.0f}→{off_mx:+.0f}) → 翻轉方向")
                        else:
                            moved = abs(prev_off_mx - off_mx)
                            if moved >= 5.0:
                                pps_x = max(0.2, 0.5 * pps_x + 0.5 * (moved / abs(cmd_x)))
                    if prev_off_my is not None and abs(cmd_y) >= 6:
                        worse_thr = max(8.0, abs(prev_off_my) * 0.30)
                        if abs(off_my) > abs(prev_off_my) + worse_thr:
                            sign_y = -sign_y
                            self.log(f"[center] motor-Y 偏移變大({prev_off_my:+.0f}→{off_my:+.0f}) → 翻轉方向")
                        else:
                            moved = abs(prev_off_my - off_my)
                            if moved >= 5.0:
                                pps_y = max(0.2, 0.5 * pps_y + 0.5 * (moved / abs(cmd_y)))
                stable_iters += 1

                # EMA 微調 pps（不翻轉方向）
                if prev_off_mx is not None and abs(cmd_x) >= 4:
                    moved = abs(prev_off_mx - off_mx)
                    if moved >= 3.0:
                        meas = moved / abs(cmd_x)
                        pps_x = (1.0 - pps_ema) * pps_x + pps_ema * meas
                if prev_off_my is not None and abs(cmd_y) >= 4:
                    moved = abs(prev_off_my - off_my)
                    if moved >= 3.0:
                        meas = moved / abs(cmd_y)
                        pps_y = (1.0 - pps_ema) * pps_y + pps_ema * meas

                self.log(f"[center] iter{it} {label} offset=({dx_px:+.0f},{dy_px:+.0f}) "
                         f"mag={mag:.0f} pps=({pps_x:.2f},{pps_y:.2f}) sc={score:.2f}")
                if mag <= tol_px:
                    self.log(f"[center] OK after {it} iteration(s) "
                             f"(geom offset=({dx_px:+.0f},{dy_px:+.0f})px)")
                    _det_log(f"CENTER done geom=({dx_px:+.1f},{dy_px:+.1f})")
                    ok_result = True
                    break

                # ── 計算欠步移動量：offset × cover / pps（daemon 探針 pps/sign）────────
                off_mx = dy_px if axis_swap else dx_px
                off_my = dx_px if axis_swap else dy_px
                cover = self._center_cover_frac(off_mx, off_my)
                steps_x, steps_y, _, _ = self._motor_steps_from_image_offset(
                    dx_px, dy_px, pps_x=pps_x, pps_y=pps_y,
                    sign_x=sign_x, sign_y=sign_y,
                    cover_x=cover, cover_y=cover,
                )
                raw_x, raw_y = steps_x, steps_y
                steps_x = self._clamp_center_steps(off_mx, steps_x, tol_px, sign_x)
                steps_y = self._clamp_center_steps(off_my, steps_y, tol_px, sign_y)
                if abs(dx_px) <= tol_px:
                    steps_x = 0
                if abs(dy_px) <= tol_px:
                    steps_y = 0
                motor = self._center_motor_dirs(steps_x, steps_y)
                center_status_set(active=True, iter=it + 1, max=max_iter,
                                  dx=dx_px, dy=dy_px, label=str(label),
                                  motor=motor)
                geom_note = ""
                if bbox is not None and frame is not None:
                    gx, gy = geom_offset_in_view(bbox, frame, dsk_ctx)
                    geom_note = f" geom=({gx:+.0f},{gy:+.0f})"
                _det_log(f"CENTER move offset=({dx_px:+.0f},{dy_px:+.0f}) mag={mag:.0f}"
                         f"{geom_note} cover={cover:.2f} motor={motor} "
                         f"steps=({steps_x:+.0f},{steps_y:+.0f}) "
                         f"raw=({raw_x:+.0f},{raw_y:+.0f}) pps=({pps_x:.2f},{pps_y:.2f})")
                prev_dx, prev_dy = dx_px, dy_px
                cmd_x, cmd_y = int(round(steps_x)), int(round(steps_y))
                pre_move_mag = mag
                prev_spd = self._apply_center_speed()
                try:
                    self._execute_delta(steps_x, steps_y)
                except Exception as e:
                    self.log(f"[center] iter{it} move err: {e}")
                finally:
                    self._restore_jig_speed(prev_spd)
                just_moved = True
                time.sleep(settle_s)
        finally:
            if ok_result:
                lk = getattr(self, "_center_target_lock", None)
                if lk and lk.get("bbox"):
                    self._last_centered_anchor = {
                        "bbox": tuple(lk["bbox"]),
                        "label": lk.get("label"),
                        "until": time.time() + lock_secs,
                    }
                    _det_log(
                        f"CENTER anchor saved {lk.get('label')} "
                        f"bbox={lk['bbox']}")
            self.clear_center_lock()
            SETTINGS["deskew_freeze_display"] = False
            center_status_set(active=False, ok=ok_result,
                              done_until=time.time() + 4.0)
            self.log(f"[center] 結束: {'已置中 ✓' if ok_result else '未完成(可再按一次)'}")
        return ok_result
