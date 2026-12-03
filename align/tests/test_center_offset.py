#!/usr/bin/env python3
"""置中 offset 單元測試。"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from align.centering import compute_center_offset
from align.config import SETTINGS
from align.aligner import Aligner
from align.view_coords import anchor_center_offset


class _DummyAligner(Aligner):
  def __init__(self):
    pass


def test_axis_swap_maps_image_to_motor_steps():
    saved = SETTINGS.get("axis_swap")
    SETTINGS["axis_swap"] = True
    try:
        aln = _DummyAligner()
        sx, sy, off_mx, off_my = aln._motor_steps_from_image_offset(
            40.0, 30.0, pps_x=0.7, pps_y=0.35,
            sign_x=-1, sign_y=-1, cover_x=0.35, cover_y=0.35,
        )
        assert off_mx == 30.0 and off_my == 40.0
        assert sx < 0 and sy < 0
    finally:
        if saved is None:
            SETTINGS.pop("axis_swap", None)
        else:
            SETTINGS["axis_swap"] = saved


def test_no_swap_maps_image_axes_directly():
    saved = SETTINGS.get("axis_swap")
    SETTINGS["axis_swap"] = False
    try:
        aln = _DummyAligner()
        sx, sy, off_mx, off_my = aln._motor_steps_from_image_offset(
            40.0, 30.0, pps_x=0.7, pps_y=0.35,
            sign_x=-1, sign_y=-1, cover_x=0.35, cover_y=0.35,
        )
        assert off_mx == 40.0 and off_my == 30.0
    finally:
        if saved is None:
            SETTINGS.pop("axis_swap", None)
        else:
            SETTINGS["axis_swap"] = saved


def test_clip_tag_keeps_overlay_offset():
    parts = (-261.8, -146.2, 0.5, "rfdetr_onnx:nmos[clip-L]", (100, 100, 500, 400), [], None)
    dx, dy = compute_center_offset(parts, frame_bgr=None)
    assert abs(dx - (-261.8)) < 0.1, f"expected clip dx -261.8, got {dx}"
    assert abs(dy - (-146.2)) < 0.1, f"expected clip dy -146.2, got {dy}"


def test_no_clip_uses_overlay_when_no_frame():
    parts = (-20.0, 10.0, 0.5, "rfdetr_onnx:nmos", None, [], None)
    dx, dy = compute_center_offset(parts, frame_bgr=None)
    assert dx == -20.0 and dy == 10.0


def test_bbox_area():
    assert Aligner.bbox_area((0, 0, 100, 200)) == 20000.0
    assert Aligner.bbox_area(None) == 0.0


def test_anchor_offset_left_edge():
    """偏左大框 + 貼底時,offset 應與 overlay HIT 同量級(非幾何中心)。"""
    fw, fh = 991, 557
    # ROI 座標,模擬 log 中典型框
    x1, y1, x2, y2 = 138.0, 196.0, 668.0, 558.0
    dx, dy = anchor_center_offset(x1, y1, x2, y2, fw, fh, label="nmos")
    assert dx < -250, f"expected large negative dx, got {dx}"
    assert abs(dy - fh * 0.30) < 2.0, f"clip-B dy ~{fh*0.3}, got {dy}"


def test_phase_roi_lock_at_roi_center():
    import numpy as np
    from align.motor.center_cal import PhaseRoiLock, _phase_roi_precheck

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[400:680, 760:1160] = 128
    frame[500:580, 820:1100] = 200
    lock = PhaseRoiLock(frame)
    assert abs(lock.frozen_stable_full[0] - 959.5) < 1.0
    assert abs(lock.frozen_stable_full[1] - 539.5) < 1.0
    err, warns = _phase_roi_precheck(frame, log=lambda *_: None)
    assert err is None
    assert any("phase_roi" in w or "adaptive_patch" in w for w in warns)


def test_aggregate_axis_trials_median():
    from align.motor.center_cal import _aggregate_axis_trials

    trials = [
        {"pps": 0.70, "delta_px": 14.0},
        {"pps": 0.72, "delta_px": 14.4},
        {"pps": 0.68, "delta_px": 13.6},
    ]
    res = _aggregate_axis_trials(trials, probe_n=20)
    assert res["ok"]
    assert 0.68 <= res["pps"] <= 0.72
    assert res["kept"] >= 2


def test_aggregate_rejects_outlier():
    from align.motor.center_cal import _aggregate_axis_trials

    trials = [
        {"pps": 0.70, "delta_px": 14.0},
        {"pps": 0.71, "delta_px": 14.2},
        {"pps": 30.0, "delta_px": 600.0},
    ]
    res = _aggregate_axis_trials(trials, probe_n=20)
    assert res["ok"]
    assert res["pps"] < 2.0


def test_pps_sanity_rejects_high():
    from align.motor.center_cal import _pps_sanity_check

    err = _pps_sanity_check(30.0, 0.35, {"ok": True, "pps_x": 0.7, "pps_y": 0.35})
    assert err is not None
    assert "max" in err or "ratio" in err


def test_adaptive_shift_patch_prefers_texture():
    import numpy as np
    from align.motor.shift_measure import select_shift_patch_rect, texture_precheck_passes

    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(1)
    frame[300:480, 448:640] = rng.integers(30, 220, size=(180, 192, 3), dtype=np.uint8)
    rect, tex, meta = select_shift_patch_rect(frame)
    ok, _ = texture_precheck_passes(meta)
    assert tex > 20.0, f"expected textured patch, got {tex}"
    assert ok
    assert meta.get("source") in ("yellow_roi", "full_frame")
    assert rect[2] - rect[0] >= 32


def test_shift_measure_synthetic():
    import numpy as np
    from align.motor.shift_measure import (
        measure_shift_all, fuse_shift_estimates, shift_phase_hann,
    )

    rng = np.random.default_rng(0)
    base = rng.integers(40, 200, size=(128, 160), dtype=np.uint8).astype(np.float32)
    dx_true, dy_true = 5.5, -3.2
    M = np.float32([[1, 0, dx_true], [0, 1, dy_true]])
    try:
        import cv2
        shifted = cv2.warpAffine(base, M, (base.shape[1], base.shape[0]),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
    except ImportError:
        return
    est = shift_phase_hann(base, shifted)
    assert est is not None
    assert abs(est.dx - dx_true) < 0.6
    assert abs(est.dy - dy_true) < 0.6
    all_est = measure_shift_all(base, shifted)
    fused, _ = fuse_shift_estimates(all_est, axis="X")
    assert fused is not None
    assert fused.response > 0.02


def test_pps_sanity_skips_unmeasured_previous_axis():
    from align.motor.center_cal import _pps_sanity_check

    prev = {"ok": True, "pps_x": 0.78, "pps_y": 0.114,
            "x_measured": True, "y_measured": False}
    err = _pps_sanity_check(0.78, 1.029, prev, x_measured=False, y_measured=True)
    assert err is None


def test_pps_sanity_ignores_corrupt_previous():
    from align.motor.center_cal import _pps_sanity_check

    err = _pps_sanity_check(0.834, 0.114, {"ok": True, "pps_x": 30.746, "pps_y": 0.114},
                            x_measured=True, y_measured=False)
    assert err is None


def test_probe_steps_y_double_x():
    from align.motor.center_cal import _probe_steps_for_axis
    from align.config import SETTINGS

    saved = SETTINGS.get("center_probe_steps_y_mul")
    SETTINGS["center_probe_steps_y_mul"] = 2.0
    SETTINGS.pop("center_probe_steps_y", None)
    try:
        assert _probe_steps_for_axis("X", 20) == 20
        assert _probe_steps_for_axis("Y", 20) == 40
    finally:
        if saved is None:
            SETTINGS.pop("center_probe_steps_y_mul", None)
        else:
            SETTINGS["center_probe_steps_y_mul"] = saved


def test_probe_axis_order_y_first():
    from align.motor.center_cal import _probe_axis_order
    from align.config import SETTINGS

    saved = SETTINGS.get("center_probe_axis_order")
    try:
        SETTINGS["center_probe_axis_order"] = "y_first"
        assert _probe_axis_order() == ("Y", "X")
        SETTINGS["center_probe_axis_order"] = "x_first"
        assert _probe_axis_order() == ("X", "Y")
    finally:
        if saved is None:
            SETTINGS.pop("center_probe_axis_order", None)
        else:
            SETTINGS["center_probe_axis_order"] = saved


def test_cal_axis_summary_partial():
    from align.motor.center_cal import _build_cal_axis_summary, _cal_overall_summary_text

    result = {
        "ok": True,
        "axis_swap": True,
        "x_measured": True,
        "y_measured": False,
        "pps_x": 0.78,
        "pps_y": 0.114,
        "sign_x": -1,
        "sign_y": 1,
        "y_probe": {"error": "insufficient valid trials"},
    }
    s = _build_cal_axis_summary(result)
    assert s["X"]["ok"] is True
    assert s["X"]["motor"] == "V4"
    assert s["X"]["image_axis"] == "gdy"
    assert s["Y"]["ok"] is False
    assert s["Y"]["source"] == "previous"
    assert _cal_overall_summary_text(True, False) == "部分校正：X 成功、Y 失敗"


def test_is_focus_precheck_error():
    from align.motor.center_cal import _is_focus_precheck_error
    assert _is_focus_precheck_error("ROI texture too flat lap_var=6.4 < 20.0")
    assert not _is_focus_precheck_error("motor not connected")


def test_is_limit_probe_error():
    from align.motor.center_cal import _is_limit_probe_error
    assert _is_limit_probe_error("X 移動失敗:限位觸發 V4")
    assert not _is_limit_probe_error("motor not connected")


def test_apply_center_cal_partial_skips_y():
    from align.motor.center_cal import apply_center_cal_dict
    from align.config import SETTINGS

    saved = {k: SETTINGS.get(k) for k in (
        "center_pps_x", "center_pps_y", "center_sign_x", "center_sign_y")}
    try:
        apply_center_cal_dict({
            "ok": True,
            "x_measured": True,
            "y_measured": False,
            "pps_x": 0.78,
            "pps_y": 0.114,
            "sign_x": -1,
            "sign_y": 1,
        })
        assert SETTINGS.get("center_pps_x") == 0.78
        assert SETTINGS.get("center_sign_x") == -1
        assert "center_pps_y" not in SETTINGS or SETTINGS.get("center_pps_y") is None
        assert "center_sign_y" not in SETTINGS or SETTINGS.get("center_sign_y") is None
        from align.aligner import Aligner
        sx, sy = Aligner._center_signs()
        assert sx == -1
        assert sy == -1
    finally:
        for k, v in saved.items():
            if v is None:
                SETTINGS.pop(k, None)
            else:
                SETTINGS[k] = v


if __name__ == "__main__":
    test_clip_tag_keeps_overlay_offset()
    test_no_clip_uses_overlay_when_no_frame()
    test_axis_swap_maps_image_to_motor_steps()
    test_no_swap_maps_image_axes_directly()
    test_bbox_area()
    test_anchor_offset_left_edge()
    test_phase_roi_lock_at_roi_center()
    test_aggregate_axis_trials_median()
    test_aggregate_rejects_outlier()
    test_pps_sanity_rejects_high()
    test_shift_measure_synthetic()
    test_pps_sanity_ignores_corrupt_previous()
    test_probe_steps_y_double_x()
    test_probe_axis_order_y_first()
    test_cal_axis_summary_partial()
    test_is_focus_precheck_error()
    test_is_limit_probe_error()
    test_apply_center_cal_partial_skips_y()
    print("test_center_offset: OK")
