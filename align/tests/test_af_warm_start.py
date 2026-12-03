#!/usr/bin/env python3
"""0919:warm start 改相對門檻——起點雖 ≥102 但遠低於實測峰值時,不可跳過搜尋。

情境取自 0918 log:樣品真峰約 1100,多次起點 110~340 卻被判「已在焦區」而卡住。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from align.af.controller import AutofocusController, AutofocusState, FOCUS_GOOD_MIN


def _new_af():
    af = AutofocusController(motor_ctrl=None)
    af._sync_z_move_units = lambda *a, **k: None
    af._open_log = lambda: None          # 測試不寫 _autofocus_logs
    af._close_log = lambda: None
    return af


def _first_eval(af, score):
    """模擬單趟重按後第一個評分點,回傳是否走了 warm start(跳過搜尋)。"""
    af.start(passes=1)
    af._do_coarse(score)
    return af.state == AutofocusState.FINE_TUNE or af._climb_active


def test_no_ref_peak_always_full_search():
    af = _new_af()
    assert af._warm_ref_peak == 0.0
    assert not _first_eval(af, 172.3)           # 0918 16:29:06 的起點,舊版會 warm
    assert af._coarse_scan and len(af._coarse_scan) == 1  # 進入 ±probe 探測


def test_blurry_start_below_ref_peak_searches():
    af = _new_af()
    af._log_done_summary(1102.9, "fine converged")   # 0918 15:53:14 實測峰
    assert af._warm_ref_peak >= 1102.9
    for s in (118.6, 172.3, 333.9, 900.0):          # 皆 < 1102.9×0.85 ≈ 937
        assert not _first_eval(af, s), f"score {s} 不該 warm"


def test_near_ref_peak_still_warm_starts():
    af = _new_af()
    af._log_done_summary(1102.9, "fine converged")
    assert _first_eval(af, 1050.0)                    # 已近峰 → 維持原本的快速路徑


def test_ref_peak_survives_start_and_only_rises():
    af = _new_af()
    af._log_done_summary(1102.9, "fine converged")
    af.start(passes=1)
    assert af._warm_ref_peak >= 1102.9               # start() 不重置
    af._session_peak = 0.0
    af._log_done_summary(300.0, "fine converged")   # 卡在糊處的一趟不可拉低門檻
    assert af._warm_ref_peak >= 1102.9


def test_threshold_never_below_old_floor():
    af = _new_af()
    af._log_done_summary(50.0, "fine converged")    # 很暗的樣品
    assert not _first_eval(af, 90.0)                 # 仍需 ≥ FOCUS_GOOD_MIN×0.85
    assert FOCUS_GOOD_MIN * 0.85 > 90.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  ok  {name}")
    print("test_af_warm_start: OK")
