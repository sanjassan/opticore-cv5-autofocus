#!/usr/bin/env python3
"""0925 介面功能檢查(不碰硬體):演算法切換、全自動測試鈕、重設學習值、錯誤橫幅、結果顯示。
1001:加 1001 版演算法切換、遠近階梯測試鈕、以記憶真峰為基準的結果顯示(含疑似假峰)、重設時清記憶真峰。
用法:DISPLAY=:99 .venv/bin/python scripts/ui_func_check.py"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["USE_REAL_MOTOR"] = "0"
os.environ["AF_LEARN_PATH"] = "none"          # 不碰實機的學習值檔案
import tkinter as tk                          # noqa: E402
import camera_core                            # noqa: E402
camera_core.scan_cameras = lambda *a, **k: []
import ui.app as ui_app                       # noqa: E402
ui_app.scan_cameras = lambda *a, **k: []
from autofocus_controller import AutofocusController   # noqa: E402
from microscope_ui import MicroscopeApp                 # noqa: E402


def pump(root, sec):
    end = time.time() + sec
    while time.time() < end:
        root.update()
        time.sleep(0.02)


def main():
    pref = os.path.join(ROOT, "_ui_prefs.json")
    saved = open(pref, encoding="utf-8").read() if os.path.exists(pref) else None
    ok = True
    root = tk.Tk()
    cam = camera_core.CameraManager()
    af = AutofocusController(motor_ctrl=None)
    app = MicroscopeApp(root, cam, af, available_cameras=[])
    root.geometry("1854x1011+0+0")
    app._i18n.set_lang("zh")
    app._sync_lang_btn()
    pump(root, 3)

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'OK ' if cond else 'NG '} {name} {detail}")

    print("演算法切換:")
    for name, direct in (("hybrid12", False), ("peakstop", True), ("golden", True), ("hybridhz", True),
                         ("peakstop3", True), ("golden3", True), ("hybridhz3", True), ("peakstop3f", True),
                         ("hybridhz3f", True), ("peakstop4f", True), ("hybridhz4x", True), ("hybridhz4", True),
                         ("hybridhz4f", True)):
        app.cb_algo.set(name)
        app._switch_algo(name)
        pump(root, 0.3)
        feed = os.environ.get("FOCUS_EVERY_N_FRAMES")
        check(f"→ {name}", app.af.ALGO == name and bool(app._af_direct) == direct and
              (cam.on_focus is not None) == direct and feed == ("1" if direct else "3"),
              f"(ALGO={app.af.ALGO} 直送={app._af_direct} FOCUS_EVERY={feed} "
              f"sync_move={'OK' if app.af.sync_move_fn else 'None'} 回呼={'OK' if app.af.on_state_change else 'None'})")
    print("對焦中不能切換:")
    app.af.enabled = True
    app._switch_algo("segment")
    check("對焦中拒絕切換", app.af.ALGO == "hybridhz4f" and app.cb_algo.get() == "hybridhz4f")
    app.af.enabled = False
    print("重設學習值:")
    app.af._lat, app.af._w_est, app.af._dir_prior = 0.9, 999.0, -1
    app.af._mem_peak, app.af._mem_miss = 1690.0, 1
    app._reset_learned()
    check("恢復預設", abs(app.af._lat - 0.05) < 1e-9 and app.af._w_est == 470.0 and app.af._dir_prior == 1,
          f"(延遲 {app.af._lat} 峰寬 {app.af._w_est} 方向 {app.af._dir_prior})")
    check("清掉記憶真峰", app.af._mem_peak is None and app.af._mem_miss == 0, f"(記憶 {app.af._mem_peak})")
    print("錯誤橫幅:")
    app._show_error_banner("[!] ERROR: SPD TOO LOW")
    pump(root, 0.5)
    check("顯示中", app._err_banner.winfo_ismapped(), f"「{app._err_banner._i18n_disp}」")
    print("結果顯示:")
    app.af.last_result = {"reason": "converged", "start": 5.6, "final": 1731.0, "best": 1745.0, "sec": 5.9,
                          "cycle": 1, "n": 1}
    app.af.last_peak_z = 12345.0
    app.af._z = 12345.0
    pump(root, 1.0)
    check("結果", "1731" in str(app.lbl_af_result._i18n_disp), f"「{app.lbl_af_result._i18n_disp}」")
    check("Z", "12345" in str(app.lbl_af_z._i18n_disp), f"「{app.lbl_af_z._i18n_disp}」")
    app.af.last_result = {"reason": "converged", "start": 2.1, "final": 1690.0, "best": 1690.0, "sec": 13.1,
                          "cycle": 1, "n": 1, "mem": 1700.0, "suspect": False}
    pump(root, 1.0)
    check("結果(記憶真峰基準)", "記憶真峰的 99%" in str(app.lbl_af_result._i18n_disp), f"「{app.lbl_af_result._i18n_disp}」")
    app.af.last_result = {"reason": "suspect peak", "start": 2.3, "final": 207.0, "best": 208.0, "sec": 14.4,
                          "cycle": 1, "n": 1, "mem": 1690.0, "suspect": True}
    pump(root, 1.0)
    check("結果(疑似假峰)", "疑似假峰" in str(app.lbl_af_result._i18n_disp) and "12%" in str(app.lbl_af_result._i18n_disp),
          f"「{app.lbl_af_result._i18n_disp}」")
    from PIL import ImageGrab
    out = os.path.join(ROOT, "_ui_check_func_zh.png")
    ImageGrab.grab(xdisplay=os.environ.get("DISPLAY"), bbox=(0, 0, 1854, 1011)).save(out)
    print(f"  截圖 {out}")
    print("全自動測試鈕(模擬模式,不會動馬達):")
    app._start_autotest()
    pump(root, 2.0)
    check("已啟動 5 次", app.af.enabled and app.af.autotest_n == 5, f"(enabled={app.af.enabled} n={app.af.autotest_n})")
    pump(root, 1.0)
    check("進度顯示", "全自動測試" in str(app.lbl_af_result._i18n_disp), f"「{app.lbl_af_result._i18n_disp}」")
    app._toggle_af()                              # 停止
    pump(root, 1.0)
    check("可停止", not app.af.enabled)
    print("測試進度格(位置 B,模擬 3 次結果):")
    app.cb_pos.set("B")
    app._tally_clear()
    for lr in ({"reason": "converged", "final": 2280.0, "mem": 2300.0, "side": "Z-", "dclass": "far", "sec": 11.0,
                "best": 2280.0, "start": 2.4},
               {"reason": "converged", "final": 2290.0, "mem": 2300.0, "side": "Z-", "dclass": "far", "sec": 11.0,
                "best": 2290.0, "start": 2.4},
               {"reason": "FAIL no peak", "final": 2.1, "mem": 2300.0, "sec": 93.0, "best": 2.1, "start": 1.8}):
        app.af.last_result = lr
        pump(root, 0.7)
    check("進度格", app.lbl_tally[("Z-", "far")]._i18n_disp in ("2/2",) or app.lbl_tally[("Z-", "far")].cget("text") == "2/2",
          f"「Z− 遠 = {app.lbl_tally[('Z-', 'far')].cget('text')}」")
    check("沒找到", "1" in str(app.lbl_tally_fail.cget("text")), f"「{app.lbl_tally_fail._i18n_disp}」")
    app._tally_clear()
    app.cb_pos.set("A")
    print("開始對焦鈕(寫 [OP] 位置):")
    app.btn_af_test.invoke()
    pump(root, 1.5)
    check("已啟動", app.af.enabled, f"(enabled={app.af.enabled})")
    app._toggle_af()
    pump(root, 1.0)
    print("遠近階梯測試鈕(模擬模式,不會動馬達):")
    app._start_ladder()
    pump(root, 2.0)
    check("已啟動階梯", app.af.enabled and app.af.autotest_mode == "ladder" and app.af.autotest_n == 9,
          f"(enabled={app.af.enabled} mode={app.af.autotest_mode} n={app.af.autotest_n})")
    pump(root, 1.0)
    check("階梯進度顯示", "遠近階梯測試 1/9" in str(app.lbl_af_result._i18n_disp), f"「{app.lbl_af_result._i18n_disp}」")
    app._toggle_af()
    pump(root, 1.0)
    check("階梯可停止", not app.af.enabled)
    app._switch_algo("hybridhz")
    pump(root, 0.3)
    app._start_ladder()
    pump(root, 0.5)
    check("0925 版不能做階梯", not app.af.enabled and "1005" in str(app.status_var.get()),
          f"「{app.status_var.get()}」")
    app._switch_algo("hybridhz4f")
    pump(root, 0.3)
    bad = app._i18n.report_overflow(root)
    check("沒有文字被切掉", not bad, str(bad[:5]))
    root.destroy()
    if saved is None:
        os.path.exists(pref) and os.remove(pref)
    else:
        open(pref, "w", encoding="utf-8").write(saved)
    print("全部通過" if ok else "有項目未通過")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
