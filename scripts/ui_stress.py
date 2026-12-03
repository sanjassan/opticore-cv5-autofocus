#!/usr/bin/env python3
"""介面壓力測試(不碰硬體):假相機以 54 fps 送實機晶圓影像,走真正的相機迴圈 → 預覽 → 偵測 → 對焦取樣,
量整機/本程式 CPU、相機 fps、對焦取樣率、介面延遲、記憶體。

用法:DISPLAY=:99 AF_ALGO=hybridhz .venv/bin/python scripts/ui_stress.py [zh|en] [秒數]
"""
import glob
import os
import statistics
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["USE_REAL_MOTOR"] = "0"

import cv2                                  # noqa: E402
import psutil                               # noqa: E402
import tkinter as tk                        # noqa: E402
import camera_core                          # noqa: E402

FRAMES = [f for f in (cv2.imread(p) for p in sorted(glob.glob(os.path.join(ROOT, "captures", "centerline_*.jpg")))[:8])
          if f is not None]


class FakeCap:
    def __init__(self, fps=54.0):
        self.dt, self.t, self.i = 1.0 / fps, time.time(), 0

    def isOpened(self):
        return True

    def read(self):
        wait = self.t + self.dt - time.time()
        if wait > 0:
            time.sleep(wait)
        self.t = max(self.t + self.dt, time.time() - self.dt)
        self.i += 1
        return True, FRAMES[self.i % len(FRAMES)]

    def grab(self):
        return True

    def set(self, *a):
        return True

    def get(self, *a):
        return 0

    def release(self):
        pass


camera_core.scan_cameras = lambda *a, **k: [("0", "FakeCam 1920x1080")]
camera_core._try_open = lambda *a, **k: FakeCap()
camera_core._negotiate_capture_size = lambda *a, **k: (1920, 1080)
camera_core._device_busy = lambda *a, **k: False
import ui.app as ui_app                     # noqa: E402
ui_app.scan_cameras = camera_core.scan_cameras
from autofocus_controller import AutofocusController   # noqa: E402
from microscope_ui import MicroscopeApp                 # noqa: E402


def main():
    lang = sys.argv[1] if len(sys.argv) > 1 else "zh"
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 20
    pref = os.path.join(ROOT, "_ui_prefs.json")
    saved = open(pref, encoding="utf-8").read() if os.path.exists(pref) else None
    root = tk.Tk()
    cam = camera_core.CameraManager()
    af = AutofocusController(motor_ctrl=None)
    app = MicroscopeApp(root, cam, af, available_cameras=[("0", "FakeCam 1920x1080")])
    root.geometry("1854x1011+0+0")
    app._i18n.set_lang(lang)
    app._sync_lang_btn()
    proc = psutil.Process()
    lags, nfocus = [], [0]
    orig = cam.on_focus

    def count_focus(*a):
        nfocus[0] += 1
        if orig:
            orig(*a)
    if cam.on_focus is not None:
        cam.on_focus = count_focus

    state = {"expect": time.time() + 0.05}

    def probe():
        now = time.time()
        lags.append(max(0.0, now - state["expect"]))
        state["expect"] = now + 0.05
        root.after(50, probe)

    def pump(sec):
        end = time.time() + sec
        while time.time() < end:
            root.update()
            time.sleep(0.004)

    pump(2.0)
    if not cam.running:
        app._toggle_camera()
    pump(5.0)                                          # 暖機(偵測自動啟動、畫面穩定)
    lags.clear()
    nfocus[0] = 0
    state["expect"] = time.time() + 0.05          # 計時起點要在暖機之後
    root.after(50, probe)
    psutil.cpu_percent(None)
    proc.cpu_percent(None)
    rss0 = proc.memory_info().rss
    t0 = time.time()
    fps_samples, fhz_samples = [], []
    while time.time() - t0 < secs:
        pump(1.0)
        fps_samples.append(cam.live_fps)
        fhz_samples.append(getattr(cam, "focus_hz", 0.0))
    dur = time.time() - t0
    sys_cpu = psutil.cpu_percent(None)
    app_cpu = proc.cpu_percent(None)
    rss1 = proc.memory_info().rss
    lags_ms = sorted(x * 1000 for x in lags)
    q = lambda p: lags_ms[min(len(lags_ms) - 1, int(p * len(lags_ms)))] if lags_ms else 0
    algo = getattr(af, "ALGO", "legacy")
    det = getattr(getattr(app, "_wa_panel", None), "_det_state", "?")
    print(f"RESULT lang={lang} algo={algo} 直送={getattr(af, 'WANT_DIRECT_FOCUS', False)} 偵測={det} | "
          f"整機CPU {sys_cpu:.0f}% 本程式CPU {app_cpu:.0f}% | 相機 {statistics.median(fps_samples):.1f}fps "
          f"對焦 {statistics.median(fhz_samples):.1f}Hz/{cam.focus_ms:.2f}ms 每{max(1, cam._focus_auto_n)}幀 | "
          f"介面延遲 中位 {q(0.5):.0f}ms P95 {q(0.95):.0f}ms 最大 {lags_ms[-1] if lags_ms else 0:.0f}ms | "
          f"記憶體 {rss0 / 1e6:.0f}→{rss1 / 1e6:.0f}MB({dur:.0f}s)")
    cam.running = False
    time.sleep(0.2)
    root.destroy()
    if saved is None:
        os.path.exists(pref) and os.remove(pref)
    else:
        open(pref, "w", encoding="utf-8").write(saved)


if __name__ == "__main__":
    main()
