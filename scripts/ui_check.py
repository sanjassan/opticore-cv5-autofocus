#!/usr/bin/env python3
"""介面檢查(不碰硬體):在虛擬螢幕開完整 UI → 中文/英文各截一張圖 → 列出仍然超出框的文字。

用法(spark):
  ~/anaconda3/envs/xvfb/bin/Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp -fp <實機字型路徑> &
  DISPLAY=:99 .venv/bin/python scripts/ui_check.py [寬x高]
不會掃描/開啟相機,馬達走模擬模式;跑完恢復原本的語言設定。
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["USE_REAL_MOTOR"] = "0"
os.environ["CV5_PRELOAD_MODEL"] = "0"

import tkinter as tk                        # noqa: E402
import camera_core                          # noqa: E402

camera_core.scan_cameras = lambda *a, **k: []          # 不掃描、不開相機
import ui.app as ui_app                     # noqa: E402
ui_app.scan_cameras = lambda *a, **k: []
from autofocus_controller import AutofocusController   # noqa: E402
from microscope_ui import MicroscopeApp                 # noqa: E402


def pump(root, sec):
    end = time.time() + sec
    while time.time() < end:
        root.update()
        time.sleep(0.02)


def main():
    geo = sys.argv[1] if len(sys.argv) > 1 else "1854x1011"
    pref = os.path.join(ROOT, "_ui_prefs.json")
    saved = open(pref, encoding="utf-8").read() if os.path.exists(pref) else None
    root = tk.Tk()
    cam = camera_core.CameraManager()
    af = AutofocusController(motor_ctrl=None)
    app = MicroscopeApp(root, cam, af, available_cameras=[])
    root.geometry(f"{geo}+0+0")
    pump(root, 3.0)
    from PIL import ImageGrab
    w, h = (int(x) for x in geo.split("x"))
    rc = 0
    for lang in ("zh", "en"):
        app._i18n.set_lang(lang)
        app._sync_lang_btn()
        pump(root, 2.5)
        bad = app._i18n.report_overflow(root)
        print(f"[{lang}] 文字被切掉的元件:{len(bad)} 個")
        for path, disp, need, got in bad[:60]:
            print(f"   {path}  「{disp}」 要求 {need}px > 實際 {got}px")
        shr = app._i18n.report_shrunk()
        print(f"[{lang}] 自動縮小/截斷的元件:{len(shr)} 個")
        for path, disp, scale, trim in shr[:60]:
            print(f"   {path}  「{disp}」 縮放 {scale}{f' → 截斷成「{trim}」' if trim else ''}")
        rc += len(bad)
        out = os.path.join(ROOT, f"_ui_check_{lang}_{geo}.png")
        ImageGrab.grab(xdisplay=os.environ.get("DISPLAY"), bbox=(0, 0, w, h)).save(out)
        print(f"   截圖 {out}")
    root.destroy()
    if saved is None:
        os.path.exists(pref) and os.remove(pref)
    else:
        open(pref, "w", encoding="utf-8").write(saved)
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
