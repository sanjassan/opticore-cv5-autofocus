#!/usr/bin/env python3
"""
美國 ESP32 板（esp32_us/firmware）軸向確認工具 — 用 CV5 原本的 mega_controller.py 連線。

    python3 diag_us_axes.py                 # 自動找序列埠
    python3 diag_us_axes.py /dev/ttyUSB0    # Jetson
    python diag_us_axes.py COM15            # Windows

流程：
  1. 顯示韌體版本、目前 INVERT/SCALE 設定、限位開關狀態
  2. 逐軸（V5 左右 / V4 前後 / V2 對焦）慢速 FWD 一小段再退回，
     你判斷方向是否和台灣同一軸的 FWD 一樣；不一樣就寫入 INVERT（存在 ESP32 flash）
  3. 限位開關檢查：用手按每個開關，畫面即時顯示哪一個被觸發

安全：每次只動 0.4 秒、約 100 步（全步），速度 250 步/秒；隨時 Ctrl+C 會送 STOPALL。
"""
import sys
import time

from mega_controller import MegaController

# CV5 virtual axis -> (physical motor on the ESP32 board, description, hint for the Taiwan FWD direction)
AXES = [
    ("V5", "X", "左右 (X)",   "台灣 V5 FWD = 往右"),
    ("V4", "Y", "前後 (Y)",   "台灣 V4 FWD = 往前（搖桿往前推的方向）"),
    ("V2", "Z", "對焦 (Z)",   "台灣 V3 FWD = 平台往下；V1/V2/V3 在美國都是同一顆 Z 馬達"),
]
LIMIT_KEYS = ["XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"]
SPEED_US = 2000      # half-period µs -> 250 full steps/s
RUN_S = 0.4


def cmd(mc, line, prefix):
    """Send a command and return the reply line that starts with `prefix`.
    (FWD/REV/STOP/SPD are fire-and-forget in CV5, so their late "OK ..." replies
    can still be in the buffer — always match the exact reply we expect.)"""
    time.sleep(0.05)
    for l in mc._send_command(line, expect_prefix=prefix, timeout=2.0):
        if l.startswith(prefix):
            return l
    return ""


def board_line(mc):
    l = cmd(mc, "STATUSX", "STATUS BOARD")
    return dict(kv.split("=", 1) for kv in l.split()[3:] if "=" in kv)


def ask(prompt, choices):
    while True:
        a = input(prompt).strip().lower()
        if a in choices:
            return a


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "auto"
    mc = MegaController(port, 115200)
    mc.connect()
    try:
        ver = cmd(mc, "VERSION", "OK VERSION")
        print("\n韌體:", ver or "?")
        if "ESP32-CV5" not in ver:
            print("這不是美國 ESP32 CV5 韌體（可能是台灣 Mega），結束。")
            return
        print("設定:", cmd(mc, "CFG", "OK CFG"))
        b = board_line(mc)
        print("限位:", {k: b.get(k) for k in LIMIT_KEYS}, " 溫度", b.get("T"), "°C")

        print("\n=== 方向確認 ===  每軸會先 FWD 0.4 秒，再 REV 0.4 秒回原位。")
        for vaxis, motor, desc, hint in AXES:
            a = ask(f"\n[{vaxis} → 馬達 {motor}] {desc}\n  提示：{hint}\n  確認周圍淨空後按 Enter 開始，輸入 s 跳過：", {"", "s"})
            if a == "s":
                continue
            mc.speed(vaxis, SPEED_US)
            mc.run_for(vaxis, RUN_S, forward=True)
            same = ask("  剛剛的 FWD 方向和台灣同一軸 FWD 一樣嗎？ (y=一樣 / n=相反 / ?=沒看清楚再一次)：", {"y", "n", "?"})
            mc.run_for(vaxis, RUN_S, forward=False)            # 退回原位
            if same == "?":
                mc.run_for(vaxis, RUN_S, forward=True)
                same = ask("  這次呢？ (y/n)：", {"y", "n"})
                mc.run_for(vaxis, RUN_S, forward=False)
            if same == "n":
                inv_now = f"INVERT_{motor}=1" in cmd(mc, "CFG", "OK CFG")
                print("  ", cmd(mc, f"INVERT {motor} {0 if inv_now else 1}", "OK CFG"))
                print("  已反轉並存入 ESP32。")

        print("\n=== 限位開關檢查 ===  用手輕按每個開關，看下面哪一格變成 1。按 Ctrl+C 結束。")
        last = None
        while True:
            b = board_line(mc)
            cur = " ".join(f"{k}={b.get(k, '?')}" for k in LIMIT_KEYS)
            if cur != last:
                print("  ", cur)
                last = cur
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            mc.stop_all()
        except Exception:
            pass
        print("\n最終設定:", cmd(mc, "CFG", "OK CFG"))
        mc.disconnect()


if __name__ == "__main__":
    main()
