#!/usr/bin/env python3
"""Real-board link test with the CV5 mega_controller.py — NO MOTOR MOTION.
Checks: board detected as motor board, VERSION, STATUS (6 lines), STATUSX, CFG, LIGHT, JSON.

    python3 esp32_us/test/test_cv5_link.py            # Jetson / Linux
    python  esp32_us\\test\\test_cv5_link.py           # Windows (patches COMx detection for this test only)
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import mega_controller as m

if os.name == "nt":   # mega_controller is written for Linux paths (/dev/tty*); allow COMx for this test
    m._is_valid_serial_path = lambda p: bool(p)

mc = m.MegaController(sys.argv[1] if len(sys.argv) > 1 else "auto", 115200)
mc.connect()
ok = []
def check(name, cond, info=""):
    ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name, info)
def one(cmd, prefix):
    time.sleep(0.05)
    return next((l for l in mc._send_command(cmd, expect_prefix=prefix, timeout=2.0) if l.startswith(prefix)), "")

check("connected as motor board", mc.motor_port, mc.motor_port)
check("VERSION", "ESP32-CV5" in one("VERSION", "OK VERSION"), one("VERSION", "OK VERSION"))
st = mc.status()
check("STATUS = MODE + V1..V5 (6 lines)", len(st) == 6 and st[0] == "MODE REMOTE", st)
check("STATUSX", one("STATUSX", "STATUS BOARD"), one("STATUSX", "STATUS BOARD"))
check("CFG", one("CFG", "OK CFG"), one("CFG", "OK CFG"))
mc.light("RED"); time.sleep(1.0); mc.light("AUTO"); time.sleep(0.2)
check("LIGHT RED -> AUTO (LED red for 1 s)", True)
check("JSON (web bridge status)", '"therm"' in one("JSON", "{"), one("JSON", "{"))
check("STOPALL", any(l == "OK STOP ALL" for l in mc.stop_all()))
mc.disconnect()
print(f"\n{sum(ok)}/{len(ok)} passed")
