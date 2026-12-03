"""CV5 protocol compatibility test: runs the REAL firmware source (compiled for Linux with
test/mock) on a virtual serial port and drives it with the CV5 mega_controller.py.
Run:  ./run_protocol_test.sh   (needs g++ and pyserial)
"""
import sys, time, threading
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from mega_controller import MegaController

PORT = open("/tmp/sim_port.txt").read().strip()
def steps():
    for _ in range(50):
        v = open("/tmp/steps.txt").read().split()
        if len(v) == 4: return list(map(int, v))   # X Y Z A rising edges
        time.sleep(0.005)
    raise RuntimeError("steps file")
def limits(**kw):
    base = {34: 1, 35: 1, 36: 1, 39: 1, 22: 1, 23: 1}
    for k, v in kw.items(): base[int(k[1:])] = v
    open("/tmp/limits.txt", "w").write("".join(f"{p} {v}\n" for p, v in base.items()))
    time.sleep(0.08)

events = []
mc = MegaController(PORT, 115200)
mc.connect()
mc.add_event_callback(lambda e: events.append(e))
results = []
limits()
for c in ("INVERT X 0","INVERT Y 0","INVERT Z 0","INVERT A 0","SCALE X 1","SCALE Y 1","SCALE Z 1","SCALE A 1","LIMITS ON"):
    mc._send_command(c, expect_prefix="OK")
def check(name, cond, info=""):
    results.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name, info)

lines = mc.status()
check("STATUS has MODE + V1..V5", lines and lines[0].startswith("MODE") and all(any(l.startswith(f"STATUS V{i} ") for l in lines) for i in range(1, 6)), lines[:3])
check("VERSION", any("VERSION:ESP32-CV5" in l for l in mc._send_command("VERSION", expect_prefix="OK")))
check("INIT", any(l == "OK INIT" for l in mc.init()))
check("MPU STATUS like Mega", any("MPU STATUS OFF" in l for l in mc._send_command("MPU STATUS", expect_prefix="MPU")))

# 1) STEP count exactness on X (V5)
s0 = steps(); events.clear()
mc.speed("V5", 600)
r = mc.step("V5", 300, forward=True)
t0 = time.time()
while time.time() - t0 < 3 and not any(e.get("type") == "DONE" for e in events): time.sleep(0.02)
time.sleep(0.1); s1 = steps()
check("STEP V5 300 -> exactly 300 X steps + EVENT DONE V5",
      s1[0] - s0[0] in (300, 301) and any(e.get("type") == "DONE" and e.get("axis") == "V5" for e in events),
      f"x_steps={s1[0]-s0[0]} events={[e['raw'] for e in events]}")
# note: FWD sent before STEP may emit at most 1 extra step (same as the Mega)

# 2) SyncZ: V2 + V3 -> Z runs at V2 speed
s0 = steps()
mc.speed("V2", 1000); mc.speed("V3", int(1000 * 120 / 21))
mc.forward("V2"); mc.forward("V3"); time.sleep(0.5); mc.stop("V2"); mc.stop("V3"); time.sleep(0.1)
dz = steps()[2] - s0[2]
check("SyncZ runs Z at V2 speed (~250 steps in 0.5 s @ 1000us half)", 200 <= dz <= 300, f"z_steps={dz}")

# 3) speed clamp: SPD 160 -> limited to 500us half (1000 steps/s)
s0 = steps(); mc.speed("V4", 160); mc.forward("V4"); time.sleep(0.5); mc.stop("V4"); time.sleep(0.05)
dy = steps()[1] - s0[1]
check("Speed clamp 1000 steps/s (SPD 160 -> ~500 steps in 0.5 s)", 400 <= dy <= 560, f"y_steps={dy}")

# 4) Limit while moving: Z+ (GPIO22) stops V3 FWD and reports EVENT LIMIT 22 V3
events.clear(); mc.speed("V3", 1000); mc.forward("V3"); time.sleep(0.2)
limits(p22=0); time.sleep(0.2)
s0 = steps(); time.sleep(0.2); stopped = steps()[2] == s0[2]
check("Limit Z+ stops motion + EVENT LIMIT 22 V3", stopped and any(e.get("type") == "LIMIT" and e.get("pin") == 22 and e.get("axis") == "V3" for e in events),
      [e["raw"] for e in events])
# moving away from the pressed limit is allowed
s0 = steps(); mc.reverse("V3"); time.sleep(0.3); mc.stop("V3"); time.sleep(0.05)
check("Away from pressed limit allowed (REV V3)", steps()[2] - s0[2] > 50)
# towards it is refused
events.clear(); s0 = steps(); mc.forward("V3"); time.sleep(0.3)
check("Toward pressed limit refused", steps()[2] == s0[2] and any(e.get("type") == "LIMIT" for e in events), [e["raw"] for e in events])
mc.stop("V3"); limits()

# 5) LIMITS OFF override
mc.set_limits(False); time.sleep(0.05); limits(p35=0)
s0 = steps(); mc.forward("V5"); time.sleep(0.3); mc.stop("V5")
check("LIMITS OFF ignores switch", steps()[0] - s0[0] > 50)
mc.set_limits(True); limits(); time.sleep(0.05)

# 6) INVERT Z: FWD V2 becomes physical -dir (blocked by Z- switch 23)
print(mc._send_command("INVERT Z 1", expect_prefix="OK"))
limits(p23=0); events.clear(); s0 = steps(); mc.forward("V2"); time.sleep(0.3)
check("INVERT Z 1: FWD V2 heads to Z- (blocked by GPIO23)", steps()[2] == s0[2] and any(e.get("pin") == 23 for e in events), [e["raw"] for e in events])
mc.stop("V2"); limits(); mc._send_command("INVERT Z 0", expect_prefix="OK")

# 7) SCALE Z 4: same SPD runs 4x slower
mc._send_command("SCALE Z 4", expect_prefix="OK")
s0 = steps(); mc.speed("V2", 1000); mc.forward("V2"); time.sleep(0.6); mc.stop("V2"); time.sleep(0.05)
dz = steps()[2] - s0[2]
check("SCALE Z 4 -> ~75 steps in 0.6 s", 55 <= dz <= 95, f"z_steps={dz}")
cfg = mc._send_command("CFG", expect_prefix="OK"); print(cfg)
mc._send_command("SCALE Z 1", expect_prefix="OK")

# 8) E-stop (web/bridge ESTOP 1) blocks CV5 motion
events.clear(); mc._send_command("ESTOP 1", expect_prefix="OK"); time.sleep(0.1)
s0 = steps(); mc.forward("V5"); time.sleep(0.3)
check("ESTOP blocks FWD + EVENT ESTOP", steps()[0] == s0[0] and any(e.get("type") == "ESTOP" for e in events) and any(e.get("type") == "ERROR" for e in events),
      [e["raw"] for e in events])
mc._send_command("ESTOP 0", expect_prefix="OK")

# 9) bridge commands still work
check("PING", any(l.startswith("PONG") for l in mc._send_command("PING", expect_prefix="PONG")))
js = mc._send_command("JSON", expect_prefix="{")
check("JSON status", any('"therm"' in l for l in js), js)
s0 = steps(); mc._send_command("MOVE 1 180", expect_prefix="OK"); time.sleep(0.5); mc._send_command("MOVE 1 90", expect_prefix="OK"); time.sleep(0.05)
check("Web MOVE 1 180 -> ~1000 steps/s", 400 <= steps()[0] - s0[0] <= 560, steps()[0] - s0[0])

# 10) STOPALL, LIGHT, MODE, unknown
check("STOPALL", any(l == "OK STOP ALL" for l in mc.stop_all()))
mc.light("RED"); mc.light_toggle("GREEN"); mc.set_mode("REMOTE"); time.sleep(0.2)
sts = [mc.status() for _ in range(4)]
check("STATUS = exactly MODE + V1..V5, stable over repeats", all(len(x) == 6 and x[0].startswith("MODE") and x[5].startswith("STATUS V5") for x in sts), [len(x) for x in sts])
sx = mc._send_command("STATUSX", expect_prefix="STATUS BOARD")
check("STATUSX has V6, V7, BOARD", any("STATUS V7" in l for l in sx) and any("STATUS BOARD ESP32" in l for l in sx), sx[-1])
check("No leftover lines after STATUSX", len(mc.status()) == 6)
try:
    mc._send_command("FOO", expect_prefix="OK", timeout=1)
    check("unknown cmd -> ERR", False)
except Exception as e:
    check("unknown cmd -> ERR", "ERR UNKNOWN CMD" in str(e), e)
mc.disconnect()
print(f"\n{sum(r for _, r in results)}/{len(results)} passed")
sys.exit(0 if all(r for _, r in results) else 1)
