"""
web_server.py  ─  v0.6
───────────────────────
Web UI for Microscope Visual Servo System (standalone Flask server).
Replaces the Tkinter window; access from any browser on the same network.

Usage:
    cd /home/fcu/下載/CV3
    python web/web_server.py
    # Open http://localhost:5000  (or http://<jetson-ip>:5000 from another device)

Stop the Tkinter main.py before running this to avoid camera/serial conflicts.

Motor Axis Reference:
  V1 (A/D)  - NEMA 23  - Coarse Z focus knob     (~820  steps/rev = 1.0 mm/rev)
  V2 (J/L)  - NEMA 17  - Fine Z focus knob        (~3200 steps/rev = 0.2 mm/rev)
  V3 (F/H)  - NEMA 17  - Platform drive screw (Z) (~820  steps/rev = 1.0 mm/rev)
  V4 (W/S)  - TBD      - Horizontal Y (Front/Back)
  V5 (I/K)  - TBD      - Horizontal X (Left/Right)
"""

import sys
import os

# Allow importing from parent directory (camera_core, motor_api, etc.)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, Response, render_template, request, jsonify
import threading
import time
import json
import cv2
import platform
import numpy as np
import datetime

from camera_core import CameraManager, OUTPUT_DIR, scan_cameras

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ── Distance calibration ──────────────────────────────────────────────────────
AXIS_MM_PER_STEP = {
    "V1": None,
    "V2": 0.2  / 3200,
    "V3": 1.0  / 820,
    "V4": None,
    "V5": None,
    "V6": None,
    "V7": None,
}


def format_distance(steps: int, axis: str) -> str:
    mm_per = AXIS_MM_PER_STEP.get(axis)
    if mm_per is None:
        return f"{steps:+d} steps"
    dist_mm = steps * mm_per
    if abs(dist_mm) >= 0.1:
        return f"{dist_mm:+.3f} mm"
    dist_um = dist_mm * 1000.0
    return f"{dist_um:+.1f} µm"


# ── Global state ──────────────────────────────────────────────────────────────
mc = None          # MegaMotorController or None (simulation)
camera = CameraManager()

status = {
    "camera_connected": False,
    "fps": 0.0,
    "focus": 0.0,
    "resolution": "--",
    "recording": False,
    "rec_elapsed": 0.0,
    "motor_connected": False,
    "last_cmd": "Ready",
}

accumulators = {ax: 0 for ax in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]}
recording_steps = False
v2_last_dir = None
cont_start: dict = {}
cont_dir:   dict = {}
cont_speed: dict = {}

_latest_frame = None
_frame_lock = threading.Lock()

PLACEHOLDER = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(PLACEHOLDER, "No camera signal", (140, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 80, 80), 2, cv2.LINE_AA)


def _on_frame(frame, stats):
    global _latest_frame
    with _frame_lock:
        _latest_frame = frame.copy()
    status["fps"]         = round(stats["fps"], 1)
    status["focus"]       = round(stats["focus"], 1)
    status["recording"]   = bool(stats["recording"])
    status["rec_elapsed"] = stats.get("rec_elapsed", 0.0)


camera.on_frame = _on_frame


# ── Motor init ────────────────────────────────────────────────────────────────
def init_motor():
    global mc
    if platform.system().lower() != "linux":
        print("[web] Non-Linux — motor simulation mode")
        return
    try:
        from mega_controller import MegaController
        mc = MegaController("auto", 115200)
        status["motor_connected"] = True
        print(f"[web] Motor connected on port: {mc.motor_port or mc.port}")
    except Exception as e:
        print(f"[web] Motor failed — simulation mode: {e}")
        mc = None


# ── MJPEG stream ──────────────────────────────────────────────────────────────
def _gen_frames():
    while True:
        with _frame_lock:
            frame = _latest_frame.copy() if _latest_frame is not None else PLACEHOLDER

        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ret:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
        time.sleep(0.033)


@app.route("/video_feed")
def video_feed():
    return Response(_gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── API: status ───────────────────────────────────────────────────────────────
@app.route("/api/status")
def api_status():
    out = dict(status)
    out["recording_steps"] = recording_steps
    out["accumulators"] = {}
    for ax, n in accumulators.items():
        out["accumulators"][ax] = {
            "steps": n,
            "dist":  format_distance(n, ax),
        }
    return jsonify(out)


# ── API: camera ───────────────────────────────────────────────────────────────
@app.route("/api/camera", methods=["POST"])
def api_camera():
    action = request.json.get("action")

    if action == "connect":
        # Accept an explicit source from the client, or fall back to first found
        src = request.json.get("source", None)
        if src is None:
            cams = scan_cameras()
            if not cams:
                return jsonify({"ok": False, "msg": "No camera found"})
            src = cams[0][0]
        cam_src = src if str(src).startswith("/dev/") else int(src)
        ok = camera.start(cam_src)
        if ok:
            w, h = camera.resolution
            status["camera_connected"] = True
            status["resolution"] = f"{w}×{h}"
            return jsonify({"ok": True, "resolution": f"{w}×{h}", "source": str(src)})
        return jsonify({"ok": False, "msg": f"Failed to open {src}"})

    if action == "disconnect":
        camera.stop()
        status["camera_connected"] = False
        return jsonify({"ok": True})

    if action == "snapshot":
        p = camera.take_snapshot()
        if p:
            return jsonify({"ok": True, "file": os.path.basename(p)})
        return jsonify({"ok": False, "msg": "No frame yet"})

    if action == "record":
        is_rec = camera.toggle_recording()
        return jsonify({"ok": True, "recording": is_rec,
                        "file": camera.rec_filename or ""})

    return jsonify({"ok": False, "msg": "Unknown action"})


# ── API: camera list ──────────────────────────────────────────────────────────
@app.route("/api/camera_list", methods=["GET"])
def api_camera_list():
    cams = scan_cameras()
    return jsonify({"ok": True, "cameras": [
        {"source": src, "label": lbl} for src, lbl in cams
    ]})


# ── API: motor ────────────────────────────────────────────────────────────────
@app.route("/api/motor", methods=["POST"])
def api_motor():
    global recording_steps, v2_last_dir
    data  = request.json or {}
    axis  = data.get("axis", "")
    cmd   = data.get("cmd", "")          # FWD | REV | STOP | STEP
    speed = int(data.get("speed", 800))
    steps = int(data.get("steps", 200))
    fwd   = bool(data.get("forward", True))
    backlash = int(data.get("backlash", 0))

    if axis not in accumulators:
        return jsonify({"ok": False, "msg": f"Invalid axis: {axis}"})

    # Recording accumulation
    if recording_steps:
        if cmd in ("FWD", "REV"):
            _accum(axis)
            cont_start[axis] = time.time()
            cont_dir[axis]   = 1 if cmd == "FWD" else -1
            cont_speed[axis] = speed
        elif cmd == "STOP":
            _accum(axis)
        elif cmd == "STEP":
            accumulators[axis] += (1 if fwd else -1) * steps

    # Backlash compensation for V2
    if axis == "V2" and cmd in ("FWD", "REV"):
        current_dir = 1 if cmd == "FWD" else -1
        if v2_last_dir is not None and current_dir != v2_last_dir:
            if backlash > 0 and mc is not None:
                dur = backlash * 300 / 1_000_000
                mc.run_for("V2", dur, delay_us=300, forward=(cmd == "FWD"))
        v2_last_dir = current_dir

    if mc is None:
        status["last_cmd"] = f"[SIM] {cmd} {axis}"
        return jsonify({"ok": True, "sim": True})

    try:
        if cmd == "FWD":
            mc.set_speed(axis, speed)
            mc.forward(axis)
        elif cmd == "REV":
            mc.set_speed(axis, speed)
            mc.reverse(axis)
        elif cmd == "STOP":
            mc.stop(axis)
        elif cmd == "STEP":
            ramp = int(data.get("ramp", 0))
            if ramp > 0:
                mc.ramp_step(axis, steps, speed, ramp_steps=ramp, forward=fwd)
            else:
                mc.set_speed(axis, speed)
                mc.step(axis, steps, forward=fwd)
        status["last_cmd"] = f"[SEND] {cmd} {axis}"
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)})


# ── API: sync Z ───────────────────────────────────────────────────────────────
@app.route("/api/sync_z", methods=["POST"])
def api_sync_z():
    global recording_steps, v2_last_dir
    data  = request.json or {}
    cmd   = data.get("cmd", "STOP")   # FWD | REV | STOP
    speed = int(data.get("speed", 800))
    backlash = int(data.get("backlash", 0))

    speed_map = {
        "V2": speed,
        "V3": int(round(speed * 19.512195))
    }

    if recording_steps:
        for ax in ("V2", "V3"):
            if cmd in ("FWD", "REV"):
                _accum(ax)
                cont_start[ax] = time.time()
                cont_dir[ax]   = 1 if cmd == "FWD" else -1
                cont_speed[ax] = speed_map[ax]
            elif cmd == "STOP":
                _accum(ax)

    # Backlash compensation for V2 inside Sync Z
    if cmd in ("FWD", "REV"):
        current_dir = 1 if cmd == "FWD" else -1
        if v2_last_dir is not None and current_dir != v2_last_dir:
            if backlash > 0 and mc is not None:
                dur = backlash * 300 / 1_000_000
                mc.run_for("V2", dur, delay_us=300, forward=(cmd == "FWD"))
        v2_last_dir = current_dir

    if mc is None:
        status["last_cmd"] = f"[SIM] Sync Z {cmd} V2+V3 (V2 spd: {speed_map['V2']}, V3 spd: {speed_map['V3']})"
        return jsonify({"ok": True, "sim": True})

    errs = []
    for ax in ("V2", "V3"):
        try:
            if cmd == "FWD":
                mc.set_speed(ax, speed_map[ax])
                mc.forward(ax)
            elif cmd == "REV":
                mc.set_speed(ax, speed_map[ax])
                mc.reverse(ax)
            else:
                mc.stop(ax)
        except Exception as e:
            errs.append(f"{ax}: {e}")

    if errs:
        return jsonify({"ok": False, "msg": "\n".join(errs)})
    status["last_cmd"] = f"[SEND] Sync Z {cmd} V2+V3"
    return jsonify({"ok": True})


# ── API: travel recording ─────────────────────────────────────────────────────
@app.route("/api/record_steps", methods=["POST"])
def api_record_steps():
    global recording_steps
    data   = request.json or {}
    action = data.get("action")

    if action == "start":
        recording_steps = True
        for ax in accumulators:
            accumulators[ax] = 0
        return jsonify({"ok": True})

    if action == "stop":
        for ax in list(cont_start):
            _accum(ax)
        recording_steps = False
        result = {ax: {"steps": accumulators[ax],
                       "dist":  format_distance(accumulators[ax], ax)}
                  for ax in accumulators}
        return jsonify({"ok": True, "results": result})

    if action == "reset":
        for ax in list(cont_start):
            _accum(ax)
        for ax in accumulators:
            accumulators[ax] = 0
        return jsonify({"ok": True})

    if action == "save":
        results = data.get("results", {})
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = os.path.join(OUTPUT_DIR, f"motor_travel_{ts}.json")
        try:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            with open(fname, "w") as f:
                json.dump({"timestamp": ts, "results": results}, f, indent=4)
            return jsonify({"ok": True, "file": os.path.basename(fname)})
        except Exception as e:
            return jsonify({"ok": False, "msg": str(e)})

    return jsonify({"ok": False, "msg": "Unknown action"})


def _accum(axis):
    if axis in cont_start:
        t0  = cont_start.pop(axis)
        d   = cont_dir.pop(axis, 1)
        spd = cont_speed.pop(axis, 800)
        accumulators[axis] += d * int(round((time.time() - t0) * 1_000_000 / spd))


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_motor()
    print("─" * 50)
    print("  Microscope Web UI  ─  v0.6")
    print("  http://localhost:5000")
    print("  http://0.0.0.0:5000  (LAN access)")
    print("─" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
