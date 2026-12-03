"""
main.py
───────
Application entry point.

Windows dev mode (no Jetson hardware):
    python main.py
    ⇒ motor_ctrl = None → AutofocusController runs in simulation mode

Jetson Orin deployment:
    1. Set SERIAL_PORT to your actual serial port (e.g. /dev/ttyACM0)
    2. USE_REAL_MOTOR defaults to True on Linux; set USE_REAL_MOTOR=0 to force simulation
"""

import tkinter as tk
import os
import platform

from camera_core import CameraManager
from autofocus_controller import AutofocusController
from align.detection.verify import check_detection_ready
from align.startup import bootstrap_workflow
from microscope_ui import MicroscopeApp

# ── 設定區 ────────────────────────────────────────────────────────────────────
USE_REAL_MOTOR = True           # On Linux, try real motor; fallback to simulation on failure
SERIAL_PORT    = "auto"         # Jetson serial port (auto-detects by default)
BAUDRATE       = 115200
# ─────────────────────────────────────────────────────────────────────────────
#
# 自動對焦調參(都在 autofocus_controller.py 最上方的常數區):
#   COARSE_AXIS / FINE_AXIS        粗調 / 細調 Z 軸(目前 V3 / V2)
#   COARSE_STEPS / COARSE_SCAN_STEPS 粗搜每步步數 / 掃描幾個位置(行程涵蓋範圍)
#   ENABLE_COARSE_PARABOLIC        粗搜峰值拋物線次步內插(預設開,提高停位精度)
#   ENABLE_SECOND_PASS             回到峰值後做小範圍二次校正
#   SETTLE_SECONDS / EVAL_FRAMES   每次移動後沉降時間 / 取幾幀中位數評分
# 介面側邊欄已加上「即時清晰度曲線」,可邊調邊看峰值是否漂亮。
# ─────────────────────────────────────────────────────────────────────────────


def build_motor_controller():
    """
    Connect motor: via CV5 daemon if running, else direct serial.
    Returns None in simulation mode or on failure.
    """
    use_real = USE_REAL_MOTOR
    env_flag = os.environ.get("USE_REAL_MOTOR")
    if env_flag is not None and env_flag.strip() in {"0", "false", "False", "no", "NO"}:
        use_real = False

    if platform.system().lower() != "linux":
        use_real = False

    if not use_real:
        print("[main] Simulation mode: motor disabled")
        return None

    try:
        from align.motor.motor_client import use_motor_daemon, connect_via_daemon
        from align.detection.model_daemon import daemon_available
        if use_motor_daemon() and daemon_available():
            mc = connect_via_daemon()
            if mc is not None:
                print(f"[main] Motor via daemon: {mc.motor_port or 'connected'}")
                return mc
    except Exception as e:
        print(f"[main] WARNING: motor daemon unavailable ({e}), trying direct serial")

    try:
        from mega_controller import MegaController
        mc = MegaController(SERIAL_PORT, BAUDRATE)
        mc.connect()
        print(f"[main] Motor connected: {mc.motor_port or SERIAL_PORT}")
        return mc
    except Exception as e:
        print(f"[main] WARNING: motor connection failed, falling back to simulation: {e}")
        return None


def main():
    import threading
    from align.detection.verify import _preload_mode
    from align.startup_coordinator import run_startup_parallel

    preload = _preload_mode() != "none"
    bootstrap_workflow(preload_model=preload)
    startup = run_startup_parallel()
    cam_list = startup.get("camera", {}).get("list")
    camera = CameraManager()
    det_ok, det_msg = check_detection_ready()
    if det_ok:
        print("[main] Detection deps: OK")
    else:
        print(f"[main] WARNING — Detection not ready:\n  {det_msg}")
    af_ctrl = AutofocusController(motor_ctrl=None)
    motor_holder = {"mc": None}

    from align.motor.motor_client import use_motor_daemon
    from align.detection.model_daemon import daemon_available
    motor_via_daemon = use_motor_daemon() and daemon_available()

    if motor_via_daemon:
        mc = build_motor_controller()
        motor_holder["mc"] = mc
        af_ctrl.mc = mc

    root = tk.Tk()
    app = MicroscopeApp(root, camera, af_ctrl, available_cameras=cam_list)
    if mc := motor_holder.get("mc"):
        root.after(0, lambda m=mc: app.on_motor_ready(m))
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    if not motor_via_daemon:
        def connect_motor_bg():
            import time
            from align.logging import det_log
            t0 = time.perf_counter()
            det_log("MOTOR connect start (background)")
            mc = build_motor_controller()
            ms = (time.perf_counter() - t0) * 1000.0
            motor_holder["mc"] = mc
            det_log(f"MOTOR connect done ok={mc is not None} ms={ms:.0f}")
            root.after(0, lambda m=mc: app.on_motor_ready(m))

        threading.Thread(target=connect_motor_bg, daemon=True, name="motor-connect").start()

    def _on_destroy():
        from align.motor.motor_client import DaemonMotorProxy
        mc = motor_holder.get("mc") or af_ctrl.mc
        if mc and not isinstance(mc, DaemonMotorProxy):
            try:
                mc.disconnect()
            except Exception:
                pass

    root.bind("<Destroy>", lambda e: _on_destroy() if e.widget is root else None)
    root.mainloop()


if __name__ == "__main__":
    main()
