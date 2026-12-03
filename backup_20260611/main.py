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
from microscope_ui import MicroscopeApp

# ── 設定區 ────────────────────────────────────────────────────────────────────
USE_REAL_MOTOR = True           # On Linux, try real motor; fallback to simulation on failure
SERIAL_PORT    = "auto"         # Jetson serial port (auto-detects by default)
BAUDRATE       = 115200
# ─────────────────────────────────────────────────────────────────────────────


def build_motor_controller():
    """
    嘗試建立 MultiMotorController。
    若 pyserial 未安裝或連不上硬體，回傳 None（模擬模式）。
    """
    use_real = USE_REAL_MOTOR
    # 允許用環境變數快速切換：USE_REAL_MOTOR=0 直接強制模擬
    env_flag = os.environ.get("USE_REAL_MOTOR")
    if env_flag is not None and env_flag.strip() in {"0", "false", "False", "no", "NO"}:
        use_real = False

    # 非 Linux 預設不連（避免在沒有序列埠的環境卡住）
    if platform.system().lower() != "linux":
        use_real = False

    if not use_real:
        print("[main] Simulation mode: motor disabled")
        return None

    try:
        from mega_controller import MegaController
        mc = MegaController(SERIAL_PORT, BAUDRATE)
        mc.connect()
        print(f"[main] Motor connected: {SERIAL_PORT}")
        return mc
    except Exception as e:
        print(f"[main] WARNING: motor connection failed, falling back to simulation: {e}")
        return None


def main():
    motor_ctrl = build_motor_controller()
    camera     = CameraManager()
    af_ctrl    = AutofocusController(motor_ctrl=motor_ctrl)

    root = tk.Tk()
    app  = MicroscopeApp(root, camera, af_ctrl)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    # 釋放馬達資源
    def _on_destroy():
        if motor_ctrl:
            try:
                motor_ctrl.disconnect()
            except Exception:
                pass

    root.bind("<Destroy>", lambda e: _on_destroy() if e.widget is root else None)
    root.mainloop()


if __name__ == "__main__":
    main()
