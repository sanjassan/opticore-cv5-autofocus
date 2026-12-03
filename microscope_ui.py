"""
microscope_ui.py  ─  v0.6
──────────────────────────
Tkinter UI layer. English-only interface.

Motor Axis Reference:
  V1 (W/S)  - NEMA 23  - Coarse Z focus knob     (~820  steps/rev = 1.0 mm/rev)
  V2 (E/D)  - NEMA 17  - Fine Z focus knob        (~3200 steps/rev = 0.2 mm/rev)
  V3 (R/F)  - NEMA 17  - Platform drive screw (Z) (~820  steps/rev = 1.0 mm/rev)
  V4 (J/L)  - NEMA 17  - Horizontal X (J=Left / L=Right)
  V5 (I/K)  - NEMA 17  - Horizontal Y (I=Front / K=Back)
"""

import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont
from PIL import Image, ImageTk
import os
import platform
import queue
import subprocess
import time
import threading
import collections

# ── 對焦更新頻率 ──────────────────────────────────────────────────────────────
# camera_core 讀 FOCUS_EVERY_N_FRAMES 決定多久算一次 focus_score(預設 3)。
# 但 wafer_align.py / calibrate_xy_gui.py 會 setdefault 成 "100000"(對齊流程
# 不需要每幀算對焦),而本 UI 會 import wafer_align,導致 camera_core 只在第 1 幀
# 算一次 focus 後就凍住 → live focus 曲線、自動對焦全部失效。
# 這裡用「強制設定」(非 setdefault)在 import camera_core 之前蓋回 3,確保即時對焦。
os.environ["FOCUS_EVERY_N_FRAMES"] = "3"
os.environ["CAMERA_WIDTH"] = "1920"
os.environ["CAMERA_HEIGHT"] = "1080"
os.environ["PREVIEW_MAX_WIDTH"] = "1920"

from camera_core import scan_cameras, CameraManager, OUTPUT_DIR, RESOLUTIONS, release_camera_holders
from autofocus_controller import AutofocusController, AutofocusState, COARSE_AXIS, FINE_AXIS
from tilt_logger import TiltRecorder, TILT_AXIS

# V1 運轉時 V3 自動調平（Roll 左右傾）
_AUTO_LEVEL_V3_SPEED_US = 80
_AUTO_LEVEL_ROLL_ON_DEG = 0.4
_AUTO_LEVEL_ROLL_OFF_DEG = 0.25

# ── Sync Z V2/V3 step ratio ──────────────────────────────────────────────────
# V2 fine knob:   400 pulses/rev × (32/21 gear) ÷ 0.2 mm/rev  = 3047.6 steps/mm
# V3 drive screw: 800 pulses/rev (direct drive)  ÷ 1.0 mm/rev  =  800.0 steps/mm
# Calculated ratio = 3047.6 / 800 = 80/21 ≈ 3.810
#
# !! IMPORTANT: Higher ratio -> V3_delay larger -> V3 SLOWER -> V3 moves LESS !!
# !! IMPORTANT: Lower  ratio -> V3_delay smaller -> V3 FASTER -> V3 moves MORE !!
#
# If V3 moves TOO MUCH: INCREASE ratio (slow V3 down)
# If V3 moves TOO LITTLE: DECREASE ratio (speed V3 up)
#
#
# TUNING TABLE (V2 fast preset = 80µs delay):
#   ratio  | V3 delay | V3 speed | Effect
#   20/21  |   76µs   |  13158 s/s | V3 moves ~4x MORE than V2  [X] way too fast
#   40/21  |  152µs   |   6579 s/s | V3 moves ~2x MORE than V2  [X] too fast
#   80/21  |  305µs   |   3279 s/s | V3 = V2 distance (theoretical sync) [OK]
#  160/21  |  610µs   |   1639 s/s | V3 moves HALF of V2  (test if V3 too much)
#  320/21  | 1219µs   |    820 s/s | V3 moves 1/4  of V2
#
# USER TEST: since V3 descends too much, try 160/21 first.
# If V3 and V2 are now equal -> V3's actual pitch is 2mm/rev (not 1mm/rev assumed)
# If V3 is now too little -> try 120/21 or go back toward 80/21
#
SYNC_Z_RATIO = 120.0 / 21.0   # <- TEST: V3 moves HALF of 80/21 -> use if V3 was ~2x too much
# SYNC_Z_RATIO =  80.0 / 21.0   # <- Theoretical correct (3.810)
# SYNC_Z_RATIO = 120.0 / 21.0   # <- 3/2 of theoretical (between 80 and 160)
# SYNC_Z_RATIO = 320.0 / 21.0   # <- 4x theoretical (if V3 still too much at 160)

# ── Distance calibration (mm per step) ───────────────────────────────────────
AXIS_MM_PER_STEP = {
    "V1": None,           # V1 coarse Z knob: uncalibrated
    "V2": 2.1  / 64000,   # NEMA 17 fine Z (with 21:32 gear reduction): 400 * (32/21) / 0.2 = 64000/21 steps/mm
    "V3": 1.0  / 800,     # NEMA 17 platform vertical (direct drive): 800 steps/mm
    "V4": None,
    "V5": None,
    "V6": None,
    "V7": None,
}

AXIS_TRAVEL_LIMITS = {
    "V1": 10000, # Default limit for coarse focus
    "V2": 10000, # Default limit for fine focus
    "V3": 10000, # Default limit for platform vertical
    "V4": 4500,  # Calibrated horizontal Y
    "V5": 1650,  # Calibrated horizontal X
}


def _format_distance(steps: int, axis: str) -> str:
    """Convert accumulated steps to a human-readable distance string."""
    mm_per = AXIS_MM_PER_STEP.get(axis)
    if mm_per is None:
        return f"{steps:+d} steps"
    dist_mm = steps * mm_per
    if abs(dist_mm) >= 0.1:
        return f"{dist_mm:+.3f} mm"
    dist_um = dist_mm * 1000.0
    return f"{dist_um:+.1f} µm"



from ui.app import MicroscopeApp

__all__ = ["MicroscopeApp"]
