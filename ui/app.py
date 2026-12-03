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
import math
import json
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
from autofocus_controller import AutofocusController, AutofocusState, COARSE_AXIS, FINE_AXIS, apply_af_profile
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



# MicroscopeApp moved to ui/app.py — re-export for compatibility
class MicroscopeApp:
    """Main application window."""

    def __init__(self, root: tk.Tk, camera: CameraManager, af_ctrl: AutofocusController,
                 available_cameras=None):
        self.root = root
        self.cam = camera
        self.af = af_ctrl
        # 0925:中英切換 + 文字不超框(必須在建立任何有文字的元件之前安裝)
        from ui import i18n as _i18n
        self._i18n = _i18n
        _i18n.install(root)
        self._ready_state = {
            "motor": "ok" if self.af.mc else "pending",
            "model": "pending",
            "camera": "pending",
        }

        self.root.title(self._i18n.translate("Microscope Visual Servo System"))
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)
        self.root.geometry("960x720")
        self.root.minsize(900, 680)

        self.available_cameras = (
            available_cameras if available_cameras is not None else scan_cameras()
        )
        self.camera_source = tk.StringVar(
            value=self.available_cameras[0][0] if self.available_cameras else ""
        )
        self._frame_queue = queue.Queue(maxsize=1)
        self._render_interval_ms = 33
        self._canvas_image_id = None
        self._latest_raw = None      # 最新一張原始畫面（給晶圓對位測試面板取用）
        self._overlay_hold = None    # 偵測框短暫保留,避免推論空窗期綠/白閃爍
        self._overlay_hold_until = 0.0
        self._measure_overlay = None
        self._measure_overlay_until = 0.0
        self._measure_overlay_size = None
        self._wa_dock = None         # Wafer Align Test docked frame (single window)
        self._wa_panel = None        # the embedded AlignGUI instance
        self._WA_DOCK_W = 360        # 對位面板停靠寬度（縮小以留更多給鏡頭預覽）
        self._show_roi_only = False  # True=主畫面只顯示黃框內區域
        self._show_deskew = False    # True=依偵測角旋轉預覽(略過黑邊,只取黃框區)
        self._deskew_auto = tk.BooleanVar(value=True)
        self._deskew_snap = tk.BooleanVar(value=False)
        from wafer_align import DeskewTracker, SETTINGS
        SETTINGS["deskew_auto_angle"] = True
        SETTINGS["deskew_save_snapshots"] = False
        self._deskew = DeskewTracker()

        self.root.after(80, self._maximize_window)

        # 即時清晰度曲線緩衝（給自動對焦調校用，能親眼看到清晰度峰值）
        self._focus_history = collections.deque(maxlen=240)
        self._focus_peak_seen = 0.0

        # Camera aspect ratio tracking (updated from first real frame)
        self._cam_aspect = 4.0 / 3.0

        # Frame/state-change callbacks
        self.cam.on_frame = self._on_frame
        # 0925:演算法要求每幀直送時,每幀都算銳利度並直接送給對焦程式(不經預覽回呼的 12 Hz 限速)
        os.environ.setdefault("FOCUS_ROI_FRAC", "1.0")   # 0925:整個畫面都拿來算銳利度
        self._af_direct = bool(getattr(self.af, "WANT_DIRECT_FOCUS", False))
        if self._af_direct:
            os.environ["FOCUS_EVERY_N_FRAMES"] = "1"
            self.cam.on_focus = self.af.tick_focus_direct
            print("[AF] 每幀直送銳利度:ON(FOCUS_EVERY_N_FRAMES=1)")
        self.af.on_state_change = self._on_af_state_change
        # Route autofocus Z moves through the Sync-Z coupling (V2+V3 together) so the
        # platform drive screw always compensates the fine knob (no platform-break risk).
        self.af.sync_move_fn = self._af_sync_move

        # Keyboard hotkey state
        self.enable_hotkeys = tk.BooleanVar(value=True)
        # 預設一開機就 Ultra Slow(5):此 preset 下 _get_speed_for_axis 會自動讓
        # V4/V5/V6 = 500×22 = 11000、V1/V2/V3 = 80×22 = 1760(ultraslow)。
        # 速度是每次移動即時依 preset 算的,所以「不按任何 confirm」也已生效。
        self.speed_preset = tk.StringVar(value="5") # 1=Fast 2=Medium 3=Slow 4=VerySlow 5=UltraSlow
        self.axis_limit_vars = {
            "V1": tk.StringVar(value="10000"),
            "V2": tk.StringVar(value="10000"),
            "V3": tk.StringVar(value="10000"),
            "V4": tk.StringVar(value="11000"),
            "V5": tk.StringVar(value="11000"),
            "Sync Z": tk.StringVar(value="5000"),
        }
        self._active_keys: set = set()
        self._release_timers: dict = {}
        # (axis, "FWD"/"REV") -> on-screen jog button, so a physical key press can
        # show the matching button as "pressed" for visual feedback.
        self._motor_buttons: dict = {}

        # 物理方向反轉:按鍵/按鈕的「邏輯方向」(FWD/REV)正確,但接到馬達後實際
        # 轉向相反的軸放這裡。只在「送到硬體那一刻」反轉,UI 標籤與按鈕高亮維持不變。
        # 使用者實測:V4(左右)與 V5(前後/上下)兩個平台軸的實際移動方向都相反。
        self._dir_invert: set = {"V4", "V5"}

        # Wafer-align dock state + per-axis backlash tuning
        self._wa_widened = False          # did opening the dock widen the window?
        self._backlash_steps: dict = {}   # axis -> backlash steps (reversal comp)
        self._abs_last_dir: dict = {}     # axis -> last commanded dir for abs moves
        self._jog_last_dir: dict = {}     # axis -> last jog dir (for fast takeup)

        # Travel recording state
        self.recording_steps = False
        self.step_accumulators = {ax: 0 for ax in ["V1", "V2", "V3", "V4", "V5"]}
        self._continuous_start_time: dict = {}
        self._continuous_dir: dict = {}
        self._continuous_speed: dict = {}
        self.lbl_accumulators: dict = {}

        # Sync Z state
        self._sync_z_running = False
        self._v2_last_dir = None

        # Per-axis motion state tracking (prevents duplicate commands from keyboard auto-repeat)
        # Values: "STOP" | "FWD" | "REV"
        self._motor_motion_state: dict = {}
        self._mpu_consecutive_errors = 0

        # A4 模式開關：LOCAL=搖桿/實體按鈕，REMOTE=鍵盤/UI 序列控制
        self.motor_control_mode = tk.StringVar(value="UNKNOWN")

        # 限位開關軟體總開關（預設啟用＝安全）
        self._limits_enabled = True

        # MPU 傾斜紀錄（V1 運轉時分析平台抬起 -> V3 修正）
        self.tilt_recorder = TiltRecorder(OUTPUT_DIR)
        self._key_release_debounce_ms = 120
        self.auto_v3_level = tk.BooleanVar(value=True)
        self._v3_auto_active = False
        self._v3_auto_last_dir = None
        self._last_tilt_dev: dict = {}
        self._auto_level_timer = None

        self._build_ui()
        self._refresh_ready_chips()

        # Keyboard bindings
        self.root.bind("<KeyPress>",   self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)

        self.root.after(self._render_interval_ms, self._poll_render_queue)

        # Register motor event callback for MPU and safety events
        if self.af.mc:
            self._register_motor_callbacks()
            self.status_var.set("* Motor ready — sensor zeroing in background, keyboard control available now")
        else:
            self.status_var.set("* Starting — connecting motor…")

        self.root.after(200, self._auto_connect_camera)
        if os.environ.get("CV5_UI_SCREENSHOTS", "0").strip().lower() in ("1", "true", "yes"):
            self.root.after(2800, lambda: self._save_ui_screenshot("startup"))

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        # 字體整體縮小 2pt(右欄資訊較多,縮小+加寬讓更多內容看得到)
        self._font_base = tkfont.nametofont("TkDefaultFont").copy()
        self._font_base.configure(size=8)
        self._font_bold = self._font_base.copy()
        self._font_bold.configure(weight="bold")
        self._font_title = self._font_base.copy()
        self._font_title.configure(size=14, weight="bold")
        self._font_small = self._font_base.copy()
        self._font_small.configure(size=7)

        self.status_var = tk.StringVar(value="* Camera disconnected")

        # ── Title bar ──
        title_bar = tk.Frame(self.root, bg="#16213e", pady=5)
        title_bar.pack(fill=tk.X, side=tk.TOP)

        tk.Label(
            title_bar, text="Microscope Visual Servo System",
            font=self._font_title, fg="#e2e2e2", bg="#16213e",
        ).pack(side=tk.LEFT, padx=15)

        self.btn_toggle_panel = self._btn(
            "Hide Motor Panel", "#7f8c8d", "#95a5a6",
            self._toggle_motor_panel, title_bar
        )
        self.btn_toggle_panel.pack(side=tk.RIGHT, padx=15, pady=2)

        self._btn(
            "Quit App", "#c0392b", "#e74c3c",
            self.on_close, title_bar
        ).pack(side=tk.RIGHT, padx=5, pady=2)

        self._btn(
            "Open Output Folder", "#555577", "#6666aa",
            self._open_output_dir, title_bar
        ).pack(side=tk.RIGHT, padx=5, pady=2)

        # 0925:語言切換(顯示「要切換過去的語言」;「中文」兩字一律畫成圖片,英文模式下才不會變方塊)
        self.btn_lang = self._btn("EN", "#2c3e50", "#3d5166", self._toggle_lang, title_bar)
        self.btn_lang._i18n_force_img = True
        self.btn_lang.pack(side=tk.RIGHT, padx=5, pady=2)
        self._sync_lang_btn()

        self._fullscreen = False
        self.btn_fullscreen = self._btn(
            "Fullscreen", "#34495e", "#4a6278",
            self._toggle_fullscreen, title_bar
        )
        self.btn_fullscreen.pack(side=tk.RIGHT, padx=5, pady=2)
        self.lbl_ready_chips = tk.Label(
            title_bar, text="MTR:… MDL:… CAM:…",
            font=self._font_bold, fg="#f39c12", bg="#16213e",
        )
        self.lbl_ready_chips.pack(side=tk.RIGHT, padx=(4, 8), pady=2)

        # 0925:馬達錯誤橫幅(標題列下方,紅底;15 秒後自動收起)
        self._title_bar = title_bar
        self._err_banner = tk.Label(self.root, text="", bg="#c0392b", fg="white",
                                    font=self._font_bold, anchor=tk.W, padx=12, pady=3)
        self._err_banner_job = None

        # ── Status bar(0925:右側加資源監視:CPU / 相機 fps / 對焦取樣率 / 介面延遲)──
        status_frame = tk.Frame(self.root, bg="#0d0d1a")
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self._mon_lbl = tk.Label(
            status_frame, text="", font=self._font_small, fg="#7f8c9b", bg="#0d0d1a",
            anchor=tk.E, padx=10, pady=3,
        )
        self._mon_lbl.pack(side=tk.RIGHT)
        tk.Label(
            status_frame, textvariable=self.status_var,
            font=self._font_small, fg="#aaaaaa", bg="#0d0d1a",
            anchor=tk.W, padx=10, pady=3,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._mon_start()
        self.root.after(500, self._af_panel_tick)
        self.root.after(300, self._restore_algo_pref)

        # ── Main container (left pane + sidebar) ──
        main_container = tk.Frame(self.root, bg="#1a1a2e")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5, side=tk.TOP)
        self._main_container = main_container   # 給「晶圓對位測試」嵌入面板停靠用

        # Sidebar on the right (widened) — scrollable so content below MPU Sensor
        # is still reachable on short screens.
        sidebar_outer = tk.Frame(main_container, bg="#16213e", width=420)
        sidebar_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        sidebar_outer.pack_propagate(False)
        _sb_canvas = tk.Canvas(sidebar_outer, bg="#16213e", highlightthickness=0)
        _sb_vsb = tk.Scrollbar(sidebar_outer, orient="vertical", command=_sb_canvas.yview)
        _sb_canvas.configure(yscrollcommand=_sb_vsb.set)
        _sb_vsb.pack(side=tk.RIGHT, fill=tk.Y)
        _sb_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sidebar = tk.Frame(_sb_canvas, bg="#16213e", padx=12, pady=12)
        self._sb_canvas = _sb_canvas
        self._sb_sidebar = sidebar
        _sb_win = _sb_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>",
                     lambda e: _sb_canvas.configure(scrollregion=_sb_canvas.bbox("all")))
        _sb_canvas.bind("<Configure>",
                        lambda e: _sb_canvas.itemconfig(_sb_win, width=e.width))

        def _sb_wheel(event):
            if event.num == 5 or event.delta < 0:
                _sb_canvas.yview_scroll(1, "units")
            elif event.num == 4 or event.delta > 0:
                _sb_canvas.yview_scroll(-1, "units")

        def _sb_bind_wheel(_=None):
            _sb_canvas.bind_all("<Button-4>", _sb_wheel)
            _sb_canvas.bind_all("<Button-5>", _sb_wheel)
            _sb_canvas.bind_all("<MouseWheel>", _sb_wheel)

        def _sb_unbind_wheel(_=None):
            _sb_canvas.unbind_all("<Button-4>")
            _sb_canvas.unbind_all("<Button-5>")
            _sb_canvas.unbind_all("<MouseWheel>")

        sidebar_outer.bind("<Enter>", _sb_bind_wheel)
        sidebar_outer.bind("<Leave>", _sb_unbind_wheel)
        self._build_sidebar(sidebar)

        # Left pane for camera and motor panel
        self.left_pane = tk.Frame(main_container, bg="#1a1a2e")
        self.left_pane.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Camera container inside left pane
        self._cam_frame = tk.Frame(self.left_pane, bg="#0f0f23")
        self._cam_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._cam_frame.bind("<Configure>", self._on_cam_frame_configure)

        # Canvas placed inside _cam_frame with correct aspect ratio
        self.canvas = tk.Canvas(
            self._cam_frame, bg="#0f0f23",
            highlightthickness=2, highlightbackground="#4a90d9"
        )
        self.canvas.place(x=0, y=0, width=640, height=480)
        self.root.after(0, self._refresh_ready_chips)

        # ── Motor panel (bottom of left pane, above status bar) ──
        self.motor_frame = tk.Frame(self.left_pane, bg="#16213e", padx=12, pady=8)
        self.motor_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
        self.motor_panel_visible = True
        self._build_motor_panel(self.motor_frame)
        self.root.after(100, lambda: self._set_speed_preset("5"))

    def _on_cam_frame_configure(self, event):
        """Resize canvas to fill the entire camera pane (max preview area)."""
        fw, fh = event.width, event.height
        if fw < 2 or fh < 2:
            return
        self.canvas.place(x=0, y=0, width=fw, height=fh)

    # ── Sidebar ───────────────────────────────────────────────────────────────

    def _build_sidebar(self, parent):
        def section(text):
            tk.Label(parent, text=text, font=self._font_bold,
                     fg="#7eb8f7", bg="#16213e").pack(anchor=tk.W, pady=(6, 2))

        self._cam_label = tk.StringVar()
        self._res_label = tk.StringVar()

        def _cam_select(event=None):
            sel = self._cam_label.get()
            if not sel:
                self.camera_source.set("")
                return
            for src, lbl in self.available_cameras:
                if lbl == sel:
                    self.camera_source.set(src)
                    break

        def _res_select(event=None):
            sel = self._res_label.get()
            for w, h, lbl in RESOLUTIONS:
                if lbl == sel:
                    if self.cam.running:
                        ok = self.cam.set_resolution(w, h)
                        if ok:
                            rw, rh = self.cam.resolution
                            self.lbl_res.config(text=f"Resolution:  {rw}x{rh}")
                            self.status_var.set(f"Resolution set to {rw}x{rh}")
                            try:
                                from align.config import SETTINGS, sync_roi_for_frame
                                from align.logging import det_log as _det_log
                                sync_roi_for_frame(rw, rh)
                                roi = self.cam.current_frame
                                if roi is not None:
                                    sync_roi_for_frame(roi.shape[1], roi.shape[0])
                                _det_log(f"CAMERA resolution={rw}x{rh} "
                                         f"roi={SETTINGS.get('roi_center')}")
                            except Exception:
                                pass
                        else:
                            self.status_var.set(f"[!] Failed to set {w}x{h}")
                    else:
                        self.status_var.set(f"Resolution will apply on Connect: {w}×{h}")
                    break

        # Camera + Resolution on ONE row (left = camera, right = resolution)
        cam_res_row = tk.Frame(parent, bg="#16213e")
        cam_res_row.pack(fill=tk.X, pady=(6, 4))
        _cam_col = tk.Frame(cam_res_row, bg="#16213e")
        _cam_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Label(_cam_col, text="Camera", font=self._font_bold,
                 fg="#7eb8f7", bg="#16213e", anchor=tk.W).pack(fill=tk.X)
        self.cam_cb = ttk.Combobox(_cam_col, textvariable=self._cam_label,
                                   state="readonly", width=12)
        self.cam_cb.pack(fill=tk.X)
        self.cam_cb.bind("<<ComboboxSelected>>", _cam_select)
        _res_col = tk.Frame(cam_res_row, bg="#16213e")
        _res_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        tk.Label(_res_col, text="Resolution", font=self._font_bold,
                 fg="#7eb8f7", bg="#16213e", anchor=tk.W).pack(fill=tk.X)
        self.res_cb = ttk.Combobox(_res_col, textvariable=self._res_label,
                                   state="readonly", width=12,
                                   values=[r[2] for r in RESOLUTIONS])
        self.res_cb.pack(fill=tk.X)
        self.res_cb.bind("<<ComboboxSelected>>", _res_select)
        _default_res = "1920×1080 (FHD 1080p)"
        self._res_label.set(_default_res)

        def _rescan(try_release=False):
            if try_release:
                freed = release_camera_holders()
                if freed:
                    self.status_var.set(f"Released: {', '.join(freed)}")
            self.available_cameras = scan_cameras(try_release=False)
            new_labels = [lbl for _, lbl in self.available_cameras]
            self.cam_cb["values"] = new_labels
            if new_labels:
                self._cam_label.set(new_labels[0])
                self.btn_connect.config(state=tk.NORMAL)
            else:
                self._cam_label.set("")
                self.btn_connect.config(state=tk.DISABLED)
            _cam_select()
            self.status_var.set(
                f"Scan: {len(new_labels)} camera(s)"
                + (" — if no camera, press Release cam then Rescan" if not new_labels else ""))

        def _release_cam():
            freed = release_camera_holders()
            if freed:
                self.status_var.set(f"Released camera lock: {', '.join(freed)}")
            else:
                self.status_var.set("No process was locking /dev/video*")
            _rescan(try_release=False)

        cam_btn_frame = tk.Frame(parent, bg="#16213e")
        cam_btn_frame.pack(fill=tk.X, pady=(0, 4))

        self._btn("Release cam", "#8e44ad", "#9b59b6", _release_cam, cam_btn_frame).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2)
        )

        self._btn("Rescan", "#2c3e50", "#3d5166", lambda: _rescan(False), cam_btn_frame).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 2)
        )

        self.btn_connect = self._btn(
            "Connect", "#27ae60", "#2ecc71", self._toggle_camera, cam_btn_frame,
            state=tk.NORMAL if self.available_cameras else tk.DISABLED
        )
        self.btn_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        # Initial populate (startup scan with stderr suppressed)
        _rescan(try_release=False)

        # Collapsible Capture / Record (collapsed by default — click header to open)
        self._cap_collapsed = True
        cap_hdr = tk.Label(parent, text="> Capture / Record", font=self._font_bold,
                           fg="#7eb8f7", bg="#16213e", cursor="hand2")
        cap_hdr.pack(anchor=tk.W, pady=(6, 2))
        cap_btn_frame = tk.Frame(parent, bg="#16213e")
        # not packed initially -> collapsed

        self.btn_snap = self._btn("Snap", "#2980b9", "#3498db",
                                  self._snapshot, cap_btn_frame, state=tk.DISABLED)
        self.btn_snap.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.btn_record = self._btn("Record", "#8e44ad", "#9b59b6",
                                    self._toggle_record, cap_btn_frame, state=tk.DISABLED)
        self.btn_record.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        def _toggle_cap(_=None):
            self._cap_collapsed = not self._cap_collapsed
            if self._cap_collapsed:
                cap_btn_frame.pack_forget()
                cap_hdr.config(text="> Capture / Record")
            else:
                cap_btn_frame.pack(fill=tk.X, pady=4, after=cap_hdr)
                cap_hdr.config(text="v Capture / Record")
        cap_hdr.bind("<Button-1>", _toggle_cap)

        # ── Autofocus (collapsible) ───────────────────────────────────────────
        from ui.panels.af_panel import build_af_panel
        build_af_panel(parent, self)

        # ── Align workflow (steps 1–5, replaces left dock panel) ─────────────
        from ui.panels.workflow_panel import build_workflow_panel
        build_workflow_panel(parent, self)

        # ── Live stats (collapsible) ─────────────────────────────────────────
        self._stats_collapsed = True
        stats_hdr = tk.Label(parent, text="> Live stats", font=self._font_bold,
                             fg="#7eb8f7", bg="#16213e", cursor="hand2")
        stats_hdr.pack(anchor=tk.W, pady=(6, 2))
        stats_frame = tk.Frame(parent, bg="#16213e")

        self.lbl_fps   = tk.Label(stats_frame, text="FPS:  --",
                                  fg="#cccccc", bg="#16213e", font=self._font_base, anchor=tk.W)
        self.lbl_fps.pack(fill=tk.X)
        self.lbl_res   = tk.Label(stats_frame, text="Resolution:  --",
                                  fg="#cccccc", bg="#16213e", font=self._font_base, anchor=tk.W)
        self.lbl_res.pack(fill=tk.X)
        self.lbl_focus = tk.Label(stats_frame, text="Focus score:  --",
                                  fg="#f39c12", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_focus.pack(fill=tk.X)
        self.lbl_rec   = tk.Label(stats_frame, text="Rec time:  --",
                                  fg="#e74c3c", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_rec.pack(fill=tk.X)

        def _toggle_stats(_=None):
            self._stats_collapsed = not self._stats_collapsed
            if self._stats_collapsed:
                stats_frame.pack_forget()
                stats_hdr.config(text="> Live stats")
            else:
                stats_frame.pack(fill=tk.X, pady=2, after=stats_hdr)
                stats_hdr.config(text="v Live stats")
        stats_hdr.bind("<Button-1>", _toggle_stats)

        # MPU Sensor — collapsible
        self._mpu_collapsed = True
        mpu_hdr = tk.Label(parent, text="> MPU Sensor", font=self._font_bold,
                           fg="#7eb8f7", bg="#16213e", cursor="hand2")
        mpu_hdr.pack(anchor=tk.W, pady=(6, 2))
        mpu_frame = tk.Frame(parent, bg="#16213e")
        self.mpu_active = tk.BooleanVar(value=True)
        self._mpu_watchdog_id = None   # cancel handle for MPU watchdog timer

        def _toggle_mpu(_=None):
            self._mpu_collapsed = not self._mpu_collapsed
            if self._mpu_collapsed:
                mpu_frame.pack_forget()
                mpu_hdr.config(text="> MPU Sensor")
            else:
                mpu_frame.pack(fill=tk.X, pady=2, after=mpu_hdr)
                mpu_hdr.config(text="v MPU Sensor")
        mpu_hdr.bind("<Button-1>", _toggle_mpu)

        def _on_mpu_checkbox():
            if self.af.mc:
                if self.af.mc.mpu_hw_error:
                    self.mpu_active.set(False)
                    self.status_var.set(
                        f"[!] MPU hardware error: {self.af.mc.mpu_hw_error_msg} — cannot enable")
                    return
                try:
                    if self.mpu_active.get():
                        self.af.mc.mpu_on()
                        self.status_var.set("* MPU stream turned ON")
                        self._mpu_last_data_time = time.time()
                        self._schedule_mpu_watchdog()
                    else:
                        if self._mpu_watchdog_id is not None:
                            self.root.after_cancel(self._mpu_watchdog_id)
                            self._mpu_watchdog_id = None
                        self.af.mc.mpu_off()
                        self.status_var.set("* MPU stream turned OFF")
                except Exception as e:
                    self.status_var.set(f"* MPU toggle failed: {e}")

        self._mpu_hw_warn_lbl = tk.Label(
            mpu_frame, text="", fg="#ff4444", bg="#16213e",
            font=self._font_small, anchor=tk.W, wraplength=220
        )
        self._mpu_hw_warn_lbl.pack(fill=tk.X)

        cb_mpu = tk.Checkbutton(
            mpu_frame, text="Enable MPU Sensor", variable=self.mpu_active,
            bg="#16213e", fg="#e2e2e2", selectcolor="#0f0f23",
            activebackground="#16213e", activeforeground="white",
            font=self._font_base, command=_on_mpu_checkbox
        )
        cb_mpu.pack(anchor=tk.W, pady=(0, 4))
        self._mpu_cb_widget = cb_mpu

        self.lbl_mpu_pitch_roll = tk.Label(mpu_frame, text="Pitch: -- | Roll: --",
                                           fg="#00ffcc", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_mpu_pitch_roll.pack(fill=tk.X)

        self.lbl_mpu_accel = tk.Label(mpu_frame, text="Accel: X:-- Y:-- Z:-- (g)", fg="#cccccc", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_accel.pack(fill=tk.X, pady=(2, 0))

        self.lbl_mpu_gyro = tk.Label(mpu_frame, text="Gyro:  X:-- Y:-- Z:-- (°/s)", fg="#cccccc", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_gyro.pack(fill=tk.X, pady=(2, 0))

        self.lbl_mpu_temp  = tk.Label(mpu_frame, text="MPU Temp:  --",
                                      fg="#aaaaaa", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_temp.pack(fill=tk.X, pady=(2, 0))

        self.lbl_tilt_log = tk.Label(
            mpu_frame, text="Tilt log: starting...",
            fg="#88ccff", bg="#16213e", font=self._font_small, anchor=tk.W, wraplength=300,
        )
        self.lbl_tilt_log.pack(fill=tk.X, pady=(4, 0))

        self.lbl_tilt_advice = tk.Label(
            mpu_frame, text="V1 tilt analysis: --",
            fg="#ffcc88", bg="#16213e", font=self._font_small, anchor=tk.W, wraplength=300,
        )
        self.lbl_tilt_advice.pack(fill=tk.X, pady=(2, 0))

        tk.Checkbutton(
            mpu_frame, text="Auto-level while V1 runs (V3 fast Roll compensation)",
            variable=self.auto_v3_level,
            bg="#16213e", fg="#aaddff", selectcolor="#0f0f23",
            activebackground="#16213e", font=self._font_small,
        ).pack(anchor=tk.W, pady=(2, 0))
        tk.Label(
            mpu_frame,
            text="Joystick A0/A1 = V3 platform | V1 = W/S or V1 button (Remote)",
            fg="#888888", bg="#16213e", font=self._font_small, anchor=tk.W, wraplength=300,
        ).pack(fill=tk.X, pady=(0, 2))

    # ── 對焦面板(0925):演算法切換 / 全自動測試 / 重設學習值 / 結果 / Z ─────────
    def _apply_focus_feed(self):
        """依目前演算法接好銳利度來源:每幀直送(54 Hz)或原本的預覽回呼。"""
        self._af_direct = bool(getattr(self.af, "WANT_DIRECT_FOCUS", False))
        if self._af_direct:
            os.environ["FOCUS_EVERY_N_FRAMES"] = "1"
            self.cam.on_focus = self.af.tick_focus_direct
        else:
            os.environ["FOCUS_EVERY_N_FRAMES"] = "3"
            self.cam.on_focus = None

    def _switch_algo(self, name):
        cur = getattr(self.af, "ALGO", "legacy")
        if name == cur:
            return
        if self.af.enabled:
            self.status_var.set("[!] Stop autofocus before switching algorithm")
            self.cb_algo.set(cur)
            return
        from autofocus_controller import controller_class
        new = controller_class(name)(motor_ctrl=self.af.mc)
        new.mc = self.af.mc
        new.sync_move_fn = self._af_sync_move
        new.on_state_change = self._on_af_state_change
        self.af = new
        self._apply_focus_feed()
        self._i18n.set_pref("algo", name)
        self.cb_algo.set(getattr(new, "ALGO", name))
        self.status_var.set(f"* AF algorithm: {getattr(new, 'ALGO', name)}")
        print(f"[AF] 介面切換演算法 → {getattr(new, 'ALGO', name)}(每幀直送={self._af_direct})")

    def _restore_algo_pref(self):
        name = self._i18n.get_pref("algo")
        if name and name != getattr(self.af, "ALGO", "legacy") and not self.af.enabled:
            self._switch_algo(name)

    def _start_autotest(self):
        if self.af.enabled:
            self.status_var.set("[!] Stop autofocus first")
            return
        if not hasattr(self.af, "autotest_n"):
            self.status_var.set("[!] This algorithm has no autotest")
            return
        self.af.autotest_n = 5
        if hasattr(self.af, "autotest_mode"):
            self.af.autotest_mode = "repeat"
        self._toggle_af()

    def _start_ladder(self):
        """1001:遠近階梯測試(smart6 RobustMixin 才有):先對焦,之後回焦點往轉糊方向 3000~36000 step 再對焦。"""
        if self.af.enabled:
            self.status_var.set("[!] Stop autofocus first")
            return
        if not getattr(self.af, "LADDER_OK", False):
            self.status_var.set("[!] Ladder test needs a 1005 algorithm (*3)")
            return
        self.af.autotest_mode = "ladder"
        self.af.autotest_n = 2          # 實際次數由演算法依 LADDER 設定
        self._toggle_af()

    # ── 1011 測試進度格 ──────────────────────────────────────────────────────
    def _tally_path(self):
        from align.af import controller as _c
        return os.path.join(getattr(_c, "AF_LOG_DIR", "."), "test_tally.json")

    def _tally_load(self):
        if getattr(self, "_tally", None) is None:
            try:
                with open(self._tally_path(), encoding="utf-8") as f:
                    self._tally = json.load(f)
            except Exception:
                self._tally = {}
        return self._tally

    def _tally_save(self):
        try:
            with open(self._tally_path(), "w", encoding="utf-8") as f:
                json.dump(self._tally, f, ensure_ascii=False)
        except Exception as e:
            print(f"[AF] 測試進度存檔失敗:{e!r}")

    def _tally_key(self):
        pos = self.cb_pos.get() if hasattr(self, "cb_pos") else "A"
        return f"{getattr(self.af, 'ALGO', 'legacy')}|{pos}"

    def _tally_record(self, lr):
        t = self._tally_load().setdefault(self._tally_key(), {})
        if lr.get("side") and lr.get("dclass"):
            ok = lr.get("reason") == "converged" and not lr.get("suspect") and (
                not lr.get("mem") or lr["final"] >= 0.9 * lr["mem"])
            cell = t.setdefault(f"{lr['side']}|{lr['dclass']}", [0, 0])
            cell[0] += int(ok)
            cell[1] += 1
        else:
            t["fail"] = t.get("fail", 0) + 1
        self._tally_save()

    def _tally_show(self):
        if not hasattr(self, "lbl_tally"):
            return
        t = self._tally_load().get(self._tally_key(), {})
        for (side, cls), lb in self.lbl_tally.items():
            ok, n = t.get(f"{side}|{cls}", [0, 0])
            lb.config(text=f"{ok}/{n}", fg=("#e2e2e2" if n == 0 else "#2ecc71" if ok == n and n >= 3
                                            else "#f39c12" if ok == n else "#e74c3c"))
        self.lbl_tally_fail.config(text=f"Not found: {t.get('fail', 0)}")

    def _tally_clear(self):
        self._tally_load().pop(self._tally_key(), None)
        self._tally_save()
        self._tally_show()

    def _reset_learned(self):
        if self.af.enabled:
            self.status_var.set("[!] Stop autofocus first")
            return
        p = getattr(self.af, "_learn_path", None)
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception as e:
            print(f"[AF] 刪除學習值失敗:{e!r}")
        try:
            from align.af import smart4 as _h4
            direct = bool(getattr(self.af, "WANT_DIRECT_FOCUS", False))
            if hasattr(self.af, "_lat"):
                from align.af import smart5 as _s5
                self.af._lat = _s5.LAT_DIRECT0 if direct else _h4.LAT0
            if hasattr(self.af, "_w_est"):
                self.af._w_est = _h4.W0
            if hasattr(self.af, "_dir_prior"):
                self.af._dir_prior = 1
            # 1001:記憶真峰(各版本共用)一起清掉
            mp = getattr(self.af, "_mem_path", None)
            if mp and os.path.exists(mp):
                os.remove(mp)
            if hasattr(self.af, "_mem_peak"):
                self.af._mem_peak, self.af._mem_miss = None, 0
        except Exception as e:
            print(f"[AF] 重設學習值:{e!r}")
        self.status_var.set("* Learned values reset")

    def _af_panel_tick(self):
        """每 0.5 秒更新對焦面板:全自動測試進度 / 最後結果 / Z 估計。"""
        try:
            af = self.af
            lr = getattr(af, "last_result", None)
            n_at = int(getattr(af, "autotest_n", 0) or 0)
            if af.enabled and n_at > 1:
                kind = "Ladder" if getattr(af, "autotest_mode", "") == "ladder" else "Autotest"
                self.lbl_af_result.config(
                    text=f"{kind} {getattr(af, '_cycle', 0) + 1}/{n_at} · {af.elapsed_s():.1f}s")
            elif lr and lr.get("mem"):
                # 1001:以記憶真峰為基準(0925 的「本次最高」在停到小山丘時也會顯示 100%)
                pct = lr["final"] / lr["mem"]
                self.lbl_af_result.config(
                    text=(f"Result:  {lr['final']:.0f} (suspect: {pct:.0%} of known peak) · {lr['sec']:.1f}s"
                          if lr.get("suspect") else
                          f"Result:  {lr['final']:.0f} ({pct:.0%} of known peak) · {lr['sec']:.1f}s"))
            elif lr:
                ratio = lr["final"] / lr["best"] if lr.get("best") else None
                self.lbl_af_result.config(
                    text=(f"Result:  {lr['final']:.0f} ({ratio:.0%} of best) · {lr['sec']:.1f}s" if ratio
                          else f"Result:  {lr['final']:.0f} · {lr['sec']:.1f}s"))
            if lr is not None and lr is not getattr(self, "_tally_last", None):
                self._tally_last = lr
                if getattr(self, "_tally_armed", False):
                    self._tally_record(lr)
            self._tally_armed = True
            self._tally_show()
            z = getattr(af, "_z", None)
            pz = getattr(af, "last_peak_z", None)
            if z is not None:
                self.lbl_af_z.config(text=(f"Z (AF est.):  {z:+.0f} step · last peak {pz:+.0f}" if pz is not None
                                           else f"Z (AF est.):  {z:+.0f} step"))
        except Exception:
            pass
        self.root.after(500, self._af_panel_tick)

    def _show_error_banner(self, msg):
        """馬達錯誤:紅色橫幅 15 秒,並寫進對焦 log(對焦中才有開 log)。"""
        try:
            self._err_banner.config(text=msg)
            if not self._err_banner.winfo_ismapped():
                self._err_banner.pack(fill=tk.X, side=tk.TOP, after=self._title_bar)
            if self._err_banner_job is not None:
                self.root.after_cancel(self._err_banner_job)
            self._err_banner_job = self.root.after(15000, self._hide_error_banner)
            if getattr(self.af, "enabled", False) and hasattr(self.af, "_log"):
                self.af._log(f"[MOTOR-ERROR] {msg}")
        except Exception as e:
            print(f"[UI] error banner: {e!r}")

    def _hide_error_banner(self):
        self._err_banner_job = None
        try:
            self._err_banner.pack_forget()
        except Exception:
            pass

    # ── 資源監視(0925)──────────────────────────────────────────────────────
    def _mon_start(self):
        try:
            import psutil
            self._psutil = psutil
            self._proc = psutil.Process()
            psutil.cpu_percent(None)
            self._proc.cpu_percent(None)
        except Exception:
            self._psutil = None
        self._lag_max = 0.0
        self._mon_t0 = time.time()                 # 啟動後 10 秒內(載入模型、建介面)只顯示數字不警告
        self._lag_expect = time.time() + 0.25
        self.root.after(250, self._lag_probe)
        self.root.after(2000, self._mon_tick)

    def _lag_probe(self):
        now = time.time()
        self._lag_max = max(self._lag_max, now - self._lag_expect)
        self._lag_expect = now + 0.25
        self.root.after(250, self._lag_probe)

    def _mon_tick(self):
        """每 2 秒更新:整機 CPU、本程式 CPU、相機 fps、對焦取樣率/單次耗時、介面延遲。超過門檻變色。"""
        try:
            lag_ms = max(0.0, self._lag_max) * 1000.0
            self._lag_max = 0.0
            sys_cpu = app_cpu = None
            if self._psutil is not None:
                sys_cpu = self._psutil.cpu_percent(None)
                app_cpu = self._proc.cpu_percent(None)
            cam_on = bool(getattr(self.cam, "running", False))
            fps = float(getattr(self.cam, "live_fps", 0.0) or 0.0) if cam_on else 0.0
            fhz = float(getattr(self.cam, "focus_hz", 0.0) or 0.0) if cam_on else 0.0
            fms = float(getattr(self.cam, "focus_ms", 0.0) or 0.0)
            txt = (f"CPU {sys_cpu:.0f}% · app {app_cpu:.0f}% · cam {fps:.0f}fps · "
                   f"focus {fhz:.0f}Hz/{fms:.1f}ms · UI lag {lag_ms:.0f}ms") if sys_cpu is not None else \
                  f"cam {fps:.0f}fps · focus {fhz:.0f}Hz/{fms:.1f}ms · UI lag {lag_ms:.0f}ms"
            warm = time.time() - self._mon_t0 >= 10.0
            red = warm and ((sys_cpu or 0) >= 95 or lag_ms >= 300 or (cam_on and fps < 10))
            orange = warm and ((sys_cpu or 0) >= 80 or lag_ms >= 120 or (cam_on and fps < 25))
            self._mon_lbl.config(text=txt, fg="#e74c3c" if red else ("#f39c12" if orange else "#7f8c9b"))
            if red:
                print(f"[monitor] 注意:{txt}")
        except Exception as e:
            print(f"[monitor] {e!r}")
        self.root.after(2000, self._mon_tick)

    def _toggle_lang(self):
        self._i18n.toggle()
        self._sync_lang_btn()
        self.root.title(self._i18n.translate("Microscope Visual Servo System"))

    def _sync_lang_btn(self):
        # 中文模式時按鈕顯示 EN(切到英文);英文模式時顯示「中文」
        self.btn_lang.config(text="EN" if self._i18n.LANG == "zh" else "中文")

    def _open_output_dir(self):
        path = os.path.abspath(OUTPUT_DIR)
        try:
            if platform.system().lower() == "windows":
                os.startfile(path)  # type: ignore[attr-defined]
            elif platform.system().lower() == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open folder: {e}")

    def _btn(self, text, bg, active_bg, command, parent, state=tk.NORMAL, *, compact=False, width=None):
        font = self._font_base if compact else self._font_bold
        pady = 1 if compact else 2
        b = tk.Button(
            parent, text=text, font=font,
            bg=bg, activebackground=active_bg,
            fg="white", activeforeground="white",
            relief=tk.FLAT, bd=0, padx=6, pady=pady,
            cursor="hand2", state=state, command=command,
        )
        if width is not None:
            b.config(width=width)
        b.bind("<Enter>", lambda e: b.config(bg=active_bg) if b["state"] != tk.DISABLED else None)
        b.bind("<Leave>", lambda e: b.config(bg=bg)        if b["state"] != tk.DISABLED else None)
        return b

    def _init_align_workflow(self):
        """Embed align workflow (steps 1–5) in right sidebar — no left dock panel."""
        if getattr(self, "_wa_panel", None) is not None:
            return
        try:
            import wafer_align as wa
        except Exception as e:
            self.status_var.set(f"[!] Align workflow failed: {e}")
            return
        try:
            self._wa_panel = wa.AlignGUI(
                self._workflow_frame,
                mc=self.af.mc,
                get_frame_fn=lambda: getattr(self, "_latest_raw", None),
                embed=True,
                sidebar_mode=True,
                host_app=self,
            )
            if self.af.mc is not None:
                self._wa_panel.set_motor_controller(self.af.mc)
            self.status_var.set("* Align workflow ready (right sidebar)")
            if self.cam.running:
                self.root.after(300, self._wa_panel._maybe_auto_start_detection)
            self._refresh_sidebar_scroll()
        except Exception as e:
            self._wa_panel = None
            self.status_var.set(f"[!] Align workflow UI error: {e}")

    def _refresh_sidebar_scroll(self):
        try:
            c = getattr(self, "_sb_canvas", None)
            if c is not None:
                c.update_idletasks()
                c.configure(scrollregion=c.bbox("all"))
        except Exception:
            pass

    # ── Wafer Align Test (legacy left dock — kept for manual toggle only) ─────
    def _open_wafer_align_test(self):
        """Legacy: open left dock panel. Normal flow uses _init_align_workflow in sidebar."""
        if getattr(self, "_wa_panel", None) is not None and getattr(self, "_wa_dock", None) is None:
            self.status_var.set("* Align workflow is in the right sidebar (no left panel)")
            return
        # 已經停靠著 -> 再按一次當作「關閉」
        if getattr(self, "_wa_dock", None) is not None:
            try:
                if getattr(self, "_wa_panel", None) is not None:
                    self._wa_panel._alive = False   # 先停掉面板的 after 輪詢
            except Exception:
                pass
            try:
                self._wa_dock.destroy()
            except Exception:
                pass
            self._wa_dock = None
            self._wa_panel = None
            try:
                self.btn_wafer_align.config(text="Open Wafer Align Test")
            except Exception:
                pass
            # 只在當初有「加寬視窗」時才縮回（全螢幕時沒加寬，就不要亂動）
            if getattr(self, "_wa_widened", False):
                try:
                    self.root.update_idletasks()
                    w = self.root.winfo_width(); h = self.root.winfo_height()
                    self.root.geometry(f"{max(900, w - self._WA_DOCK_W)}x{h}")
                except Exception:
                    pass
            self._wa_widened = False
            self.status_var.set("* Wafer Align Test closed")
            return
        try:
            import wafer_align as wa
        except Exception as e:
            messagebox.showerror("Wafer Align Test", f"Failed to load wafer_align:\n{e}")
            return
        # ── 自適應騰出面板空間 ───────────────────────────────────────────────
        # 視窗若還有空間可長大 -> 加寬視窗；若已最大化／貼到螢幕邊 -> 不加寬，
        # 改讓面板與相機共用現有寬度（相機縮一點），確保「全螢幕也看得到面板」。
        try:
            self.root.update_idletasks()
            w = self.root.winfo_width(); h = self.root.winfo_height()
            screen_w = self.root.winfo_screenwidth()
        except Exception:
            w, h, screen_w = 1280, 720, 1920
        try:
            maximized = bool(self.root.attributes("-zoomed"))
        except Exception:
            maximized = False
        # 視窗右緣已接近螢幕右緣，也視為「沒空間長大」
        try:
            near_edge = (self.root.winfo_rootx() + w) >= (screen_w - 30)
        except Exception:
            near_edge = False
        room_to_grow = (not maximized) and (not near_edge) and \
                       (w + self._WA_DOCK_W <= screen_w - 20)
        if room_to_grow:
            try:
                self.root.geometry(f"{w + self._WA_DOCK_W}x{h}")
            except Exception:
                pass
            dock_w = self._WA_DOCK_W
            self._wa_widened = True
        else:
            # 沒空間加寬：把面板塞進現有視窗（相機讓位），保證面板可見。
            # 相機至少保留 ~440px、sidebar 320px。
            dock_w = max(360, min(self._WA_DOCK_W, w - 760))
            self._wa_widened = False
        # 停靠在主容器右側（sidebar 左邊）。關鍵：用 before=left_pane 讓 dock 在
        # 「寬度很大的左側相機/馬達面板」之前先拿到自己的寬度，否則會被擠成 0px
        # （這就是先前全螢幕點開卻看不到面板的真正原因）。
        dock = tk.Frame(self._main_container, bg="#16213e", width=dock_w)
        try:
            dock.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0),
                      before=self.left_pane)
        except Exception:
            dock.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        dock.pack_propagate(False)
        self._wa_dock = dock
        try:
            self._wa_panel = wa.AlignGUI(
                dock,
                mc=self.af.mc,
                get_frame_fn=lambda: getattr(self, "_latest_raw", None),
                embed=True,
            )
        except Exception as e:
            try: dock.destroy()
            except Exception: pass
            self._wa_dock = None
            self._wa_panel = None
            messagebox.showerror("Wafer Align Test", f"Failed to build panel:\n{e}")
            return
        try:
            self.btn_wafer_align.config(text="[X] Close Wafer Align Test")
        except Exception:
            pass
        if self.af.mc is None:
            self.status_var.set("* Wafer Align Test open (no motor — settings only)")
        elif self._latest_raw is None:
            self.status_var.set("* Wafer Align Test open — connect the camera in this window first")
        else:
            self.status_var.set("* Wafer Align Test open")
        # 強制重排版面，全螢幕時面板才會立即顯示出來
        try:
            self.root.update_idletasks()
        except Exception:
            pass
        if os.environ.get("CV5_UI_SCREENSHOTS", "0").strip().lower() in ("1", "true", "yes"):
            self.root.after(1800, lambda: self._save_ui_screenshot("wafer_panel"))

    def _register_motor_callbacks(self):
        if not self.af.mc:
            return
        try:
            self.af.mc.add_event_callback(self._on_motor_event)
        except Exception as e:
            print(f"[UI] Failed to register motor events: {e}")
        self.root.after(2000, self._check_mpu_hw_error)
        self.root.after(400, self._sync_control_mode_from_board)
        self.root.after(600, self._auto_enable_mpu_display)
        self.root.after(750, lambda: self._force_mode("REMOTE"))

    def on_motor_ready(self, mc):
        """Background motor connect finished (main.py thread → Tk main)."""
        from align.logging import det_log
        self.af.mc = mc
        self._ready_state["motor"] = "ok" if mc else "skip"
        self._refresh_ready_chips()
        if mc:
            port = getattr(mc, "motor_port", None) or "?"
            det_log(f"MOTOR connected port={port}")
            self._register_motor_callbacks()
            self.status_var.set("* Motor ready — sensor zeroing in background, keyboard control available now")
        else:
            self.status_var.set("* Motor simulation mode")
        panel = getattr(self, "_wa_panel", None)
        if panel is not None:
            try:
                panel.set_motor_controller(mc)
            except Exception as e:
                from align.logging import det_log
                det_log(f"MOTOR panel bind failed: {e}")

    def on_model_ready(self, ok: bool):
        self._ready_state["model"] = "ok" if ok else "fail"
        self._refresh_ready_chips()

    def on_camera_ready(self, ok: bool):
        self._ready_state["camera"] = "ok" if ok else "pending"
        self._refresh_ready_chips()

    def _refresh_ready_chips(self):
        lbl = getattr(self, "lbl_ready_chips", None)
        if lbl is None:
            return
        sym = {"pending": "…", "ok": "OK", "fail": "ERR", "skip": "SIM"}
        parts = []
        for key, abbr in (("motor", "MTR"), ("model", "MDL"), ("camera", "CAM")):
            st = self._ready_state.get(key, "pending")
            parts.append(f"{abbr}:{sym.get(st, '?')}")
        motor_done = self._ready_state.get("motor") in ("ok", "skip")
        all_ok = (
            motor_done
            and self._ready_state.get("model") == "ok"
            and self._ready_state.get("camera") == "ok"
        )
        if all_ok:
            lbl.config(text="READY", fg="#2ecc71")
        else:
            lbl.config(text="  ".join(parts), fg="#f39c12")

    def _save_ui_screenshot(self, tag: str = "ui"):
        """Save full window PNG for UI review (project _ui_screenshots/)."""
        import datetime
        try:
            self.root.update_idletasks()
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            w = max(1, self.root.winfo_width())
            h = max(1, self.root.winfo_height())
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            out_dir = os.path.join(base, "_ui_screenshots")
            os.makedirs(out_dir, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(out_dir, f"ui_{tag}_{ts}.png")
            try:
                from PIL import ImageGrab
                img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
                img.save(path)
                self.status_var.set(f"* UI screenshot saved: {path}")
                print(f"[UI] screenshot {path} ({w}x{h})", flush=True)
                return path
            except Exception as grab_err:
                if self._latest_raw is not None:
                    import cv2
                    path = os.path.join(out_dir, f"camera_{tag}_{ts}.jpg")
                    cv2.imwrite(path, self._latest_raw)
                    print(f"[UI] window grab failed ({grab_err}); saved camera frame {path}",
                          flush=True)
                    return path
                raise grab_err
        except Exception as e:
            print(f"[UI] screenshot failed: {e}", flush=True)
            return None

    def _view_mode_name(self) -> str:
        if self._show_deskew and self._show_roi_only:
            return "deskew_roi_only"
        if self._show_deskew:
            return "deskew_preview"
        if self._show_roi_only:
            return "roi_only"
        return "full_camera"

    def snapshot_view_state(self, btn: str) -> dict:
        """記錄按鈕操作時的畫面狀態並存截圖。"""
        from align.logging import ui_action
        panel = getattr(self, "_wa_panel", None)
        ov = getattr(panel, "_match_overlay", None) if panel else None
        anchor = bbox = None
        gdx = gdy = None
        has_overlay = ov is not None
        if ov is not None and panel is not None:
            try:
                gdx, gdy, parts = panel._geom_overlay_offset(ov)
                if parts is not None:
                    _dx, _dy, _sc, label, bb, _sub, _rot = parts
                    anchor = str(label).split(":", 1)[-1].split("[", 1)[0]
                    if bb is not None:
                        bbox = [round(float(v), 1) for v in bb]
            except Exception:
                pass
        ang = getattr(self._deskew, "locked_angle", None)
        event = {
            "btn": btn,
            "view_mode": self._view_mode_name(),
            "show_deskew": bool(self._show_deskew),
            "show_roi_only": bool(self._show_roi_only),
            "deskew_angle": round(float(ang), 3) if ang is not None else None,
            "live_match": bool(getattr(panel, "_live_match", False)) if panel else False,
            "det_state": getattr(panel, "_det_state", None) if panel else None,
            "has_overlay": has_overlay,
            "anchor": anchor,
            "bbox": bbox,
            "gdx": round(float(gdx), 1) if gdx is not None else None,
            "gdy": round(float(gdy), 1) if gdy is not None else None,
        }
        shot = self._save_ui_screenshot(btn.replace(" ", "_"))
        if shot:
            event["screenshot"] = shot
        ui_action(event)
        return event

    def _refresh_view_layout(self):
        """deskew/ROI 切換後重算 canvas 長寬比並強制重繪。"""
        try:
            frame = self._pick_render_frame()
            if frame is not None:
                fh, fw = frame.shape[:2]
                ang = self._deskew.peek_angle()
                if self._show_deskew and ang is not None:
                    from wafer_align import deskew_yellow_region
                    from align.config import SETTINGS
                    roi_c = SETTINGS.get("roi_center") or [991, 557]
                    roi_ref = SETTINGS.get("roi_ref") or [1920, 1080]
                    crop, _, _ = deskew_yellow_region(
                        frame, ang, roi_c[0], roi_c[1], roi_ref[0], roi_ref[1])
                    if crop is not None:
                        fh, fw = crop.shape[:2]
                elif self._show_roi_only:
                    from align.config import SETTINGS, yellow_roi_rect
                    roi_c = SETTINGS.get("roi_center") or [991, 557]
                    roi_ref = SETTINGS.get("roi_ref") or [1920, 1080]
                    _, _, rw, rh = yellow_roi_rect(
                        fw, fh, roi_c[0], roi_c[1], roi_ref[0], roi_ref[1])
                    fh, fw = rh, rw
                if fh > 0:
                    self._cam_aspect = fw / fh
            if getattr(self, "_cam_frame", None) is not None:
                self._cam_frame.event_generate("<Configure>")
        except Exception:
            pass
        self._force_canvas_refresh()

    def _pick_render_frame(self):
        """取畫面重繪用幀：current_frame → _latest_raw → panel._latest_raw。"""
        frame = None
        if self.cam is not None:
            frame = getattr(self.cam, "current_frame", None)
        if frame is None:
            frame = getattr(self, "_latest_raw", None)
        if frame is None:
            panel = getattr(self, "_wa_panel", None)
            if panel is not None:
                frame = getattr(panel, "_latest_raw", None)
        return frame

    # ── Motor panel ───────────────────────────────────────────────────────────

    def _build_motor_panel(self, parent):
        # ── Settings row ──
        srow = tk.Frame(parent, bg="#16213e")
        srow.pack(fill=tk.X, pady=(0, 6))

        tk.Label(srow, text="Speed (µs delay):", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.manual_speed_var = tk.StringVar(value="11000")
        ent_spd = tk.Entry(srow, textvariable=self.manual_speed_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                            width=6, font=self._font_base)
        ent_spd.pack(side=tk.LEFT, padx=(0, 12))
        ent_spd.bind("<Return>", lambda e: self._confirm_settings())

        self.lbl_preset = tk.Label(srow, text="Preset: Ultra Slow (5)", fg="#ff00ff",
                                   bg="#16213e", font=self._font_bold)
        self.lbl_preset.pack(side=tk.LEFT, padx=(12, 4))

        tk.Label(srow, text="Steps:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.manual_step_var = tk.StringVar(value="1")
        ent_stp = tk.Entry(srow, textvariable=self.manual_step_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                           width=6, font=self._font_base)
        ent_stp.pack(side=tk.LEFT, padx=(0, 12))
        ent_stp.bind("<Return>", lambda e: self._confirm_settings())

        self._btn("Apply speed", "#27ae60", "#2ecc71",
                  self._confirm_settings, srow).pack(side=tk.LEFT, padx=(0, 12))

        tk.Checkbutton(
            srow, text="Keyboard Hotkeys", variable=self.enable_hotkeys,
            bg="#16213e", fg="#e2e2e2", selectcolor="#0f0f23",
            activebackground="#16213e", activeforeground="white",
            font=self._font_base,
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.lbl_control_mode = tk.Label(
            srow, text="* Control mode: reading...",
            fg="#00ffcc", bg="#16213e", font=self._font_bold,
        )
        self.lbl_control_mode.pack(side=tk.LEFT, padx=(0, 8))
        self._refresh_control_mode_label()

        tk.Label(
            srow, text="V1=W/S  V2=E/D  V3=R/F  V4=L/J  V5=K/I  SyncZ=Z/X",
            fg="#ffcc00", bg="#16213e", font=self._font_small,
        ).pack(side=tk.LEFT, padx=4)

        mode_hint = tk.Label(
            parent,
            text="A4 mode: LOCAL = joystick (V4/V5) + A0/A1 (V3)  |  REMOTE = joystick off (keyboard/UI unrestricted)",
            fg="#888888", bg="#16213e", font=self._font_small, anchor=tk.W,
        )
        mode_hint.pack(fill=tk.X, pady=(0, 4))

        # Per-axis backlash (shown beside each motor row in the grid below)
        self.backlash_vars = {}
        for ax, dflt in [("V1", "200"), ("V2", "200"), ("V4", "450"), ("V5", "1100")]:
            self.backlash_vars[ax] = tk.StringVar(value=dflt)
        self.v2_backlash_var = self.backlash_vars["V2"]
        self._backlash_steps = {}
        for _ax, _v in self.backlash_vars.items():
            try:
                self._backlash_steps[_ax] = max(0, int(_v.get()))
            except (ValueError, AttributeError):
                self._backlash_steps[_ax] = 0

        # ── Recording / Sync row ──
        rrow = tk.Frame(parent, bg="#16213e")
        rrow.pack(fill=tk.X, pady=(0, 6))

        self.btn_rec = self._btn(
            "Start Recording", "#e67e22", "#f39c12",
            self._toggle_record_steps, rrow
        )
        self.btn_rec.pack(side=tk.LEFT, padx=(0, 6))

        self._btn("Reset Counters", "#7f8c8d", "#95a5a6",
                  self._reset_accumulators, rrow).pack(side=tk.LEFT, padx=(0, 16))

        self.lbl_rec_status = tk.Label(
            rrow, text="Not Recording", fg="#aaaaaa",
            bg="#16213e", font=self._font_bold,
        )
        self.lbl_rec_status.pack(side=tk.LEFT)

        # ── Indicator light test (Red/Yellow/Green/Buzzer = press once on / again off, each independent; Auto = hand back to status lights) ──
        tk.Label(rrow, text="Lights:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(20, 4))
        self._btn("Red", "#c0392b", "#e74c3c",
                  lambda: self._toggle_light("RED"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Yellow", "#d4a017", "#f1c40f",
                  lambda: self._toggle_light("YELLOW"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Green", "#27ae60", "#2ecc71",
                  lambda: self._toggle_light("GREEN"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Buzzer", "#8e44ad", "#9b59b6",
                  lambda: self._toggle_light("BUZZER"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Off", "#7f8c8d", "#95a5a6",
                  lambda: self._test_light("OFF"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Auto", "#2980b9", "#3498db",
                  lambda: self._test_light("AUTO"), rrow).pack(side=tk.LEFT, padx=(2, 0))

        # ── Operation mode lock (used when A4 wiring is unstable; force Remote to avoid losing motor control) ──
        tk.Label(rrow, text="Mode:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(20, 4))
        self._btn("Remote", "#27ae60", "#2ecc71",
                  lambda: self._force_mode("REMOTE"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Local", "#d4a017", "#f1c40f",
                  lambda: self._force_mode("LOCAL"), rrow).pack(side=tk.LEFT, padx=2)
        self._btn("Follow SW", "#7f8c8d", "#95a5a6",
                  lambda: self._force_mode("AUTO"), rrow).pack(side=tk.LEFT, padx=(2, 0))

        # ── Limit-switch software master toggle (turn off when wiring noise causes false triggers) ──
        tk.Label(rrow, text="Limits:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(20, 4))
        self.btn_limits = self._btn("On", "#27ae60", "#2ecc71",
                                    self._toggle_limits, rrow)
        self.btn_limits.pack(side=tk.LEFT, padx=(2, 0))

        # ── Axis grid ──
        # Columns: Motor Name | Keys | < | > | divider | Count / Distance
        grid = tk.Frame(parent, bg="#16213e")
        grid.pack(fill=tk.X)

        # Header
        # Active Status is now shown ON the Dir-/Dir+ buttons (they light up green
        # while moving), so the old separate "Active Status" column is dropped.
        headers = [
            ("Motor Name", 14), ("Keys", 6), ("Dir -", 7), ("Dir +", 7),
            ("", 1), ("Count / Dist", 18), ("BL(st)", 12), ("Limit Go", 18),
        ]
        for col, (txt, w) in enumerate(headers):
            px = (20, 4) if col >= 6 else 4
            tk.Label(
                grid, text=txt, font=self._font_bold,
                fg="#4a90d9", bg="#16213e", width=w, anchor=tk.W,
            ).grid(row=0, column=col, padx=px, pady=(0, 2), sticky=tk.W)

        # Row configuration map
        row_map = {
            "V1": 1,
            "V2": 2,
            "V3": 3,
            "V4": 5,
            "V5": 6,
        }
        _dir_btn_w = 7

        # Render V1 - V5
        # rev_lbl / fwd_lbl = text direction labels (REV button / FWD button).
        # Focus axes use Up/Dn; platform axes use Front/Back & Left/Right.
        # If a direction is physically reversed, it's only the LABEL that needs
        # swapping (tell me which axis) — the motion itself is set by v1/v2 tests.
        # Keys 欄位 = "Dir-鍵 / Dir+鍵"(Dir-=REV、Dir+=FWD)。
        # 鍵位對應(使用者定義):J=左 L=右 → V4(X);I=前 K=後 → V5(Y)。
        #   V4: J=REV=Left、L=FWD=Right   V5: I=REV=Front、K=FWD=Back
        for axis, keys, name, rev_lbl, fwd_lbl in [
            ("V1", "W / S", "V1 Coarse Z",   "Up",    "Dn"),
            ("V2", "E / D", "V2 Fine Z",     "Up",    "Dn"),
            ("V3", "R / F", "V3 Stage Vert", "Up",    "Dn"),
            ("V4", "J / L", "V4 X-Axis",     "Left",  "Right"),
            ("V5", "I / K", "V5 Y-Axis",     "Front", "Back"),
        ]:
            r = row_map[axis]

            # Motor Name
            tk.Label(
                grid, text=name, font=self._font_base,
                fg="#cccccc", bg="#16213e", width=15, anchor=tk.W,
            ).grid(row=r, column=0, padx=4, pady=2, sticky=tk.W)

            # Keys label
            tk.Label(
                grid, text=keys, font=self._font_base,
                fg="#aaaaaa", bg="#16213e", width=7, anchor=tk.W,
            ).grid(row=r, column=1, padx=4, pady=2, sticky=tk.W)

            # REV direction button (text label, hold to run)
            btn_rev = self._btn(
                rev_lbl, "#1a5276", "#2980b9",
                None,
                grid,
                width=_dir_btn_w,
            )
            btn_rev.grid(row=r, column=2, padx=4, pady=2)
            self._setup_hold_to_run(btn_rev, axis, False)
            self._motor_buttons[(axis, "REV")] = btn_rev

            # FWD direction button (text label, hold to run)
            btn_fwd = self._btn(
                fwd_lbl, "#1a5276", "#2980b9",
                None,
                grid,
                width=_dir_btn_w,
            )
            btn_fwd.grid(row=r, column=3, padx=4, pady=2)
            self._setup_hold_to_run(btn_fwd, axis, True)
            self._motor_buttons[(axis, "FWD")] = btn_fwd

            # Divider
            tk.Frame(grid, bg="#4a90d9", width=2, height=18).grid(
                row=r, column=4, padx=10
            )

            # Count + Distance
            lbl = tk.Label(
                grid, text="Count: +0  /  0.000 mm", font=self._font_bold,
                fg="#ffcc00", bg="#16213e", width=22, anchor=tk.W,
            )
            lbl.grid(row=r, column=5, padx=4, pady=2, sticky=tk.W)
            self.lbl_accumulators[axis] = lbl

            if axis in self.backlash_vars:
                bl_f = tk.Frame(grid, bg="#16213e")
                bl_f.grid(row=r, column=6, padx=4, pady=2, sticky=tk.W)
                ent_bl = tk.Entry(
                    bl_f, textvariable=self.backlash_vars[axis],
                    bg="#0f0f23", fg="white", insertbackground="white",
                    bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                    width=6, font=self._font_base, justify=tk.CENTER)
                ent_bl.pack(side=tk.LEFT, padx=(0, 2))
                ent_bl.bind("<Return>", lambda e: self._apply_backlash())
                self._btn("Set", "#27ae60", "#2ecc71",
                          self._apply_backlash, bl_f, compact=True).pack(side=tk.LEFT)

            # Limit Go buttons
            limit_f = tk.Frame(grid, bg="#16213e")
            limit_f.grid(row=r, column=7, padx=4, pady=2, sticky=tk.W)
            
            if axis in self.axis_limit_vars:
                btn_min = self._btn("-Lim", "#5d6d7e", "#7f8c8d", 
                                     lambda ax=axis: self._go_to_absolute_position(ax, 0), limit_f)
                btn_min.pack(side=tk.LEFT, padx=2)
                
                ent_lim = tk.Entry(limit_f, textvariable=self.axis_limit_vars[axis],
                                   bg="#0f0f23", fg="white", insertbackground="white",
                                   bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                                   width=6, font=self._font_base)
                ent_lim.pack(side=tk.LEFT, padx=2)
                
                def trigger_max(ax=axis):
                    try:
                        lim = int(self.axis_limit_vars[ax].get())
                        self._go_to_absolute_position(ax, lim)
                    except ValueError:
                        messagebox.showerror("Error", "Limit must be a valid integer.")
                
                btn_max = self._btn("+Lim", "#8e44ad", "#9b59b6", trigger_max, limit_f)
                btn_max.pack(side=tk.LEFT, padx=2)
            else:
                tk.Label(limit_f, text="--", fg="#666666", bg="#16213e", font=self._font_base).pack()

        # Render Sync Z row in row 4 (between V3 and V4)
        r_sync = 4
        
        # Motor Name
        tk.Label(
            grid, text="Sync Z (V2+V3)", font=self._font_bold,
            fg="#7eb8f7", bg="#16213e", width=15, anchor=tk.W,
        ).grid(row=r_sync, column=0, padx=4, pady=2, sticky=tk.W)

        # Keys
        tk.Label(
            grid, text="Z / X", font=self._font_base,
            fg="#aaaaaa", bg="#16213e", width=7, anchor=tk.W,
        ).grid(row=r_sync, column=1, padx=4, pady=2, sticky=tk.W)

        # Sync Z REV direction (Up — 左)
        _sync_rev = self._btn(
            "Up", "#1a7030", "#1e9e3e",
            lambda: self._sync_z_jog("REV"),
            grid,
            width=_dir_btn_w,
        )
        _sync_rev.grid(row=r_sync, column=2, padx=4, pady=2)
        self._motor_buttons[("Sync Z", "REV")] = _sync_rev

        # Sync Z FWD direction (Dn — 右)
        _sync_fwd = self._btn(
            "Dn", "#1a7030", "#1e9e3e",
            lambda: self._sync_z_jog("FWD"),
            grid,
            width=_dir_btn_w,
        )
        _sync_fwd.grid(row=r_sync, column=3, padx=4, pady=2)
        self._motor_buttons[("Sync Z", "FWD")] = _sync_fwd

        # Divider
        tk.Frame(grid, bg="#4a90d9", width=2, height=18).grid(
            row=r_sync, column=4, padx=10
        )

        # Stop Sync Z Button
        self._btn(
            "Stop Sync", "#c0392b", "#e74c3c",
            self._sync_z_stop,
            grid,
        ).grid(row=r_sync, column=5, padx=4, pady=2, sticky=tk.W)

        # Limit Go buttons for Sync Z in Column 7
        limit_sync_f = tk.Frame(grid, bg="#16213e")
        limit_sync_f.grid(row=r_sync, column=7, padx=4, pady=2, sticky=tk.W)
        
        btn_sync_min = self._btn("-Lim", "#5d6d7e", "#7f8c8d", 
                                  lambda ax="Sync Z": self._go_to_absolute_position(ax, 0), limit_sync_f)
        btn_sync_min.pack(side=tk.LEFT, padx=2)
        
        ent_sync_lim = tk.Entry(limit_sync_f, textvariable=self.axis_limit_vars["Sync Z"],
                                bg="#0f0f23", fg="white", insertbackground="white",
                                bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                                width=6, font=self._font_base)
        ent_sync_lim.pack(side=tk.LEFT, padx=2)
        
        def trigger_sync_max(ax="Sync Z"):
            try:
                lim = int(self.axis_limit_vars[ax].get())
                self._go_to_absolute_position(ax, lim)
            except ValueError:
                messagebox.showerror("Error", "Limit must be a valid integer.")
                
        btn_sync_max = self._btn("+Lim", "#8e44ad", "#9b59b6", trigger_sync_max, limit_sync_f)
        btn_sync_max.pack(side=tk.LEFT, padx=2)

        # Active Status is merged into the Dir-/Dir+ buttons (see _set_indicator).
        self.visual_indicators = {}

    # ── Motor helpers ─────────────────────────────────────────────────────────

    def _set_indicator(self, axis: str, direction: str, active: bool):
        """Active Status is shown ON the jog button: light it bright green while
        the axis is moving in that direction, restore to base colour when idle."""
        btn = self._motor_buttons.get((axis, direction))
        if btn is None:
            return
        try:
            if not hasattr(btn, "_base_bg"):
                btn._base_bg = btn.cget("bg")
            if active:
                btn.config(bg="#00d488", fg="#0f0f23", relief=tk.SUNKEN)
            else:
                btn.config(bg=btn._base_bg, fg="white", relief=tk.FLAT)
        except Exception:
            pass
    def _setup_hold_to_run(self, button: tk.Button, axis: str, forward: bool):
        """Setup pure hold-to-run behavior for a GUI button."""
        def on_press(event):
            if button["state"] == tk.DISABLED:
                return
            direction = "FWD" if forward else "REV"
            self._manual_motor_continuous(axis, direction)

        def on_release(event):
            if button["state"] == tk.DISABLED:
                return
            self._manual_motor_continuous(axis, "STOP")

        button.bind("<ButtonPress-1>", on_press)
        button.bind("<ButtonRelease-1>", on_release)

    def _apply_backlash(self):
        """Read the per-axis backlash entries and apply them.
        V2 -> Sync Z compensation; V5(X)/V4(Y) -> the wafer-align move engine
        (and the live docked panel, if open); all axes -> reversal compensation
        on absolute (+Lim/-Lim) moves."""
        vals = {}
        for ax, var in self.backlash_vars.items():
            try:
                v = int(var.get())
                if v < 0:
                    v = 0
            except (ValueError, AttributeError):
                v = 0
            vals[ax] = v
        self._backlash_steps = vals
        # X = V5, Y = V4 feed the navigation/alignment engine
        try:
            import wafer_align as wa
            wa.SETTINGS["backlash_x"] = vals.get("V5", 0)
            wa.SETTINGS["backlash_y"] = vals.get("V4", 0)
            panel = getattr(self, "_wa_panel", None)
            if panel is not None:
                try:
                    panel._var_blx.set(str(vals.get("V5", 0)))
                    panel._var_bly.set(str(vals.get("V4", 0)))
                except Exception:
                    pass
                aligner = getattr(panel, "_aligner", None)
                if aligner is not None:
                    try:
                        aligner.backlash["X"] = vals.get("V5", 0)
                        aligner.backlash["Y"] = vals.get("V4", 0)
                    except Exception:
                        pass
        except Exception as e:
            print(f"[UI] backlash -> wafer_align failed: {e}")
        self.status_var.set(
            f"* Backlash set  V1={vals.get('V1', 0)} V2={vals.get('V2', 0)} "
            f"Y(V4)={vals.get('V4', 0)} X(V5)={vals.get('V5', 0)} steps")

    def _get_speed_for_axis(self, axis: str) -> int:
        """Get the speed (delay in microseconds) for the given axis based on current preset/custom setting."""
        preset = self.speed_preset.get()
        if preset == "custom":
            try:
                speed = int(self.manual_speed_var.get())
                if speed < 50:
                    speed = 50
            except ValueError:
                speed = 500 if axis in ("V4", "V5", "V6") else 80
            return speed
        else:
            if axis in ("V4", "V5", "V6"):
                fast_speed = 500
            else:
                fast_speed = 80
                
            if preset == "1":
                speed = fast_speed
            elif preset == "2":
                speed = int(round(fast_speed * 1.3))
            elif preset == "3":
                speed = int(round(fast_speed * 2.0))
            elif preset == "4":
                speed = int(round(fast_speed * 11.0))
            else:
                speed = int(round(fast_speed * 22.0))
                
            self.manual_speed_var.set(str(speed))
            return speed

    def _manual_motor_step(self, axis: str, forward: bool):
        """Send a stepped move to one axis."""
        self.root.focus()
        if not self._require_remote_mode("使用畫面步進按鈕"):
            return
        try:
            steps = int(self.manual_step_var.get())
            if steps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Step count must be a positive integer.")
            return

        speed = self._get_speed_for_axis(axis)

        if self.recording_steps:
            self.step_accumulators[axis] += (1 if forward else -1) * steps
            self._update_record_labels()

        # Momentarily flash active status indicator
        dir_str = "FWD" if forward else "REV"
        self._set_indicator(axis, dir_str, True)
        self.root.after(200, lambda a=axis, d=dir_str: self._set_indicator(a, d, False))

        if self.af.mc is None:
            print(f"[SIM] STEP {axis} {'FWD' if forward else 'REV'} {steps} @ {speed}µs")
            self.status_var.set(f"[SIM] STEP {axis} {'FWD' if forward else 'REV'} ×{steps}")
            return
        try:
            self.af.mc.set_speed(axis, speed)
            # 物理方向反轉(僅 V4/V5);邏輯 forward 仍用於累加器/指示燈/狀態文字
            phys_fwd = (not forward) if axis in self._dir_invert else forward
            self.af.mc.step(axis, steps, forward=phys_fwd)
            self.status_var.set(f"[SEND] STEP {axis} {'FWD' if forward else 'REV'} ×{steps}")
        except Exception as e:
            messagebox.showerror("Motor Error", str(e))

    def _go_to_absolute_position(self, axis: str, target_pos: int):
        """Move the motor (or Sync Z composite) to an absolute step position."""
        if axis == "Sync Z":
            if self.af.mc is None:
                messagebox.showinfo("Simulation", f"Moving Sync Z (V2+V3) to absolute position V2={target_pos}")
                self.step_accumulators["V2"] = target_pos
                self.step_accumulators["V3"] = int(round(target_pos / (80.0 / 21.0)))
                self._update_record_labels()
                return

            current_pos = self.step_accumulators["V2"]
            delta = target_pos - current_pos
            if delta == 0:
                self.status_var.set("* Sync Z is already at position")
                return

            forward = (delta > 0)
            steps_V2 = abs(delta)
            steps_V3 = int(round(steps_V2 / SYNC_Z_RATIO))

            speed_V2 = self._get_speed_for_axis("V2")
            speed_V3 = int(round(speed_V2 * SYNC_Z_RATIO))

            try:
                # Set speed for both V2 and V3
                self.af.mc.set_speed("V2", speed_V2)
                self.af.mc.set_speed("V3", speed_V3)
                
                # Execute step commands
                if steps_V2 > 0:
                    self.af.mc.step("V2", steps_V2, forward=forward)
                if steps_V3 > 0:
                    self.af.mc.step("V3", steps_V3, forward=forward)

                self.step_accumulators["V2"] = target_pos
                self.step_accumulators["V3"] = int(round(target_pos / SYNC_Z_RATIO))
                self._update_record_labels()
                self.status_var.set(f"* [SEND] Sync Z step V2 ×{steps_V2}, V3 ×{steps_V3} to position {target_pos} (ratio={SYNC_Z_RATIO:.3f})")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to sync Z move: {e}")
            return

        if self.af.mc is None:
            messagebox.showinfo("Simulation", f"Moving {axis} to absolute position {target_pos}")
            self.step_accumulators[axis] = target_pos
            self._update_record_labels()
            return

        current_pos = self.step_accumulators[axis]
        delta = target_pos - current_pos
        if delta == 0:
            self.status_var.set(f"* {axis} is already at position {target_pos}")
            return

        forward = (delta > 0)
        steps_to_move = abs(delta)

        speed = self._get_speed_for_axis(axis)

        # Backlash reversal compensation: when this axis reverses direction, send
        # extra steps to take up gear slop. Slop steps don't change the logical
        # position, so the accumulator still lands exactly on target_pos.
        cur_dir = 1 if forward else -1
        bl = int(self._backlash_steps.get(axis, 0) or 0)
        last_dir = self._abs_last_dir.get(axis)
        extra = bl if (last_dir is not None and cur_dir != last_dir and bl > 0) else 0
        self._abs_last_dir[axis] = cur_dir

        try:
            self.af.mc.set_speed(axis, speed)
            phys_fwd = (not forward) if axis in self._dir_invert else forward
            self.af.mc.step(axis, steps_to_move + extra, forward=phys_fwd)
            self.step_accumulators[axis] = target_pos
            self._update_record_labels()
            if extra:
                self.status_var.set(f"* [SEND] STEP {axis} {steps_to_move}(+{extra} backlash) to position {target_pos}")
            else:
                self.status_var.set(f"* [SEND] STEP {axis} {steps_to_move} to position {target_pos}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to move {axis}: {e}")

    def _refresh_control_mode_label(self):
        mode = self.motor_control_mode.get()
        if mode == "REMOTE":
            text = "* Remote (keyboard/UI)"
            color = "#00ffcc"
        elif mode == "LOCAL":
            text = "* Local (joystick/buttons)"
            color = "#ffcc00"
        else:
            text = "* Control mode: reading..."
            color = "#aaaaaa"
        self.lbl_control_mode.config(text=text, fg=color)

    def _set_control_mode(self, mode: str):
        mode = (mode or "UNKNOWN").upper()
        if mode not in ("LOCAL", "REMOTE", "UNKNOWN"):
            return
        prev = self.motor_control_mode.get()
        self.motor_control_mode.set(mode)
        self._refresh_control_mode_label()
        if mode == "LOCAL":
            self._set_speed_preset("3")
        if mode != prev and mode in ("LOCAL", "REMOTE"):
            hint = "joystick + A0/A1" if mode == "LOCAL" else "keyboard + UI buttons"
            self.status_var.set(f"* Switched to {mode} mode — use {hint}")

    def _force_mode(self, mode: str):
        """Software-lock the operation mode (firmware MODE command) to keep unstable A4 wiring from losing motor control.
        Remote = force REMOTE (UI controllable), Local = force LOCAL (joystick), Follow SW = AUTO (follow A4)."""
        mode = mode.strip().upper()
        if self.af.mc is None:
            self.status_var.set(f"[SIM] MODE {mode}")
            if mode in ("REMOTE", "LOCAL"):
                self._set_control_mode(mode)
            return
        try:
            self.af.mc.set_mode(mode)
            if mode == "REMOTE":
                self._set_control_mode("REMOTE")
                self.status_var.set("* Locked to 'Remote' mode — ignoring A4 noise, UI can control the motor")
            elif mode == "LOCAL":
                self._set_control_mode("LOCAL")
                self.status_var.set("* Locked to 'Local' mode — switch to joystick/physical buttons")
            else:  # AUTO
                self.status_var.set("* Mode handed back to A4 physical switch (AUTO)")
                self._sync_control_mode_from_board()
        except Exception as e:
            messagebox.showerror("Mode Error", str(e))

    def _toggle_limits(self):
        """Limit-switch software master toggle. Turn off when wiring noise falsely triggers limits and the motor keeps getting stopped."""
        self._limits_enabled = not self._limits_enabled
        if self.af.mc is not None:
            try:
                self.af.mc.set_limits(self._limits_enabled)
            except Exception as e:
                self._limits_enabled = not self._limits_enabled  # revert
                messagebox.showerror("Limit Error", str(e))
                return
        self.btn_limits.config(text="On" if self._limits_enabled else "Off")
        self.status_var.set(
            "* Limit switches enabled" if self._limits_enabled
            else "* Limit switches disabled — limits no longer auto-stop the motor (mind the hard limits)")

    def _test_light(self, color: str):
        """Send LIGHT command to the Mega to test the red/yellow/green lights; AUTO hands back to automatic status lights."""
        if self.af.mc is None:
            self.status_var.set(f"[SIM] LIGHT {color}")
            return
        try:
            self.af.mc.light(color)
            self.status_var.set(f"[SEND] LIGHT {color}")
        except Exception as e:
            messagebox.showerror("Light Error", str(e))

    def _toggle_light(self, color: str):
        """Red/Yellow/Green/Buzzer: press once on, press again off (each independent). The firmware remembers the actual state."""
        if self.af.mc is None:
            self.status_var.set(f"[SIM] LIGHT TOGGLE {color}")
            return
        try:
            self.af.mc.light_toggle(color)
            self.status_var.set(f"[SEND] LIGHT TOGGLE {color}")
        except Exception as e:
            messagebox.showerror("Light Error", str(e))

    def _sync_control_mode_from_board(self):
        if not self.af.mc:
            self.motor_control_mode.set("REMOTE")
            self._refresh_control_mode_label()
            return
        try:
            mode = self.af.mc.get_control_mode()
            self._set_control_mode(mode)
            if mode == "LOCAL":
                print("[UI] Motor board in Local mode - joystick / physical buttons active")
        except Exception as e:
            print(f"[UI] Failed to read motor control mode: {e}")

    def _auto_enable_mpu_display(self):
        """連線後確保 MPU 資料流持續，避免歸零後畫面停住。"""
        if not self.af.mc or self.af.mc.mpu_hw_error:
            return
        try:
            self.af.mc._ensure_mpu_stream_on()
            self.mpu_active.set(True)
            self._mpu_last_data_time = time.time()
            self._schedule_mpu_watchdog()
            log_path = self.tilt_recorder.start()
            self.lbl_tilt_log.config(text=f"Tilt logging -> {os.path.basename(log_path)}")
            print(f"[TILT] Recording started: {log_path}")
        except Exception as e:
            print(f"[UI] Auto MPU enable failed: {e}")

    def _require_remote_mode(self, action: str = "使用鍵盤或畫面馬達控制") -> bool:
        return True

    def _manual_motor_continuous(self, axis: str, direction_mode: str):
        """Send FWD / REV / STOP for continuous jog (used by keyboard hotkeys)."""
        self.root.focus()
        if direction_mode in ("FWD", "REV") and not self._require_remote_mode():
            return
        if direction_mode in ("FWD", "REV"):
            self.tilt_recorder.set_motor(axis, True)
            if axis == "V3":
                self._v3_auto_active = False
                self._v3_auto_last_dir = None
        elif direction_mode == "STOP":
            self.tilt_recorder.set_motor(axis, False)
            if axis == "V1":
                self._stop_auto_level_timer()
                if self.auto_v3_level.get():
                    self._stop_auto_v3("V1 released")
                advice = self.tilt_recorder.analyze_v1_session()
                self.lbl_tilt_advice.config(text=advice)
                print(f"[TILT] {advice}")
        speed = self._get_speed_for_axis(axis)

        if self.recording_steps:
            if direction_mode in ("FWD", "REV"):
                self._accumulate_running_continuous(axis)
                self._continuous_start_time[axis] = time.time()
                self._continuous_dir[axis]   = 1 if direction_mode == "FWD" else -1
                self._continuous_speed[axis] = speed
            elif direction_mode == "STOP":
                self._accumulate_running_continuous(axis)

        # Update active status indicator
        if direction_mode in ("FWD", "REV"):
            self._set_indicator(axis, direction_mode, True)
            self._set_indicator(axis, "REV" if direction_mode == "FWD" else "FWD", False)
        elif direction_mode == "STOP":
            self._set_indicator(axis, "FWD", False)
            self._set_indicator(axis, "REV", False)

        # NOTE: V2 backlash is only applied in Sync Z mode, not for standalone V2 control.

        if self.af.mc is None:
            print(f"[SIM] {direction_mode} {axis} @ {speed}µs")
            self.status_var.set(f"[SIM] {direction_mode} {axis}")
            return
        try:
            current_state = self._motor_motion_state.get(axis, "STOP")
            if direction_mode in ("FWD", "REV"):
                self._motor_motion_state[axis] = direction_mode
                # 邏輯方向 → 物理方向(反轉軸在此翻面;UI 標籤/高亮仍用 direction_mode)
                phys_fwd = (direction_mode == "FWD")
                if axis in self._dir_invert:
                    phys_fwd = not phys_fwd
                if axis == "V1" and self.auto_v3_level.get():
                    self._start_auto_level_timer()
                    self.status_var.set(f"* V1 running + V3 auto-level ({direction_mode})")
                if current_state == direction_mode:
                    self._resend_axis_jog_if_active(axis)
                    return
                # Fast backlash takeup for V1 (coarse Z) and the platform axes
                # (V4/V5): when this axis reverses, first burst through the gear
                # slop quickly (like the V2 Sync-Z compensation) so it "snaps" to
                # position instead of slowly creeping. V1's V3 auto-level keeps
                # following during the burst, so it stays platform-safe.
                if axis in ("V1", "V4", "V5"):
                    cur_dir = 1 if direction_mode == "FWD" else -1
                    bl = int(self._backlash_steps.get(axis, 0) or 0)
                    last = self._jog_last_dir.get(axis)
                    if bl > 0 and last is not None and cur_dir != last:
                        try:
                            # Fastest VALID delay per motor type:
                            #   ULN2003 (V4/V5/V6) firmware floor = 500µs
                            #   DM542   (V1)        firmware floor =  50µs
                            # (300µs was silently rejected for V4/V5 -> no takeup.)
                            _td = 500 if axis in ("V4", "V5", "V6") else 200
                            # same duration formula as the V2 Sync-Z takeup
                            _dur = bl * _td / 1_000_000
                            self.af.mc.run_for(axis, _dur, delay_us=_td,
                                               forward=phys_fwd)
                            self.status_var.set(f"* {axis} backlash takeup x{bl} @ {_td}us")
                        except Exception as _e:
                            print(f"[UI] {axis} backlash takeup failed: {_e}")
                    self._jog_last_dir[axis] = cur_dir
                self.af.mc.set_speed(axis, speed)
                if phys_fwd:
                    self.af.mc.forward(axis)
                else:
                    self.af.mc.reverse(axis)
                self.status_var.set(f"[SEND] {direction_mode} {axis}")
            elif direction_mode == "STOP":
                if current_state == "STOP":
                    return  # Already stopped — skip duplicate
                self._motor_motion_state[axis] = "STOP"
                self.af.mc.stop(axis)
                self.status_var.set(f"[SEND] STOP {axis}")
        except Exception as e:
            messagebox.showerror("Motor Error", str(e))

    # ── Sync Z Test ───────────────────────────────────────────────────────────

    def _sync_z_jog(self, direction: str):
        """Run V2 (fine knob) and V3 (drive screw) simultaneously."""
        if not self._require_remote_mode("使用 Sync Z"):
            return
        speed = self._get_speed_for_axis("V2")

        # Calculate speeds for physical sync:
        # V2 (fine knob) runs at the input speed (fast)
        # V3 (drive screw) runs slower to match physical travel distance
        speed_map = {
            "V2": speed,
            "V3": int(round(speed * SYNC_Z_RATIO))
        }

        if self.recording_steps:
            for ax in ("V2", "V3"):
                self._accumulate_running_continuous(ax)
                self._continuous_start_time[ax] = time.time()
                self._continuous_dir[ax] = 1 if direction == "FWD" else -1
                self._continuous_speed[ax] = speed_map[ax]

        # Update active status indicators for Sync Z and its composite axes
        self._set_indicator("Sync Z", direction, True)
        self._set_indicator("Sync Z", "REV" if direction == "FWD" else "FWD", False)
        self._set_indicator("V2", direction, True)
        self._set_indicator("V3", direction, True)

        # Backlash compensation for V2 inside Sync Z
        if direction in ("FWD", "REV"):
            current_dir = 1 if direction == "FWD" else -1
            if self._v2_last_dir is not None and current_dir != self._v2_last_dir:
                try:
                    backlash = int(self.v2_backlash_var.get())
                    if backlash > 0 and self.af.mc is not None:
                        self.status_var.set("* V2 Sync Backlash Compensation active...")
                        # 600µs/step = 50% slower than before (was 300) to cut the noise
                        _bl_delay = 600
                        dur = backlash * _bl_delay / 1_000_000
                        self.af.mc.run_for("V2", dur, delay_us=_bl_delay, forward=(direction == "FWD"))
                except ValueError:
                    pass
            self._v2_last_dir = current_dir

        if self.af.mc is None:
            self.status_var.set(f"[SIM] Sync Z {direction} V2+V3 (V2 spd: {speed_map['V2']}, V3 spd: {speed_map['V3']})")
            return

        errs = []
        for ax in ("V2", "V3"):
            try:
                self.af.mc.set_speed(ax, speed_map[ax])
                if direction == "FWD":
                    self.af.mc.forward(ax)
                else:
                    self.af.mc.reverse(ax)
            except Exception as e:
                errs.append(f"{ax}: {e}")
        if errs:
            messagebox.showerror("Sync Z Error", "\n".join(errs))
        else:
            self.status_var.set(f"[SEND] Sync Z {direction} — V2+V3 running")

    def _sync_z_stop(self):
        if self.recording_steps:
            for ax in ("V2", "V3"):
                self._accumulate_running_continuous(ax)

        # Turn off active status indicators
        self._set_indicator("Sync Z", "FWD", False)
        self._set_indicator("Sync Z", "REV", False)
        self.root.after(50, lambda: self._set_indicator("V2", "FWD", False))
        self.root.after(50, lambda: self._set_indicator("V2", "REV", False))
        self.root.after(50, lambda: self._set_indicator("V3", "FWD", False))
        self.root.after(50, lambda: self._set_indicator("V3", "REV", False))

        if self.af.mc is None:
            self.status_var.set("[SIM] Sync Z stopped")
            return
        errs = []
        for ax in ("V2", "V3"):
            try:
                self.af.mc.stop(ax)
            except Exception as e:
                errs.append(f"{ax}: {e}")
        if errs:
            messagebox.showerror("Sync Z Stop Error", "\n".join(errs))
        else:
            self.status_var.set("[SEND] Sync Z stopped — V2+V3")

    def _af_sync_move(self, run_s: float, v2_speed: int, forward: bool):
        """Autofocus Z move routed through Sync Z: run V2 (fine knob) + V3 (drive
        screw) together for run_s seconds so the platform stays coupled/safe."""
        mc = self.af.mc
        _log = getattr(self.af, "_log", None)
        if mc is None:
            if _log:
                _log("[AF][SyncZ] mc is None — NO real motor command (autofocus cannot move)")
            return
        v3_speed = int(round(v2_speed * SYNC_Z_RATIO))
        try:
            mc.set_speed("V2", int(v2_speed))
            mc.set_speed("V3", v3_speed)
            if forward:
                mc.forward("V2"); mc.forward("V3")
            else:
                mc.reverse("V2"); mc.reverse("V3")
            if _log:
                _log(f"[AF][SyncZ] {'FWD' if forward else 'REV'} V2(spd={int(v2_speed)})+V3(spd={v3_speed}) "
                     f"run {run_s:.3f}s", echo=False)
            remain = max(0.0, float(run_s))
            while remain > 0:
                abort = getattr(self.af, "_motor_abort", None)
                if abort is not None and abort.is_set():
                    if _log:
                        _log("[AF][SyncZ] aborted — STOP V2+V3 immediately", echo=False)
                    break
                slice_s = min(0.015, remain)
                time.sleep(slice_s)
                remain -= slice_s
        except Exception as e:
            if _log:
                _log(f"[AF][SyncZ] *** motor command FAILED: {e!r} *** "
                     f"(v2_speed={int(v2_speed)} v3_speed={v3_speed})")
            else:
                print(f"[AF][SyncZ] motor command failed: {e!r}")
            raise
        finally:
            try: mc.stop("V2")
            except Exception: pass
            try: mc.stop("V3")
            except Exception: pass

    # ── Travel recording ──────────────────────────────────────────────────────

    def _accumulate_running_continuous(self, axis):
        if axis in self._continuous_start_time:
            t0  = self._continuous_start_time.pop(axis)
            d   = self._continuous_dir.pop(axis, 1)
            spd = self._continuous_speed.pop(axis, 800)
            dur = time.time() - t0
            # One physical step cycle on Arduino takes 2 * stepDelay (spd) microseconds
            self.step_accumulators[axis] += d * int(round(dur * 1_000_000 / (2.0 * spd)))
            self._update_record_labels()

    def _update_record_labels(self):
        for ax in self.step_accumulators:
            if ax in self.lbl_accumulators:
                n = self.step_accumulators[ax]
                dist = _format_distance(n, ax)
                self.lbl_accumulators[ax].config(text=f"Count: {n:+d}   {dist}")

    def _toggle_record_steps(self):
        if not self.recording_steps:
            self.recording_steps = True
            self._reset_accumulators(show_dialog=False)
            self.btn_rec.config(text="Stop Recording", bg="#c0392b", activebackground="#e74c3c")
            self.lbl_rec_status.config(text="Recording...", fg="#e74c3c")
            self.status_var.set("* Travel recording started")
        else:
            self.recording_steps = False
            for ax in list(self._continuous_start_time):
                self._accumulate_running_continuous(ax)
            self.btn_rec.config(text="Start Recording", bg="#e67e22", activebackground="#f39c12")
            self.lbl_rec_status.config(text="Not Recording", fg="#aaaaaa")
            self.status_var.set("* Travel recording stopped")
            self._show_recording_results()
        self.root.focus()

    def _reset_accumulators(self, show_dialog=True):
        for ax in list(self._continuous_start_time):
            self._accumulate_running_continuous(ax)
        for ax in self.step_accumulators:
            self.step_accumulators[ax] = 0
        self._update_record_labels()
        if show_dialog:
            self.status_var.set("* Counters reset")
        self.root.focus()

    def _show_recording_results(self):
        lines = ["Travel recording complete!\n"]
        for ax in self.step_accumulators:
            n = self.step_accumulators[ax]
            lines.append(f"  {ax}: {n:+d} steps  ({_format_distance(n, ax)})")
        lines.append("\nSave as JSON for future limit-switch homing?")

        if messagebox.askyesno("Recording Results", "\n".join(lines)):
            import json, datetime
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = os.path.join(OUTPUT_DIR, f"motor_travel_{ts}.json")
            try:
                data = {"timestamp": ts, "steps": dict(self.step_accumulators),
                        "distances": {ax: _format_distance(self.step_accumulators[ax], ax)
                                      for ax in self.step_accumulators}}
                with open(fname, "w") as f:
                    json.dump(data, f, indent=4)
                messagebox.showinfo("Saved", f"Saved to:\n{os.path.basename(fname)}")
                self.status_var.set(f"Saved: {os.path.basename(fname)}")
            except Exception as e:
                messagebox.showerror("Save Failed", str(e))

    def _confirm_settings(self):
        self.root.focus()
        try:
            speed = int(self.manual_speed_var.get())
            if speed < 50:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Speed (delay_us) must be an integer >= 50.")
            return

        self.speed_preset.set("custom")
        self.lbl_preset.config(text="Preset: Custom", fg="#ffffff")
        self.status_var.set(f"* Custom speed applied ({speed}µs) — motor moves immediately, no extra confirm")

    def _toggle_motor_panel(self):
        if self.motor_panel_visible:
            self.motor_frame.pack_forget()
            self.motor_panel_visible = False
            self.btn_toggle_panel.config(text="Show Motor Panel",
                                         bg="#27ae60", activebackground="#2ecc71")
            self.status_var.set("* Motor panel hidden")
        else:
            self.motor_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
            self.motor_panel_visible = True
            self.btn_toggle_panel.config(text="Hide Motor Panel",
                                         bg="#7f8c8d", activebackground="#95a5a6")
            self.status_var.set("* Motor panel visible")

    # ── Keyboard hotkeys ──────────────────────────────────────────────────────

    _MOTOR_KEY_MAP = {
        'w': ('V1', 'REV'), 's': ('V1', 'FWD'),
        'e': ('V2', 'REV'), 'd': ('V2', 'FWD'),
        'r': ('V3', 'REV'), 'f': ('V3', 'FWD'),
        'j': ('V4', 'REV'), 'l': ('V4', 'FWD'),   # J=左 / L=右(已對調)
        'i': ('V5', 'REV'), 'k': ('V5', 'FWD'),   # I=前 / K=後(已對調)
        'u': ('V6', 'REV'), 'o': ('V6', 'FWD'),
        'q': ('V7', 'REV'), 'p': ('V7', 'FWD'),
    }
    _AXIS_OF_KEY = {k: v[0] for k, v in _MOTOR_KEY_MAP.items()}

    def _set_speed_preset(self, preset: str):
        self.speed_preset.set(preset)
        fast_speed = 80
        if preset == "1":
            speed = fast_speed
            self.lbl_preset.config(text="Preset: Fast (1)", fg="#00ffcc")
            self.status_var.set("* Speed preset set to Fast (1)")
        elif preset == "2":
            speed = int(round(fast_speed * 1.3))
            self.lbl_preset.config(text="Preset: Medium (2)", fg="#ffcc00")
            self.status_var.set("* Speed preset set to Medium (2)")
        elif preset == "3":
            speed = int(round(fast_speed * 2.0))
            self.lbl_preset.config(text="Preset: Slow (3)", fg="#ff6666")
            self.status_var.set("* Speed preset set to Slow (3)")
        elif preset == "4":
            speed = int(round(fast_speed * 11.0))
            self.lbl_preset.config(text="Preset: Very Slow (4)", fg="#ff3333")
            self.status_var.set("* Speed preset set to Very Slow (4)")
        elif preset == "5":
            speed = int(round(fast_speed * 22.0))
            self.lbl_preset.config(text="Preset: Ultra Slow (5)", fg="#ff00ff")
            self.status_var.set("* Speed preset set to Ultra Slow (5)")
        self.manual_speed_var.set(str(speed))

    def _on_key_press(self, event):
        if not self.enable_hotkeys.get():
            return
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        key = event.keysym.lower()
        if key in ('1', '2', '3', '4', '5', 'kp_1', 'kp_2', 'kp_3', 'kp_4', 'kp_5'):
            preset_key = key[-1]
            self._set_speed_preset(preset_key)
            return
        if key in ('z', 'x'):
            direction = 'FWD' if key == 'z' else 'REV'
            if key in self._release_timers:
                self.root.after_cancel(self._release_timers.pop(key))
                return
            if key in self._active_keys:
                return
            self._active_keys.add(key)
            self._sync_z_jog(direction)
            return

        if key not in self._MOTOR_KEY_MAP:
            return
        axis, direction = self._MOTOR_KEY_MAP[key]
        if key in self._release_timers:
            self.root.after_cancel(self._release_timers.pop(key))
            return
        if key in self._active_keys:
            return
        self._active_keys.add(key)
        self._manual_motor_continuous(axis, direction)

    def _on_key_release(self, event):
        if not self.enable_hotkeys.get():
            return
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        key = event.keysym.lower()
        if key in ('z', 'x'):
            if key in self._active_keys:
                self._release_timers[key] = self.root.after(
                    self._key_release_debounce_ms,
                    lambda k=key: self._real_sync_key_release(k),
                )
            return
        if key not in self._AXIS_OF_KEY:
            return
        if key in self._active_keys:
            self._release_timers[key] = self.root.after(
                self._key_release_debounce_ms,
                lambda k=key: self._real_key_release(k),
            )

    def _real_key_release(self, key):
        self._release_timers.pop(key, None)
        self._active_keys.discard(key)
        axis = self._AXIS_OF_KEY.get(key)
        if axis:
            self._manual_motor_continuous(axis, "STOP")

    def _real_sync_key_release(self, key):
        self._release_timers.pop(key, None)
        self._active_keys.discard(key)
        self._sync_z_stop()

    # ── Camera ────────────────────────────────────────────────────────────────

    def _auto_connect_camera(self):
        """Startup: connect first available camera without waiting for Connect click."""
        if self.cam.running:
            return
        if not self.camera_source.get():
            self.root.after(2000, self._auto_connect_camera)
            return
        try:
            self._toggle_camera()
        except Exception as e:
            self.status_var.set(f"[!] Auto-connect camera failed: {e}")

    def _toggle_camera(self):
        if self.cam.running:
            self.af.stop()
            self.cam.stop()
            self._deskew.reset()
            self._show_deskew = False
            self._sync_deskew_btn_style()
            self.lbl_deskew.config(text="Deskew: --", fg="#bb8fce")
            self.btn_connect.config(text="Connect",
                                    bg="#27ae60", activebackground="#2ecc71")
            for b in (self.btn_snap, self.btn_record, self.btn_af, self.btn_roi_view,
                      self.btn_deskew_view):
                b.config(state=tk.DISABLED)
            self.lbl_fps.config(text="FPS:  --")
            self.lbl_res.config(text="Resolution:  --")
            self.lbl_focus.config(text="Focus score:  --")
            self.lbl_rec.config(text="Rec time:  --")
            self.canvas.delete("all")
            self._canvas_image_id = None
            self.on_camera_ready(False)
            self.status_var.set("* Camera disconnected")
        else:
            src = self.camera_source.get()
            if not src:
                messagebox.showerror("Error", "No camera. Press Release cam → Rescan.")
                return
            if "(busy" in (self._cam_label.get() or ""):
                release_camera_holders([src] if src.startswith("/dev/") else None)
            cam_src = src if src.startswith("/dev/") else int(src)
            # 優先使用 UI 選定的解析度,失敗再依序降級
            sel = self._res_label.get()
            ordered = []
            for w, h, lbl in RESOLUTIONS:
                if lbl == sel:
                    ordered.append((w, h, lbl))
            for w, h, lbl in reversed(RESOLUTIONS):
                if (w, h, lbl) not in ordered:
                    ordered.append((w, h, lbl))
            connected = False
            for w, h, lbl in ordered:
                self.cam.set_resolution(w, h)
                if self.cam.start(cam_src):
                    self._res_label.set(lbl)
                    connected = True
                    break
                self.cam.stop()
            if not connected:
                messagebox.showerror("Error", f"Failed to open: {src}")
                return
            w, h = self.cam.resolution
            self._cam_aspect = w / h if h > 0 else 4 / 3
            self.btn_connect.config(text="Disconnect",
                                    bg="#c0392b", activebackground="#e74c3c")
            for b in (self.btn_snap, self.btn_record, self.btn_af, self.btn_roi_view,
                      self.btn_deskew_view):
                b.config(state=tk.NORMAL)
            self.lbl_res.config(text=f"Capture: {w}x{h}")
            self._deskew.reset()
            self._show_deskew = False
            self._sync_deskew_btn_style()
            self._sync_deskew_lock_btn_style()
            if self.btn_deskew_view is not None:
                self.btn_deskew_view.config(state=tk.NORMAL)
            self.lbl_deskew.config(text="Deskew: collecting...", fg="#f39c12")
            self.status_var.set(f"* Connected  {src}  |  {w}×{h}")
            self.on_camera_ready(True)
            # Trigger aspect-ratio recalculation
            self._cam_frame.event_generate("<Configure>")
            panel = getattr(self, "_wa_panel", None)
            if panel is not None:
                self.root.after(400, panel._maybe_auto_start_detection)
                self.root.after(800, panel._probe_live_frame_once)

    def _snapshot(self):
        p = self.cam.take_snapshot()
        self.status_var.set(f"Snapshot saved: {os.path.basename(p)}" if p else "No frame yet.")

    def _toggle_record(self):
        is_rec = self.cam.toggle_recording()
        if is_rec:
            self.btn_record.config(text="Stop Rec",
                                   bg="#c0392b", activebackground="#e74c3c")
            self.status_var.set(f"Recording: {self.cam.rec_filename}")
        else:
            self.btn_record.config(text="Record",
                                   bg="#8e44ad", activebackground="#9b59b6")
            self.status_var.set(f"Saved: {self.cam.rec_filename}")
            self.lbl_rec.config(text="Rec time:  --")

    # ── Autofocus ─────────────────────────────────────────────────────────────

    def _update_af_hud(self, focus: float | None = None):
        """Workflow 側欄:銳利度 + AF 耗時(按鈕上方同一行)。"""
        lbl = getattr(self, "lbl_af_hud", None)
        if lbl is None:
            return
        if focus is None:
            focus = getattr(self.af, "_last_raw_focus", None)
        sharp = f"{float(focus):.1f}" if focus is not None else "--"
        if self.af.enabled:
            af_txt = f"{self.af.elapsed_s():.1f}s"
        elif getattr(self, "_af_last_elapsed", None) is not None:
            af_txt = f"{self._af_last_elapsed:.1f}s"
        else:
            af_txt = "--"
        prof = os.environ.get("AF_PROFILE", "normal")
        algo = getattr(self.af, "ALGO", "legacy")
        lbl.config(text=f"Sharp: {sharp}  |  AF: {af_txt}  [{algo}|{prof}]")

    def _toggle_af(self):
        if self.af.enabled:
            self.af.stop()
            self.btn_af.config(text="Start autofocus",
                               bg="#e67e22", activebackground="#f39c12")
        else:
            # 開界面後「第一次」對焦當成初始化:跑融合式兩段(粗定位→近焦精修),
            # 用第 2 趟抵銷長距離搜尋+反向的齒隙誤差,確保一次就落在峰值。
            # 之後每次對焦沿用單趟設計(起點已近焦,快又準)。
            first_init = not getattr(self, "_af_init_done", False)
            passes = 2 if first_init else 1
            self._af_init_done = True
            self._af_last_elapsed = None
            self.af.start(passes=passes)
            try:      # 1011:測試位置寫進對焦 log(起點在哪一側、離多遠由演算法自己算)
                self.af._log(f"[OP] 位置={self.cb_pos.get() if hasattr(self, 'cb_pos') else '?'} "
                             f"演算法={getattr(self.af, 'ALGO', '?')} 起點銳利度={float(self.af._last_raw_focus or 0):.2f}")
            except Exception:
                pass
            self.btn_af.config(text="Stop autofocus",
                               bg="#c0392b", activebackground="#e74c3c")
            # 在獨立執行緒跑自動對焦,馬達移動的 sleep 不會卡住相機/畫面
            self._af_thread = threading.Thread(target=self._af_worker, daemon=True)
            self._af_thread.start()
        self.snapshot_view_state("1_af")

    def _af_worker(self):
        """獨立執行緒:每張新相機影像呼叫一次 af.update(),把馬達移動的阻塞
        從相機執行緒移開(否則即時畫面與心電圖會在對焦移動時凍住)。"""
        last_seq = -1
        while self.af.enabled:
            seq = self.af._frame_seq
            if seq != last_seq:
                last_seq = seq
                score = self.af._last_raw_focus
                if score is not None:
                    try:
                        self.af.update(score)
                    except Exception as e:
                        print(f"[AF][worker] update failed: {e!r}")
            else:
                time.sleep(0.005)   # 等下一張新影像

    def _on_af_state_change(self, state: str, score: float):
        self.root.after(0, self._update_af_ui, state, score)

    def _update_af_ui(self, state: str, score: float):
        labels = {
            AutofocusState.IDLE:          "Idle",
            AutofocusState.COARSE_SEARCH: "Coarse scan...",
            AutofocusState.PEAK_RETURN:   "Return to peak…",
            AutofocusState.BRACKET:       "Bracket ±δ…",
            AutofocusState.FINE_TUNE:     "Fine tune...",
            AutofocusState.DONE:          f"Done (score {score:.0f})",
        }
        if state == AutofocusState.DONE and not score:
            lr = getattr(self.af, "last_result", None)
            score = (lr or {}).get("final") or getattr(self.af, "best_score", 0.0) or 0.0
            labels[AutofocusState.DONE] = f"Done (score {score:.0f})"
        self.lbl_af_state.config(text=f"State:  {labels.get(state, state)}")
        if state == AutofocusState.DONE:
            self._af_last_elapsed = self.af.elapsed_s()
        self._update_af_hud(score)
        if state in (AutofocusState.IDLE, AutofocusState.DONE):
            self.btn_af.config(text="Start autofocus",
                               bg="#e67e22", activebackground="#f39c12")
        if state == AutofocusState.DONE:
            panel = getattr(self, "_wa_panel", None)
            if panel is not None and hasattr(panel, "mark_workflow_step"):
                try:
                    panel.mark_workflow_step(1, done=True)
                except Exception:
                    pass
            self._trigger_center_cal_probe_after_af(score)

    def _trigger_center_cal_probe_after_af(self, af_score: float):
        """AF 完成後通知 daemon 跑 center_cal（Z 已對焦，lap_var 才量得到）。"""
        from align.config import SETTINGS
        if not SETTINGS.get("center_probe_on_af_done", True):
            return
        try:
            from align.detection.model_daemon import daemon_available, daemon_request
            if not daemon_available():
                return
        except Exception:
            return

        def _worker():
            from align.logging import det_log
            det_log(f"AF done score={af_score:.0f} → request center_cal_probe")
            try:
                resp = daemon_request({"cmd": "center_cal_probe"})
                det_log(f"center_cal_probe after AF ok={resp.get('ok')} "
                        f"err={resp.get('error')}")
            except Exception as e:
                det_log(f"center_cal_probe after AF failed: {e}")

        threading.Thread(target=_worker, daemon=True,
                         name="center_cal_after_af").start()

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _on_frame(self, frame, stats: dict):
        # 偵測/對位用全解析度;預覽仍用縮圖(省 CPU)
        full = self.cam.current_frame if self.cam else None
        self._latest_raw = full if full is not None else frame
        try:
            if self._frame_queue.full():
                self._frame_queue.get_nowait()
            self._frame_queue.put_nowait((frame, stats))
        except (queue.Empty, queue.Full):
            pass
        # tick_focus 很輕(只記分數+latency 探針),留在相機執行緒。
        # af.update() 會在馬達移動時 time.sleep(阻塞),若也放這裡會把相機執行緒
        # 卡住 → 即時畫面與心電圖凍結。改由 _af_worker 執行緒每張新影像呼叫一次。
        # 另外丟一個便宜的「影像指紋」(稀疏取樣平均)+ fps 給 AF 診斷:
        # 若對焦過程 fp 一直不變,代表相機畫面凍住(問題在相機,不是對焦演算法)。
        try:
            fp = float(frame[::32, ::32].mean()) if frame is not None else None
        except Exception:
            fp = None
        if getattr(self, "_af_direct", False):
            # 分數已由相機執行緒直送;這裡只補診斷用的畫面指紋與 fps
            self.af._last_frame_fp = fp
            if stats.get("fps") is not None:
                self.af._last_fps = float(stats["fps"])
        else:
            self.af.tick_focus(stats["focus"], frame_fp=fp, fps=stats.get("fps"))

    def _poll_render_queue(self):
        latest = None
        try:
            while True:
                latest = self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._render(*latest)
        self.root.after(self._render_interval_ms, self._poll_render_queue)

    def _maximize_window(self):
        """啟動時最大化主視窗(Linux/Windows: -zoomed / zoomed),不強制 borderless 全螢幕。"""
        try:
            self.root.update_idletasks()
        except tk.TclError:
            pass
        for fn in (
            lambda: self.root.state("zoomed"),
            lambda: self.root.attributes("-zoomed", True),
            lambda: self.root.wm_state("zoomed"),
        ):
            try:
                fn()
            except tk.TclError:
                pass
        self.root.after(250, self._ensure_maximized_once)

    def _ensure_maximized_once(self):
        """部分 WM 首次 map 會還原 geometry,再試一次 zoomed。"""
        try:
            self.root.attributes("-zoomed", True)
        except tk.TclError:
            try:
                self.root.state("zoomed")
            except tk.TclError:
                pass

    def _toggle_fullscreen(self):
        """頂欄按鈕:切換真正全螢幕(預設僅最大化視窗)。"""
        self._fullscreen = not self._fullscreen
        try:
            self.root.attributes("-fullscreen", self._fullscreen)
        except tk.TclError:
            pass
        if hasattr(self, "btn_fullscreen"):
            self.btn_fullscreen.config(
                text="Exit Fullscreen" if self._fullscreen else "Fullscreen")

    def _on_deskew_opts(self):
        from wafer_align import SETTINGS
        auto = bool(self._deskew_auto.get())
        SETTINGS["deskew_auto_angle"] = auto
        if auto:
            self._deskew.unfreeze()
            self.status_var.set("* Deskew angle auto-update ON")
        else:
            self._deskew.lock_now()
            self._deskew_auto.set(False)
            ang = self._deskew.locked_angle
            self.status_var.set(
                f"* Deskew LOCKED at {ang:+.1f}°" if ang is not None
                else "* Deskew locked (waiting for samples)")
            if ang is not None and self.lbl_deskew is not None:
                m = self._deskew._last_method or "?"
                self.lbl_deskew.config(
                    text=f"Deskew: {ang:+.1f}° ({m}) [LOCKED]",
                    fg="#1abc9c")

    def _force_canvas_refresh(self):
        """立即重繪主畫面(Deskew 切換等,不依賴下一幀相機回呼)。"""
        from align.logging import ui_log
        try:
            frame = self._pick_render_frame()
            if frame is None:
                ui_log("[view] refresh failed: no frame")
                return
            stats = getattr(self, "_last_render_stats", None) or {"fps": 0.0, "focus": 0.0}
            self._render(frame.copy(), stats)
        except Exception as e:
            ui_log(f"[view] refresh error: {e}")

    def _deskew_label_text(self) -> str:
        from wafer_align import DESKEW_MIN_SAMPLES
        dsk = self._deskew
        if dsk.locked_angle is not None:
            m = dsk._last_method or "?"
            lock = "LOCK" if dsk.frozen else "auto"
            ang = f"{dsk.locked_angle:+.1f}° ({m}) [{lock}]"
        else:
            n = len(dsk._samples)
            ang = f"collecting {n}/{DESKEW_MIN_SAMPLES}..."
        prev = "ON" if self._show_deskew else "OFF"
        roi = "ON" if self._show_roi_only else "OFF"
        fg = "#27ae60" if self._show_deskew else (
            "#1abc9c" if dsk.frozen else "#f39c12")
        return f"Deskew: {ang}  3a={roi}  3b={prev}", fg

    def _update_deskew_label(self):
        if self.lbl_deskew is None:
            return
        try:
            text, fg = self._deskew_label_text()
            self.lbl_deskew.config(text=text, fg=fg)
        except Exception:
            pass

    def _sync_deskew_lock_btn_style(self):
        btn = getattr(self, "_btn_deskew_lock", None)
        if btn is None:
            return
        locked = bool(getattr(self._deskew, "frozen", False))
        btn.config(
            text="3c Unlock" if locked else "3c Lock",
            bg="#c0392b" if locked else "#16a085",
            activebackground="#e74c3c" if locked else "#1abc9c",
        )

    def _lock_deskew_now(self):
        """3c: 切換角度鎖定(凍結樣本更新)，不影響 3a/3b 顯示。"""
        from wafer_align import SETTINGS
        if self._deskew.frozen:
            self._deskew.unfreeze()
            auto = bool(self._deskew_auto.get())
            SETTINGS["deskew_auto_angle"] = auto
            self._sync_deskew_lock_btn_style()
            self._update_deskew_label()
            self.status_var.set(
                "* Deskew angle UNLOCKED — auto-update restored"
                if auto else "* Deskew angle UNLOCKED")
            self.snapshot_view_state("3c_unlock")
            return
        self._deskew.lock_now(freeze=True)
        self._deskew_auto.set(False)
        SETTINGS["deskew_auto_angle"] = False
        ang = self._deskew.locked_angle
        if ang is None:
            self.status_var.set(
                "[!] Lock deskew: need more samples first (run detection)")
            self.snapshot_view_state("3c_lock_fail")
            return
        self._sync_deskew_lock_btn_style()
        self._update_deskew_label()
        self.status_var.set(f"* Deskew angle LOCKED at {ang:+.1f}°")
        self.snapshot_view_state("3c_lock")

    def _on_deskew_snap_opts(self):
        from wafer_align import SETTINGS
        SETTINGS["deskew_save_snapshots"] = bool(self._deskew_snap.get())

    def _sync_roi_btn_style(self):
        if self.btn_roi_view is None:
            return
        on = self._show_roi_only
        self.btn_roi_view.config(
            bg="#27ae60" if on else "#d4a017",
            activebackground="#2ecc71" if on else "#f1c40f",
        )

    def _sync_deskew_btn_style(self):
        if self.btn_deskew_view is None:
            return
        on = self._show_deskew
        self.btn_deskew_view.config(
            bg="#27ae60" if on else "#8e44ad",
            activebackground="#2ecc71" if on else "#9b59b6",
        )

    def _toggle_deskew_view(self):
        """3b: 切換旋轉預覽(旋轉後黃框區域)。"""
        from align.logging import ui_log
        if not self._show_deskew:
            ang = self._deskew.peek_angle()
            if ang is None:
                self.status_var.set(
                    "[!] Deskew preview: wait for detection samples")
                self.snapshot_view_state("3b_fail")
                return
            if self._deskew.locked_angle is None:
                self._deskew.locked_angle = float(ang)
            self._show_deskew = True
            self._sync_deskew_btn_style()
            self._update_deskew_label()
            self.status_var.set(
                f"* Deskew preview ON  angle={self._deskew.locked_angle:+.1f}°")
            ui_log(f"[3b] preview ON angle={self._deskew.locked_angle:+.2f}°")
        else:
            self._show_deskew = False
            self._sync_deskew_btn_style()
            self._update_deskew_label()
            self.status_var.set("* Deskew preview OFF (full camera view)")
            ui_log("[3b] preview OFF")
        self._refresh_view_layout()
        self.snapshot_view_state("3b_deskew")

    def _toggle_roi_view(self):
        """3a: 切換只顯示黃框 ROI(可與 3b 旋轉預覽同時開啟)。"""
        self._show_roi_only = not self._show_roi_only
        self._sync_roi_btn_style()
        self._update_deskew_label()
        if self._show_roi_only:
            if self._show_deskew:
                self.status_var.set("* Preview: deskewed yellow ROI only")
            else:
                self.status_var.set("* Preview: yellow ROI only (991×557 ref)")
        else:
            if self._show_deskew:
                self.status_var.set("* Preview: deskewed yellow crop (full panel)")
            else:
                self.status_var.set("* Preview: full camera frame")
        self._refresh_view_layout()
        self.snapshot_view_state("3a_roi")

    def _feed_deskew_from_overlay(self, ov):
        """從偵測 overlay 的 rot 角餵入 DeskewTracker。"""
        if ov is None:
            return
        if self._show_deskew and self._deskew.frozen:
            return
        try:
            from wafer_align import _unpack_overlay
            parts = _unpack_overlay(ov)
            if parts is None:
                return
            rot = parts[6]
            if rot is None:
                return
            ang = rot[0] if isinstance(rot, (tuple, list)) else rot
            method = rot[2] if isinstance(rot, (tuple, list)) and len(rot) > 2 else None
            corners = rot[1] if isinstance(rot, (tuple, list)) and len(rot) > 1 else None
            from wafer_align import SETTINGS, deskew_updates_paused
            if not SETTINGS.get("deskew_auto_angle", True) or self._deskew.frozen:
                return
            if deskew_updates_paused() or SETTINGS.get("deskew_freeze_display"):
                return
            src_lbl = rot[3] if isinstance(rot, (tuple, list)) and len(rot) > 3 else None
            src_bbox = parts[4]
            self._deskew.add_sample(
                ang, method, corners,
                source_label=src_lbl, source_bbox=src_bbox, raw_angle=ang)
            if self.lbl_deskew is not None:
                if self._deskew.locked_angle is not None:
                    if self.btn_deskew_view is not None:
                        if self.btn_deskew_view.cget("state") == str(tk.DISABLED):
                            self.btn_deskew_view.config(state=tk.NORMAL)
                    self._update_deskew_label()
                else:
                    n = len(self._deskew._samples)
                    from wafer_align import DESKEW_MIN_SAMPLES
                    self.lbl_deskew.config(
                        text=f"Deskew: collecting {n}/{DESKEW_MIN_SAMPLES}...",
                        fg="#f39c12")
        except Exception:
            pass

    def _render(self, frame, stats: dict):
        from ui.render import render_camera_frame
        self._last_render_stats = stats
        # 偵測框/deskew 座標為全解析度 — 勿用縮圖 preview 繪製
        src = self._pick_render_frame()
        if src is None:
            src = frame
        render_camera_frame(self, src, stats)
        self.lbl_fps.config(text=f"FPS:  {stats['fps']:.1f}")
        self.lbl_focus.config(text=f"Focus score:  {stats['focus']:.1f}")
        self._update_af_hud(stats["focus"])
        self._update_focus_graph(stats["focus"])
        if stats["recording"]:
            s = int(stats["rec_elapsed"])
            self.lbl_rec.config(
                text=f"Rec: {s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
            )


    def _update_focus_graph(self, focus: float):
        """即時清晰度波形(自動對焦調校核心工具)。完全重作:

        重點是「一定看得到上下起伏」——
          • Y 軸自動縮放到視窗內 min~max,並強制最小顯示跨度,連微小變化都放大可見。
          • 線會由左往右捲動(deque maxlen=240),像心電圖。
          • 即時數字大字顯示,綠色虛線=視窗峰值,紅點=目前位置。
          • 真正完全凍住(整個視窗跨度≈0)才提示「沒在變」。
        """
        focus = float(focus)
        self._focus_history.append(focus)

        # 自動對焦最佳分數(執行中顯示控制器追到的峰值,否則顯示近期觀測峰值)
        af_running = getattr(self.af, "enabled", False)
        if af_running:
            best = getattr(self.af, "best_score", 0.0) or 0.0
            self.lbl_af_best.config(text=f"Best score:  {best:.1f}")
        else:
            self._focus_peak_seen = max(self._focus_peak_seen * 0.999, focus)
            self.lbl_af_best.config(text=f"Peak (recent):  {self._focus_peak_seen:.1f}")

        cv = self.focus_graph
        try:
            w = cv.winfo_width()
            h = cv.winfo_height()
            if w < 4 or h < 4:
                return
            cv.delete("all")
            data = list(self._focus_history)
            if len(data) < 2:
                return

            lo = min(data)
            hi = max(data)
            raw_span = hi - lo
            # 0925:縱軸改對數刻度 —— 很糊時的 5 分和清楚時的 1700 分都看得到起伏(與對焦程式看「百分比」一致)
            _lg = lambda v: math.log(max(float(v), 0.1))
            llo, lhi = _lg(lo), _lg(hi)
            span = max(lhi - llo, 0.05)     # 最小顯示跨度 ≈ 5%
            vlo = (lhi + llo) / 2.0 - span / 2.0
            pad = 6
            top, bot = pad, h - pad
            usable = max(1.0, bot - top)
            n = len(data)
            step_x = (w - 2 * pad) / float(max(1, n - 1))

            def y_of(v):
                return bot - usable * ((_lg(v) - vlo) / span)

            # 背景水平格線(四等分),讓上下移動有參照
            for f in (0.25, 0.5, 0.75):
                gy = top + usable * f
                cv.create_line(pad, gy, w - pad, gy, fill="#1d2640")

            # 峰值水平參考線(綠虛線)
            peak_y = y_of(hi)
            cv.create_line(pad, peak_y, w - pad, peak_y, fill="#27ae60", dash=(2, 3))

            # 填色面積 + 主曲線
            line_pts = []
            for i, v in enumerate(data):
                line_pts.append(pad + i * step_x)
                line_pts.append(y_of(v))
            area = [pad, bot] + line_pts + [pad + (n - 1) * step_x, bot]
            cv.create_polygon(*area, fill="#3a2f12", outline="")
            cv.create_line(*line_pts, fill="#f39c12", width=2)

            # 目前位置紅點
            cx, cy = line_pts[-2], line_pts[-1]
            cv.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="#e74c3c", outline="")

            # 文字標註:大字目前值(左上)、視窗 min~max(右上)、近 1 秒變化量
            cur = data[-1]
            recent = data[-30:] if len(data) >= 30 else data
            delta = recent[-1] - recent[0]
            arrow = "▲" if delta > 0.3 else ("▼" if delta < -0.3 else "•")
            acol = "#2ecc71" if delta > 0.3 else ("#e74c3c" if delta < -0.3 else "#7f8c9b")
            cv.create_text(pad + 2, top + 1, anchor=tk.NW, fill="#f6c343",
                           font=self._font_bold, text=f"{cur:.0f}")
            cv.create_text(pad + 2, bot - 1, anchor=tk.SW, fill=acol,
                           font=self._font_small, text=f"{arrow} {delta:+.0f}")
            cv.create_text(w - pad - 2, top + 1, anchor=tk.NE, fill="#7f8c9b",
                           font=self._font_small, text=f"{lo:.0f}~{hi:.0f}")

            # 「凍住」提示:只在「自動對焦進行中(馬達應該在動、銳利度應該要變)」
            # 但整窗都死平(raw_span≈0)時才顯示。靜止場景銳利度本來就恆定,
            # 不該被誤判為凍住,所以加上 self.af.enabled 這個閘門。
            # 注意:Tk Canvas 預設字型不一定有中文字模,中文會變紅色方塊(tofu),
            #       所以這裡的提示一律用英文,確保任何環境都看得到實際訊息。
            af_running = bool(getattr(self.af, "enabled", False))
            if af_running and raw_span < 0.5:
                cv.create_text(w // 2, h // 2, anchor=tk.CENTER, fill="#e74c3c",
                               font=self._font_small,
                               text="FOCUS NOT UPDATING (feed frozen?)")
        except Exception:
            pass

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def _on_motor_event(self, event):
        if event["type"] == "MPU":
            mpu_data = {}
            for part in event.get("raw", "").split()[1:]:
                if "=" in part:
                    try:
                        k, v = part.split("=")
                        mpu_data[k] = float(v)
                    except ValueError:
                        pass
            # Reset watchdog timer — data is flowing
            self._mpu_last_data_time = time.time()
            self._mpu_consecutive_errors = 0
            self.root.after(0, lambda: self._mpu_hw_warn_lbl.config(text=""))
            self.root.after(0, self._update_mpu_ui, mpu_data)
            dev = self.tilt_recorder.feed(mpu_data)
            if dev:
                self.root.after(0, lambda d=dev: self._on_tilt_sample(d))
        elif event["type"] == "ERROR":
            msg = event.get("message", "")
            if "MPU" in msg.upper():
                self._mpu_consecutive_errors += 1
                if self._mpu_consecutive_errors >= 8 and self._is_fatal_mpu_error(msg):
                    self.root.after(0, self._handle_mpu_hw_error, f"{msg} (consecutive count: {self._mpu_consecutive_errors})")
                else:
                    self.root.after(0, lambda m=msg: self._mpu_hw_warn_lbl.config(
                        text=f"[!] MPU warning: {m} ({self._mpu_consecutive_errors}/5)", fg="#f39c12"))
            elif "NOT REMOTE MODE" in msg.upper():
                self.root.after(0, lambda: self._set_control_mode("LOCAL"))
                self.root.after(0, lambda: self.status_var.set(
                    "[!] Firmware is outdated (needs REMOTE); please reflash mega.ino"))
            else:
                self.root.after(0, lambda m=msg: self.status_var.set(f"[!] ERROR: {m}"))
                self.root.after(0, lambda m=msg: self._show_error_banner(f"[!] ERROR: {m}"))
        elif event["type"] == "ESTOP":
            self.root.after(0, self._handle_estop)
            self.root.after(0, lambda: self._show_error_banner("[!] E-STOP A2 - all motors stopped"))
        elif event["type"] == "LIMIT":
            self.root.after(0, lambda axis=event.get("axis", ""), pin=event.get("pin", ""):
                            self.status_var.set(f"[!] Limit switch triggered on {axis} (Pin {pin})"))
            self.root.after(0, lambda axis=event.get("axis", ""), pin=event.get("pin", ""):
                            self._show_error_banner(f"[!] Limit switch triggered on {axis} (Pin {pin})"))
        elif event["type"] == "MODE":
            self.root.after(0, lambda m=event.get("mode", "UNKNOWN"): self._set_control_mode(m))

    def _on_tilt_sample(self, dev: dict):
        self._last_tilt_dev = dev
        self.lbl_tilt_log.config(text=self.tilt_recorder.bias_summary())
        if self.auto_v3_level.get():
            self._hold_v3_for_tilt(dev)

    def _start_auto_level_timer(self):
        if self._auto_level_timer is not None:
            return

        def tick():
            self._auto_level_timer = None
            if not self.auto_v3_level.get():
                return
            if self._motor_motion_state.get("V1") == "STOP":
                return
            # V1 長按時定期重送，避免限位/急停後只剩 V3 自動補償在動
            self._resend_axis_jog_if_active("V1")
            if self._last_tilt_dev:
                self._hold_v3_for_tilt(self._last_tilt_dev)
            self._auto_level_timer = self.root.after(200, tick)

        self._auto_level_timer = self.root.after(100, tick)

    def _stop_auto_level_timer(self):
        if self._auto_level_timer is not None:
            try:
                self.root.after_cancel(self._auto_level_timer)
            except Exception:
                pass
            self._auto_level_timer = None

    def _tilt_delta(self, dev: dict) -> float:
        if TILT_AXIS == "roll":
            return dev.get("d_roll", 0.0)
        return dev.get("d_pitch", 0.0)

    def _resend_axis_jog_if_active(self, axis: str):
        """長按/持續運轉狀態下重送 FWD/REV（韌體收到一次 STOP 後不會自動恢復）。"""
        if not self.af.mc:
            return
        state = self._motor_motion_state.get(axis, "STOP")
        if state not in ("FWD", "REV"):
            return
        try:
            speed = self._get_speed_for_axis(axis)
            self.af.mc.set_speed(axis, speed)
            if state == "FWD":
                self.af.mc.forward(axis)
            else:
                self.af.mc.reverse(axis)
        except Exception:
            pass

    def _stop_auto_v3(self, reason: str = ""):
        was_active = getattr(self, "_v3_auto_active", False)
        if was_active and self.af.mc:
            try:
                self.af.mc.stop("V3")
            except Exception:
                pass
        self._v3_auto_active = False
        self._v3_auto_last_dir = None
        if self._motor_motion_state.get("V3") != "STOP":
            self._motor_motion_state["V3"] = "STOP"
            self.tilt_recorder.set_motor("V3", False)
        if was_active and reason:
            print(f"[AUTO-LEVEL] V3 stopped - {reason}")

    def _hold_v3_for_tilt(self, dev: dict):
        """V1 運轉時依 Roll 偏差快速帶動 V3 調平（感測器未就緒時略過）。"""
        if not self.auto_v3_level.get() or not self.af.mc:
            return
        if not dev:
            return

        v1 = self._motor_motion_state.get("V1", "STOP")
        delta = self._tilt_delta(dev)

        if v1 == "STOP":
            if getattr(self, "_v3_auto_active", False):
                self._stop_auto_v3("V1 released")
            return

        # 使用者手動控 V3 時不搶奪
        if self._motor_motion_state.get("V3") in ("FWD", "REV") and not getattr(self, "_v3_auto_active", False):
            return

        active = getattr(self, "_v3_auto_active", False)
        thr = _AUTO_LEVEL_ROLL_OFF_DEG if active else _AUTO_LEVEL_ROLL_ON_DEG
        want = None
        if delta < -thr:
            want = "FWD"   # 左側(V3)偏低 -> 上抬
        elif delta > thr:
            want = "REV"   # 右側(V1)偏高 -> 下壓

        try:
            if want is None:
                if active:
                    self._stop_auto_v3(f"Level Δ={delta:+.2f}°")
                return

            if want == self._v3_auto_last_dir and active:
                return

            self._resend_axis_jog_if_active("V1")
            self.af.mc.set_speed("V3", _AUTO_LEVEL_V3_SPEED_US)
            if want == "FWD":
                self.af.mc.forward("V3")
            else:
                self.af.mc.reverse("V3")
            self._motor_motion_state["V3"] = want
            self._v3_auto_active = True
            self._v3_auto_last_dir = want
            self.tilt_recorder.set_motor("V3", True)
            axis = "Roll" if TILT_AXIS == "roll" else "Pitch"
            print(
                f"[AUTO-LEVEL] V1={self._motor_motion_state.get('V1')} + V3 {want} "
                f"Δ{axis}={delta:+.2f}°"
            )
        except Exception as e:
            print(f"[AUTO-LEVEL] failed: {e}")

    def _handle_estop(self):
        self._stop_auto_level_timer()
        self._v3_auto_active = False
        self._v3_auto_last_dir = None
        for ax in list(self._motor_motion_state.keys()):
            self._motor_motion_state[ax] = "STOP"
            self.tilt_recorder.set_motor(ax, False)
        self._active_keys.clear()
        for tid in list(self._release_timers.values()):
            try:
                self.root.after_cancel(tid)
            except Exception:
                pass
        self._release_timers.clear()
        self.status_var.set("[!] E-STOP A2 - all motors stopped")

    # ── MPU hardware-error helpers ────────────────────────────────────────────

    @staticmethod
    def _is_fatal_mpu_error(msg: str) -> bool:
        up = (msg or "").upper()
        if "WRITE" in up or "READ BYTES" in up:
            return False
        return any(k in up for k in ("WAKE", "NOT SUPPORTED", "NOT CONNECTED", "HARDWARE"))

    def _check_mpu_hw_error(self):
        """啟動後僅在致命 MPU 故障時停用感測器（不影響馬達）。"""
        if self.af.mc and self.af.mc.mpu_hw_error:
            msg = self.af.mc.mpu_hw_error_msg
            if self._is_fatal_mpu_error(msg):
                self._handle_mpu_hw_error(msg)

    def _handle_mpu_hw_error(self, msg: str):
        """致命感測器故障：停用 MPU 選項並提示（馬達仍可操作）。"""
        try:
            self._mpu_hw_warn_lbl.config(text=f"[!] MPU hardware error: {msg}")
            self._mpu_cb_widget.config(state=tk.DISABLED, fg="#888888")
            self.mpu_active.set(False)
            if self._mpu_watchdog_id is not None:
                self.root.after_cancel(self._mpu_watchdog_id)
                self._mpu_watchdog_id = None
            if self.af.mc:
                try:
                    self.af.mc.mpu_off()
                except Exception:
                    pass
        except Exception:
            pass

    def _schedule_mpu_watchdog(self):
        """Re-schedule a 3-second watchdog. If no MPU data arrives, auto-send MPU OFF."""
        _WATCHDOG_MS = 3000
        if self._mpu_watchdog_id is not None:
            self.root.after_cancel(self._mpu_watchdog_id)
        self._mpu_watchdog_id = self.root.after(_WATCHDOG_MS, self._mpu_watchdog_fire)

    def _mpu_watchdog_fire(self):
        """Called when no MPU data has arrived for 3 seconds while MPU is active."""
        self._mpu_watchdog_id = None
        if not self.mpu_active.get():
            return  # user already turned it off
        elapsed = time.time() - getattr(self, "_mpu_last_data_time", 0)
        if elapsed >= 2.9:  # still no data
            print("[UI] MPU watchdog: no data received — auto-disabling MPU")
            self.mpu_active.set(False)
            self.status_var.set("[!] No MPU data detected; auto-disabled (check sensor connection)")
            if self.af.mc:
                try:
                    self.af.mc.mpu_off()
                except Exception:
                    pass


    def _update_mpu_ui(self, mpu_data):
        pitch = mpu_data.get("PITCH", "--")
        roll = mpu_data.get("ROLL", "--")
        ax = mpu_data.get("AX", "--")
        ay = mpu_data.get("AY", "--")
        az = mpu_data.get("AZ", "--")
        gx = mpu_data.get("GX", "--")
        gy = mpu_data.get("GY", "--")
        gz = mpu_data.get("GZ", "--")
        temp = mpu_data.get("TEMP", "--")

        pitch_str = f"{pitch:+.3f}°" if isinstance(pitch, (int, float)) else f"{pitch}"
        roll_str = f"{roll:+.3f}°" if isinstance(roll, (int, float)) else f"{roll}"
        self.lbl_mpu_pitch_roll.config(text=f"Pitch: {pitch_str} | Roll: {roll_str}")

        ax_str = f"{ax:+.3f}" if isinstance(ax, (int, float)) else f"{ax}"
        ay_str = f"{ay:+.3f}" if isinstance(ay, (int, float)) else f"{ay}"
        az_str = f"{az:+.3f}" if isinstance(az, (int, float)) else f"{az}"
        self.lbl_mpu_accel.config(text=f"Accel: X:{ax_str} Y:{ay_str} Z:{az_str} (g)")

        gx_str = f"{gx:+.3f}" if isinstance(gx, (int, float)) else f"{gx}"
        gy_str = f"{gy:+.3f}" if isinstance(gy, (int, float)) else f"{gy}"
        gz_str = f"{gz:+.3f}" if isinstance(gz, (int, float)) else f"{gz}"
        self.lbl_mpu_gyro.config(text=f"Gyro: X:{gx_str} Y:{gy_str} Z:{gz_str} (°/s)")

        if isinstance(temp, (int, float)):
            self.lbl_mpu_temp.config(text=f"MPU Temp: {temp:.1f}°C")

    def on_close(self):
        if getattr(self, "_closing", False):
            return
        self._closing = True
        self.tilt_recorder.close()
        try:
            self.af.stop()
        except Exception:
            pass
        self.cam.stop()
        self.root.destroy()
