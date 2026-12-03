"""AlignGUI — Tkinter 晶圓對位側欄。"""

import os
import sys
import time
import json
import queue
import threading
import datetime
import re

import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont

import numpy as np
import cv2
from PIL import Image, ImageTk

from camera_core import CameraManager, OUTPUT_DIR
import calibrate_xy as cal
import alignment as aln

from align.config import (
    SETTINGS, WORKFLOW_STEPS, X_AXIS, Y_AXIS,
    SNAP_REFS, CALIB_JSON, TEMPLATE_HALF, MATCH_THRESH,
    YELLOW_ROI_W, YELLOW_ROI_H, YELLOW_ROI_REF_W, YELLOW_ROI_REF_H,
    JOG_DIRS, yellow_roi_rect,
)
from align.logging import det_log as _det_log
from align.roi import crop_center_roi as _crop_center_roi
from align.centering import compute_center_offset, pause_deskew_updates
from align.overlay import (
    CENTER_STATUS, center_status_set,
    draw_center_status_banner, draw_center_guide,
)
from align.deskew import (
    DeskewTracker, rotate_deskew_frame, deskew_yellow_region,
    estimate_deskew_weighted, _draw_rotated_overlay,
)
from align.view_coords import deskew_view_context, geom_offset_in_view
from align.detection.helpers import (
    _unpack_overlay, _display_label, _default_model_paths,
    anchor_centered_for_sub_overlay, anchor_needs_nav_hint, _offset_zone_text,
)
from align.detection.onnx import (
    _ONNX_CACHE, _onnx_providers_resolve, _load_onnx_session, _onnx_class_names,
)
from align.detection.models import (
    _load_yolo, _load_rfdetr, _rfdetr_cache_key, _rfdetr_class_names,
    _RFDETR_CACHE,
)
from align.aligner import Aligner

try:
    import models_config as _MC
except ImportError:
    _MC = None

DET_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_detection_logs")

from align.imaging import load_templates, _gray
from align.detection.modes import RFDETR_MODES, apply_rfdetr_mode, _sync_roi_ref_from_frame
from align.detection.verify import (
    format_model_info, preload_rfdetr_before_ui, verify_rfdetr, unload_rfdetr,
    _apply_v6_torch_defaults, _restore_v6_torch_defaults, _PRELOAD_RESULT,
    _skip_infer_on_load,
)

class AlignGUI:
    def __init__(self, root, mc=None, get_frame_fn=None, embed=False,
                 sidebar_mode=False, host_app=None):
        """
        embed=True：嵌入 CV4 主介面。馬達(mc)與相機畫面(get_frame_fn)由 CV4 提供。
        sidebar_mode=True：精簡 UI 建在 root(Frame) 內,供主視窗右欄 Workflow 使用。
        host_app：MicroscopeApp,提供步驟 1(AF)/3(Deskew) 按鈕回呼。
        """
        self.root = root
        self._embed = bool(embed)
        self._sidebar_mode = bool(sidebar_mode)
        self._host_app = host_app
        self._ext_get_frame = get_frame_fn
        try:
            root.configure(bg="#16213e" if self._sidebar_mode else "#1a1a2e")
        except Exception:
            pass
        if not self._embed:
            # 獨立視窗模式：root 是 Toplevel，可以設標題/大小（嵌入 CV4 時 root 是 Frame，
            # 這些 Toplevel-only 方法會壞掉，所以要跳過）
            root.title("Wafer Auto-Align")
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            w = min(900, max(700, sw - 40))
            h = min(620, max(420, sh - 80))
            root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
            root.minsize(640, 400)
            if sw <= 1280 or sh <= 800:
                try: root.attributes("-zoomed", True)
                except: pass

        self.cam = CameraManager()
        self.mc  = mc           # embed：用 CV4 已連好的 MegaController
        self.jig = None
        self._latest_raw = None
        self._frame_q  = queue.Queue(maxsize=1)
        self._ui_q     = queue.Queue()
        self._img_id   = None
        self._busy     = False
        self._cam_src  = None
        self._last_frame_t = 0.0
        self._templates    = None
        self._calib        = None
        self._aligner      = None     # 移動引擎(連馬達後建立)
        self._vec_a        = None     # 記錄到的 L4->L5 真實步數
        self._vec_b        = None     # 記錄到的 vec_b
        # overlay: (dx_px, dy_px, score, label[, bbox]) from latest match
        self._match_overlay = None
        self._live_match    = False   # 持續比對開關
        self._lm_busy       = False   # Live match 推論中(背景執行緒),避免重疊送推論
        self._alive         = True    # embed：被 CV4 拆掉停靠面板後，停掉所有 after 輪詢
        # RF-DETR embed 面板狀態機
        self._det_state     = "idle"  # idle | loading | ready | running | failed
        self._det_backend   = "rfdetr_onnx"
        self._flow_done     = {i: False for i in range(1, len(WORKFLOW_STEPS) + 1)}
        self._flow_active   = 1
        self._lbl_flow_status = None
        self._det_error     = None
        self._det_load_busy = False
        self._centering_busy = False
        self._centerline_live_active = False
        self._centerline_live_job = None
        self._btn_load_rfdetr = None
        self._btn_start_detect = None
        self._btn_stop_detect = None
        self._btn_unload_rfdetr = None
        self._cb_rfdetr_mode = None
        self._var_rfdetr_mode = None
        self._lbl_rfdetr_status = None
        self._lbl_model_info = None
        self._lbl_det_health = None
        self._det_model_info = None
        self._rfdetr_mode = "v6.2"
        self._loaded_mode_key = None   # 目前權重已載入的 mode；與下拉相同時鎖 2a Load
        self._deskew_last_ts = 0.0
        self._det_hit_count = 0
        self._det_miss_count = 0
        self._det_last_infer_ms = 0.0
        self._det_active_provider = ""
        # sidebar/embed 精簡 UI 不建立的 widget — 預設 None 避免 after 回呼 AttributeError
        self.canvas = None
        self._var_detector = None
        self._var_motor_speed = None
        self._btn_live = None
        apply_rfdetr_mode(self._rfdetr_mode)
        self._det_backend = SETTINGS.get("detector", "rfdetr_onnx")
        self._log_txt = None

        self._build_ui()
        if self._embed:
            self._bind_motor_jig()
            # Camera frames from CV4 host window
            root.after(33, self._poll_external_frame)
            # UI 出現前預載:僅 session/full 模式才直接套用;weights 檢查仍要背景載入
            pre = _PRELOAD_RESULT
            if pre is not None and pre.get("ok") and not pre.get("weights_only"):
                self._on_verify_result(pre, "startup preload (before UI)")
            else:
                det0 = SETTINGS.get("detector", "rfdetr_onnx")
                root.after(200, lambda d=det0: self._run_verify_load(
                    d, "sidebar auto-load"))
        else:
            self.cam.on_frame = self._on_frame
        root.after(33,   self._poll_render)
        root.after(50,   self._poll_ui)
        root.after(1500, self._watchdog)
        root.after(400,  self._poll_livematch)

    def _bind_motor_jig(self) -> bool:
        """Build XY jog engine when motor controller is available."""
        if self.mc is None:
            return False
        if self.jig is not None:
            return True
        try:
            self.jig = cal.MotorJig(self.mc, dry_run=False)
            self.jig.speed_us = int(SETTINGS.get("center_motor_speed_us", 11000))
            mode = "?"
            try:
                mode = self.mc.get_control_mode()
            except Exception:
                pass
            if self._embed:
                self._logln(
                    f"Motor jig ready (mode={mode}). Use CV4 main window for Z focus.")
            else:
                self._logln(f"Motor jig ready (mode={mode})")
            _det_log(f"MOTOR jig ready mode={mode}")
            return True
        except Exception as e:
            self._logln(f"Motor jig failed: {e}")
            _det_log(f"MOTOR jig failed: {e}")
            return False

    def set_motor_controller(self, mc):
        """Embed: host connected motor after workflow panel was created."""
        self.mc = mc
        if self._bind_motor_jig():
            self._sync_aligner_bindings()

    def _poll_external_frame(self):
        """embed 模式：把 CV4 的最新畫面抓進來，沿用既有 _on_frame 管線。"""
        try:
            if self._ext_get_frame is not None:
                f = self._ext_get_frame()
                if f is not None:
                    self._on_frame(f, None)
        finally:
            self._reschedule(33, self._poll_external_frame)

    def _cam_ready(self):
        """embed 模式看 CV4 有沒有畫面；獨立模式看自家相機有沒有在跑。"""
        if self._embed:
            return self._ext_get_frame is not None and self._ext_get_frame() is not None
        return self.cam.running

    def _reschedule(self, ms, fn):
        """只在面板還活著（root 還在）時重新排程，避免被 CV4 拆掉後 after 噴 TclError。"""
        if not self._alive:
            return
        try:
            if self.root.winfo_exists():
                self.root.after(ms, fn)
            else:
                self._alive = False
        except Exception:
            self._alive = False

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_sidebar_workflow_ui(self, side, btn, fs, fw, fst, side_w):
        """Right-sidebar compact workflow: steps 1-5, mode dropdown only."""
        host = self._host_app
        self._lbl_flow_status = None
        self._lbl_align_status = None

        # Step 1 — AF
        tk.Label(side, text="1. Autofocus", font=fw, fg="#7eb8f7", bg="#16213e").pack(
            anchor=tk.W, pady=(4, 0))
        if host is not None:
            host.lbl_af_hud = tk.Label(
                side, text="Sharp: --  |  AF: --",
                font=fs, fg="#f5b041", bg="#16213e", anchor=tk.W)
            host.lbl_af_hud.pack(fill=tk.X, pady=(0, 1))
            af_btn = btn("1. Start AF", "#e67e22", host._toggle_af, big=False)
            af_btn.pack(fill=tk.X, pady=1)
            host.btn_af = af_btn
        else:
            tk.Label(side, text="(use main window AF)", font=fs, fg="#7f8c8d",
                     bg="#16213e").pack(anchor=tk.W)

        # Step 2 — detection
        hdr2 = tk.Frame(side, bg="#16213e")
        hdr2.pack(fill=tk.X, pady=(6, 0))
        tk.Label(hdr2, text="2. Detection", font=fw, fg="#7eb8f7", bg="#16213e").pack(
            side=tk.LEFT)
        self._lbl_det_status = tk.Label(
            hdr2, text="not loaded", font=fs, fg="#9fb3c8", bg="#16213e", anchor=tk.W)
        self._lbl_det_status.pack(side=tk.LEFT, padx=(6, 0))
        self._lbl_rfdetr_status = self._lbl_det_status
        self._lbl_model_info = None

        mode_vals = [RFDETR_MODES[k]["label"] for k in RFDETR_MODES]
        keys = list(RFDETR_MODES.keys())
        self._var_rfdetr_mode = tk.StringVar(value=RFDETR_MODES.get(self._rfdetr_mode, keys[-1])["label"])
        self._cb_rfdetr_mode = ttk.Combobox(
            side, textvariable=self._var_rfdetr_mode, state="readonly",
            width=22, values=mode_vals)
        self._cb_rfdetr_mode.pack(fill=tk.X, pady=(2, 3))
        self._cb_rfdetr_mode.bind("<<ComboboxSelected>>", self._on_rfdetr_mode_select)

        det_grid = tk.Frame(side, bg="#16213e")
        det_grid.pack(fill=tk.X, pady=1)
        det_grid.columnconfigure(0, weight=1)
        det_grid.columnconfigure(1, weight=1)
        self._btn_load_rfdetr = btn("2a Load", "#8e44ad", self._load_rfdetr_btn, parent=det_grid)
        self._btn_load_rfdetr.grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=1)
        self._btn_start_detect = btn("2 Start", "#27ae60", self._start_detection_btn, parent=det_grid)
        self._btn_start_detect.grid(row=0, column=1, sticky="ew", padx=(2, 0), pady=1)
        self._btn_stop_detect = btn("Stop", "#c0392b", self._stop_detection_btn, parent=det_grid)
        self._btn_stop_detect.grid(row=1, column=0, sticky="ew", padx=(0, 2), pady=1)
        self._btn_unload_rfdetr = btn("Unload", "#7f8c8d", self._unload_rfdetr_btn, parent=det_grid)
        self._btn_unload_rfdetr.grid(row=1, column=1, sticky="ew", padx=(2, 0), pady=1)

        self._lbl_det_track = tk.Label(
            side, text="", font=fs, fg="#9fd0a0", bg="#16213e", anchor=tk.W,
            justify=tk.LEFT)
        self._lbl_det_track.pack(fill=tk.X, pady=(0, 2))
        self._lbl_det_health = tk.Label(
            side, text="", font=fs, fg="#7f8c9b", bg="#16213e", anchor=tk.W,
            justify=tk.LEFT)
        self._lbl_det_health.pack(fill=tk.X, pady=(0, 2))

        # Step 3 — deskew (2 rows)
        tk.Label(side, text="3. Deskew", font=fw, fg="#7eb8f7", bg="#16213e").pack(
            anchor=tk.W, pady=(6, 0))
        if host is not None:
            ds_r1 = tk.Frame(side, bg="#16213e")
            ds_r1.pack(fill=tk.X, pady=1)
            host.btn_roi_view = btn("3a ROI", "#d4a017", host._toggle_roi_view, parent=ds_r1)
            host.btn_roi_view.grid(row=0, column=0, padx=(0, 2))
            try:
                host.btn_roi_view.config(state=tk.DISABLED)
            except Exception:
                pass
            host.btn_deskew_view = btn("3b Dsk prv", "#8e44ad",
                                       host._toggle_deskew_view, parent=ds_r1)
            host.btn_deskew_view.grid(row=0, column=1, padx=(2, 0))
            try:
                host.btn_deskew_view.config(state=tk.DISABLED)
            except Exception:
                pass
            ds_r2 = tk.Frame(side, bg="#16213e")
            ds_r2.pack(fill=tk.X, pady=1)
            host._btn_deskew_lock = btn("3c Lock", "#16a085",
                                        host._lock_deskew_now, parent=ds_r2)
            host._btn_deskew_lock.grid(row=0, column=0)
            host.lbl_deskew = tk.Label(side, text="Deskew: --",
                                       fg="#bb8fce", bg="#16213e",
                                       font=fs, anchor=tk.W)
            host.lbl_deskew.pack(fill=tk.X)

        # Step 4 — center
        tk.Label(side, text="4. Center", font=fw, fg="#7eb8f7", bg="#16213e").pack(
            anchor=tk.W, pady=(6, 0))
        self._btn_center_now = btn("4. Center", "#16a085",
                                   self._center_platform_once, big=False)
        self._btn_center_now.pack(fill=tk.X, pady=1)

        # Step 5 — centerlines
        tk.Label(side, text="5. Centerlines", font=fw, fg="#7eb8f7", bg="#16213e").pack(
            anchor=tk.W, pady=(6, 0))
        self._btn_centerline = btn("5. Measure", "#2980b9",
                                   self._measure_centerlines_btn, big=False)
        self._btn_centerline.pack(fill=tk.X, pady=1)
        self._lbl_centerline = tk.Label(
            side, text="—", font=fs, fg="#85c1e9", bg="#16213e",
            anchor=tk.W, justify=tk.LEFT, wraplength=side_w - 8)
        self._lbl_centerline.pack(fill=tk.X, pady=(0, 4))

    def _build_ui(self):
        f  = tkfont.nametofont("TkDefaultFont").copy(); f.configure(size=10)
        fb = f.copy(); fb.configure(weight="bold")
        fs = f.copy(); fs.configure(size=9)
        self._f, self._fb, self._fs = f, fb, fs

        if self._sidebar_mode:
            side = tk.Frame(self.root, bg="#16213e", padx=4, pady=4)
            side.pack(fill=tk.BOTH, expand=True)

            fw = f.copy()
            fw.configure(size=8)          # step titles (smaller than section headers)
            fst = f.copy()
            fst.configure(size=8)         # step buttons

            def btn(txt, bg, cmd, parent=side, big=False, width=9):
                return tk.Button(parent, text=txt, bg=bg, fg="white",
                                 font=fb if big else fst,
                                 activebackground=bg, relief=tk.FLAT,
                                 command=cmd, padx=2, pady=2, width=width)

            self._build_sidebar_workflow_ui(side, btn, fs, fw, fst, 360)
            self._refresh_det_buttons()
            return

        main = tk.Frame(self.root, bg="#1a1a2e")
        main.pack(fill=tk.BOTH, expand=True)

        # 左:相機畫面
        #   embed 模式(嵌入 CV4)下「不」重建相機畫面 ── CV4 主視窗已經有唯一的即時畫面,
        #   這裡再開一個只是同一路影像的重複預覽。對位的視覺回饋(命中哪個模板/偏移/分數)
        #   改用右側「Align status」文字即時顯示,不再佔一塊重複的 live view。
        self.canvas = None
        if not self._embed:
            left = tk.Frame(main, bg="#0f0f23")
            left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
            self.canvas = tk.Canvas(left, bg="#0f0f23", highlightthickness=0)
            self.canvas.pack(fill=tk.BOTH, expand=True)

        # 右:控制(可捲動,避免下方按鈕被裁切)。embed 模式下沒有左欄,控制欄就吃滿整塊面板。
        _right_w = 300 if not self._embed else 320
        _side_w  = 282 if not self._embed else 302
        right = tk.Frame(main, bg="#16213e", width=_right_w)
        if self._embed:
            right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        else:
            right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        side_cv = tk.Canvas(right, bg="#16213e", highlightthickness=0, width=_side_w)
        side_sb = ttk.Scrollbar(right, orient=tk.VERTICAL, command=side_cv.yview)
        side = tk.Frame(side_cv, bg="#16213e", padx=10, pady=8)
        side_win = side_cv.create_window((0, 0), window=side, anchor=tk.NW, width=_side_w)

        def _side_configure(_e=None):
            side_cv.configure(scrollregion=side_cv.bbox("all"))

        def _side_canvas_configure(e):
            side_cv.itemconfig(side_win, width=e.width)

        side.bind("<Configure>", _side_configure)
        side_cv.bind("<Configure>", _side_canvas_configure)
        side_cv.configure(yscrollcommand=side_sb.set)
        side_cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        side_sb.pack(side=tk.RIGHT, fill=tk.Y)

        def _side_wheel(e):
            if getattr(e, "num", 0) == 4:
                side_cv.yview_scroll(-3, "units")
            elif getattr(e, "num", 0) == 5:
                side_cv.yview_scroll(3, "units")
            else:
                side_cv.yview_scroll(int(-1 * (e.delta / 120)), "units")

        for wdg in (side_cv, side, right):
            wdg.bind("<MouseWheel>", _side_wheel)
            wdg.bind("<Button-4>", _side_wheel)
            wdg.bind("<Button-5>", _side_wheel)

        def sec(t):
            tk.Label(side, text=t, font=fb, fg="#7eb8f7",
                     bg="#16213e").pack(anchor=tk.W, pady=(10, 2))

        def btn(txt, bg, cmd, big=False):
            return tk.Button(side, text=txt, bg=bg, fg="white",
                             font=fb if big else f,
                             activebackground=bg, relief=tk.FLAT,
                             command=cmd, padx=4, pady=6 if big else 4)

        # embed 模式:對位狀態併入 Workflow(不再獨立 Align status 區塊)
        self._lbl_align_status = None

        # ── 所有設定 Var / 下游 Label 物件:兩種模式都建立 ──────────────────────────
        # embed 模式（嵌入 CV4）下，相機與對焦 V1~V3 全由 CV4 主視窗負責
        # （含 V1 自動調平 + Sync Z + 背隙保護），這裡不重建，避免出現會折斷平台的獨立對焦鈕。
        self._var_motor_speed = tk.StringVar(value="800")   # 供 _motor_speed_for 用
        if not self._embed:
            # 相機
            sec("(1) Camera")
            from camera_core import scan_cameras
            cams = scan_cameras()
            self._cam_cb = ttk.Combobox(side, state="readonly",
                                         values=[l for _, l in cams])
            self._cam_cb.pack(fill=tk.X)
            if cams: self._cam_cb.current(0)
            self._cams = cams
            self._btn_cam = btn("Connect camera", "#27ae60", self._toggle_cam)
            self._btn_cam.pack(fill=tk.X, pady=3)

            # 馬達
            sec("(2) Motor")
            self._lbl_mode = tk.Label(side, text="Mode: --", font=f,
                                       fg="#cccccc", bg="#16213e", anchor=tk.W)
            self._lbl_mode.pack(fill=tk.X)
            btn("Connect motor", "#2980b9", self._connect_motor).pack(fill=tk.X, pady=3)

            # ── 全馬達控制 V1~V5（對焦 + 平台，按住式：按下動、放開停）──────────────
            sec("(2)-1 Motor control V1~V5")
            tk.Label(side, text="[!] Standalone test window: V1 coarse tilts the platform — use small moves.\n"
                               "For real focusing use the CV4 main UI (auto-level / Sync Z protection).",
                     font=fs, fg="#e67e22", bg="#16213e", justify=tk.LEFT).pack(anchor=tk.W)
            tk.Label(side, text="V1/V2/V3=focus up/down (Z)  V4=left/right  V5=front/back\n(hold to move, release to stop; left/right button = the two directions)",
                     font=fs, fg="#9fb3c8", bg="#16213e", justify=tk.LEFT).pack(anchor=tk.W)
            # 每軸兩顆按鈕的方向標示（左鈕文字, 右鈕文字）
            mrow_lbls = [("V1", "Focus coarse", "^ Up", "v Down"),
                         ("V2", "Focus fine",   "^ Up", "v Down"),
                         ("V3", "Platform Z",   "^ Up", "v Down"),
                         ("V4", "Left/Right",   "< Left", "Right >"),
                         ("V5", "Front/Back",   "^ Front", "v Back")]
            for ax, desc, t_rev, t_fwd in mrow_lbls:
                row = tk.Frame(side, bg="#16213e"); row.pack(fill=tk.X, pady=1)
                tk.Label(row, text=f"{ax} {desc}", font=fs, fg="#cfd8e3",
                         bg="#16213e", width=9, anchor=tk.W).pack(side=tk.LEFT)
                b_rev = tk.Button(row, text=t_rev, bg="#34495e", fg="white", font=fs,
                                  width=5, relief=tk.FLAT, activebackground="#46627e")
                b_fwd = tk.Button(row, text=t_fwd, bg="#34495e", fg="white", font=fs,
                                  width=5, relief=tk.FLAT, activebackground="#46627e")
                b_rev.pack(side=tk.LEFT, padx=1); b_fwd.pack(side=tk.LEFT, padx=1)
                b_rev.bind("<ButtonPress-1>",   lambda e, a=ax: self._motor_press(a, False))
                b_rev.bind("<ButtonRelease-1>", lambda e, a=ax: self._motor_release(a))
                b_fwd.bind("<ButtonPress-1>",   lambda e, a=ax: self._motor_press(a, True))
                b_fwd.bind("<ButtonRelease-1>", lambda e, a=ax: self._motor_release(a))

            # ── 調速（µs 延時，數字越小越快；和 main.py 同款）──────────────────────
            spd_row = tk.Frame(side, bg="#16213e"); spd_row.pack(fill=tk.X, pady=(4, 1))
            tk.Label(spd_row, text="Speed µs delay", font=fs, fg="#cfd8e3",
                     bg="#16213e", width=9, anchor=tk.W).pack(side=tk.LEFT)
            tk.Entry(spd_row, textvariable=self._var_motor_speed, font=fs, width=7,
                     justify=tk.CENTER).pack(side=tk.LEFT, padx=2)
            tk.Label(spd_row, text="(smaller = faster)", font=fs, fg="#9fb3c8",
                     bg="#16213e").pack(side=tk.LEFT)
            preset_row = tk.Frame(side, bg="#16213e"); preset_row.pack(fill=tk.X, pady=(0, 2))
            tk.Label(preset_row, text="Preset", font=fs, fg="#cfd8e3",
                     bg="#16213e", width=9, anchor=tk.W).pack(side=tk.LEFT)
            for txt, val in (("Fast", "300"), ("Med", "800"), ("Slow", "2000")):
                tk.Button(preset_row, text=txt, bg="#2c3e50", fg="white", font=fs,
                          width=4, relief=tk.FLAT, activebackground="#46627e",
                          command=lambda v=val: self._var_motor_speed.set(v)
                          ).pack(side=tk.LEFT, padx=1)
        else:
            # embed dock 舊版(獨立左欄);sidebar 模式不顯示此段
            if not self._sidebar_mode:
                tk.Label(side, text="Align settings",
                         font=fb, fg="#7eb8f7", bg="#16213e", justify=tk.LEFT).pack(
                    anchor=tk.W, pady=(6, 2))

        # ── 所有設定 Var / 下游 Label 物件:兩種模式都建立 ──────────────────────────
        #    embed 模式只顯示精簡面板,但這些物件被 _apply_settings / _jog /
        #    _repeat_test / _update_acc / _record_* 等方法引用,沒建立會 AttributeError。
        self._var_axisswap = tk.BooleanVar(value=SETTINGS["axis_swap"])
        self._var_flipx    = tk.BooleanVar(value=SETTINGS["flip_x"])
        self._var_flipy    = tk.BooleanVar(value=SETTINGS["flip_y"])
        self._var_closed   = tk.BooleanVar(value=SETTINGS["closed_loop"])
        self._var_seat     = tk.StringVar(value=SETTINGS["seat_side"])
        self._var_detector = tk.StringVar(value=SETTINGS.get("detector", "template"))
        self._var_model    = tk.StringVar(value=str(SETTINGS.get("model_path") or ""))
        self._var_tclass   = tk.StringVar(value=str(SETTINGS.get("target_class") or ""))
        self._var_yconf    = tk.StringVar(value=str(SETTINGS.get("yolo_conf", 0.25)))
        self._var_blx      = tk.StringVar(value=str(SETTINGS["backlash_x"] if SETTINGS["backlash_x"] is not None else ""))
        self._var_bly      = tk.StringVar(value=str(SETTINGS["backlash_y"] if SETTINGS["backlash_y"] is not None else ""))
        self._step_var     = tk.StringVar(value="20")
        self._rep_var      = tk.StringVar(value="5")
        # 下游引用的 Label(embed 模式可能不顯示,但先建立成 side 的子物件)
        self._lbl_variant = tk.Label(side, text=f"Variant: {SETTINGS.get('variant','original')}",
                                     font=fb, fg="#f1c40f", bg="#16213e", anchor=tk.W)
        self._lbl_acc = tk.Label(side, text="From L4: X 0  Y 0",
                                 font=fs, fg="#f1c40f", bg="#16213e", anchor=tk.W)
        self._lbl_result = tk.Label(side, text="vec_a: --\nvec_b: --",
                                    font=fs, fg="#2ecc71", bg="#16213e",
                                    anchor=tk.W, justify=tk.LEFT, wraplength=270)
        self._lbl_testresult = tk.Label(
            side, text="Test result: not tested yet",
            font=fb, fg="#f39c12", bg="#0f0f23", anchor=tk.W,
            justify=tk.LEFT, wraplength=262, padx=6, pady=6)
        # _btn_live 被 _toggle_live 引用(改文字/顏色);embed 模式不顯示但需存在
        self._btn_live = btn("Live match (show score)", "#8e44ad", self._toggle_live)
        self._btn_save = None

        # log: sidebar 模式不顯示底部 log 區
        self._log_txt = None
        if not self._sidebar_mode:
            self._log_txt = tk.Text(self.root, height=4, bg="#0f0f23",
                                     fg="#cfd8e3", font=fs)
            self._log_txt.pack(fill=tk.X, side=tk.BOTTOM)

        def chk(text, var):
            tk.Checkbutton(side, text=text, variable=var, font=fs,
                           fg="#cfd8e3", bg="#16213e", selectcolor="#0f0f23",
                           activebackground="#16213e", anchor=tk.W).pack(fill=tk.X)

        if self._embed:
            # ── Workflow + align status (merged) ───────────────────────────────
            sec("Workflow")
            self._lbl_flow_status = tk.Label(
                side,
                text=self._flow_status_text(),
                font=fs, fg="#f1c40f", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8)
            self._lbl_flow_status.pack(fill=tk.X, pady=(0, 2))
            self._lbl_align_status = tk.Label(
                side, text="RF-DETR not loaded yet",
                font=fs, fg="#9fd0a0", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8)
            self._lbl_align_status.pack(fill=tk.X, pady=(0, 6))

            sec("RF-DETR Detection")
            self._lbl_rfdetr_status = tk.Label(
                side, text="Model not loaded",
                font=fs, fg="#9fb3c8", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8)
            self._lbl_rfdetr_status.pack(fill=tk.X, pady=(0, 4))
            self._lbl_model_info = tk.Label(
                side, text="—",
                font=fs, fg="#bdc3c7", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8)
            self._lbl_model_info.pack(fill=tk.X, pady=(0, 4))
            mrow = tk.Frame(side, bg="#16213e")
            mrow.pack(fill=tk.X, pady=(0, 6))
            tk.Label(mrow, text="Mode", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
            self._var_rfdetr_mode = tk.StringVar(value=RFDETR_MODES["v6.2"]["label"])
            mode_vals = [RFDETR_MODES[k]["label"] for k in ("v6", "v6.1", "v6.2")]
            self._cb_rfdetr_mode = ttk.Combobox(
                mrow, textvariable=self._var_rfdetr_mode, state="readonly",
                width=22, values=mode_vals)
            self._cb_rfdetr_mode.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
            self._cb_rfdetr_mode.bind("<<ComboboxSelected>>", self._on_rfdetr_mode_select)
            det_row1 = tk.Frame(side, bg="#16213e")
            det_row1.pack(fill=tk.X, pady=2)
            self._btn_load_rfdetr = btn("2a Load", "#8e44ad",
                                        self._load_rfdetr_btn, big=False)
            self._btn_load_rfdetr.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
            self._btn_start_detect = btn("2 Start", "#27ae60",
                                         self._start_detection_btn, big=False)
            self._btn_start_detect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
            det_row2 = tk.Frame(side, bg="#16213e")
            det_row2.pack(fill=tk.X, pady=2)
            self._btn_stop_detect = btn("Stop", "#c0392b",
                                        self._stop_detection_btn, big=False)
            self._btn_stop_detect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
            self._btn_unload_rfdetr = btn("Unload", "#7f8c8d",
                                          self._unload_rfdetr_btn, big=False)
            self._btn_unload_rfdetr.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

            sec("Navigation")
            tk.Label(
                side,
                text="Anchor: nmos / dienumber (detection class, not a separate die label)",
                font=fs, fg="#7f8c8d", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8,
            ).pack(fill=tk.X, pady=(0, 4))
            self._btn_center_now = btn("4. Center now", "#16a085",
                                       self._center_platform_once, big=False)
            self._btn_center_now.pack(fill=tk.X, pady=2)
            self._btn_centerline = btn("5. Centerlines", "#2980b9",
                                       self._measure_centerlines_btn, big=False)
            self._btn_centerline.pack(fill=tk.X, pady=2)
            self._lbl_centerline = tk.Label(
                side, text="Centerline: —",
                font=fs, fg="#85c1e9", bg="#16213e", anchor=tk.W, justify=tk.LEFT,
                wraplength=_side_w - 8, height=2)
            self._lbl_centerline.pack(fill=tk.X, pady=(0, 4))
            self._refresh_det_buttons()
            return

        # ── 以下為「獨立視窗」完整測試介面(embed 模式已 return,不會跑到這)──────────
        # ── 測試設定（所有測試參數都在這裡調，不必打環境變數）─────────────────────
        sec("(2)-2 Test Settings")
        self._lbl_variant.pack(fill=tk.X, pady=(0, 2))

        chk("Axis swap X=V4 / Y=V5 (fix 90°)", self._var_axisswap)
        chk("Flip X direction", self._var_flipx)
        chk("Flip Y direction", self._var_flipy)
        chk("Camera closed-loop auto-center", self._var_closed)

        # 閉環偵測後端:模板比對 / YOLO 偵測模型(v6)
        drow = tk.Frame(side, bg="#16213e"); drow.pack(fill=tk.X, pady=(2, 0))
        tk.Label(drow, text="Detector", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        ttk.Combobox(drow, textvariable=self._var_detector, state="readonly",
                     width=12, values=["template", "yolo", "rfdetr", "rfdetr_onnx"]
                     ).pack(side=tk.LEFT, padx=4)
        mprow = tk.Frame(side, bg="#16213e"); mprow.pack(fill=tk.X, pady=(2, 0))
        tk.Label(mprow, text="Model", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(mprow, textvariable=self._var_model, width=18, font=fs).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        crow = tk.Frame(side, bg="#16213e"); crow.pack(fill=tk.X, pady=(2, 0))
        tk.Label(crow, text="Class", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(crow, textvariable=self._var_tclass, width=8, font=fs).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(crow, text="Conf", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(crow, textvariable=self._var_yconf, width=5, font=fs).pack(side=tk.LEFT, padx=2)

        srow = tk.Frame(side, bg="#16213e"); srow.pack(fill=tk.X, pady=(2, 0))
        tk.Label(srow, text="Seat side", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        ttk.Combobox(srow, textvariable=self._var_seat, state="readonly",
                     width=4, values=["+", "-"]).pack(side=tk.LEFT, padx=4)

        brow = tk.Frame(side, bg="#16213e"); brow.pack(fill=tk.X, pady=(2, 0))
        tk.Label(brow, text="Backlash X", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(brow, textvariable=self._var_blx, width=5, font=f).pack(side=tk.LEFT, padx=(2, 6))
        tk.Label(brow, text="Y", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(brow, textvariable=self._var_bly, width=5, font=f).pack(side=tk.LEFT, padx=2)

        btn("[OK] Apply settings (rebuild move engine)", "#16a085", self._apply_settings).pack(fill=tk.X, pady=(3, 0))
        mb = tk.Frame(side, bg="#16213e"); mb.pack(fill=tk.X, pady=(2, 0))
        tk.Button(mb, text="Measure backlash X", bg="#8e44ad", fg="white", font=fs, relief=tk.FLAT,
                  command=lambda: self._do_measure_backlash("X")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        tk.Button(mb, text="Measure backlash Y", bg="#8e44ad", fg="white", font=fs, relief=tk.FLAT,
                  command=lambda: self._do_measure_backlash("Y")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)

        # 手動點動
        sec("(3) Manual Jog")
        jrow = tk.Frame(side, bg="#16213e"); jrow.pack(fill=tk.X)
        tk.Label(jrow, text="Step", font=fs, fg="#9fb3c8",
                 bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(jrow, textvariable=self._step_var, width=6,
                 font=f).pack(side=tk.LEFT, padx=4)
        # 方向盤:畫面方向(IJKL=上左下右),按鈕直接送對應馬達指令
        pad = tk.Frame(side, bg="#16213e"); pad.pack(pady=2)
        def jbtn(key, arrow, mxy, r, c):
            mx, my = mxy
            tk.Button(pad, text=f"{arrow} {key}", bg="#2c3e60", fg="white", font=fb,
                      width=5, relief=tk.FLAT, activebackground="#3d5380",
                      command=lambda: self._jog(mx, my)).grid(row=r, column=c, padx=2, pady=2)
        jbtn(*JOG_DIRS["up"][0:2],    JOG_DIRS["up"][2],    0, 1)
        jbtn(*JOG_DIRS["left"][0:2],  JOG_DIRS["left"][2],  1, 0)
        jbtn(*JOG_DIRS["down"][0:2],  JOG_DIRS["down"][2],  1, 1)
        jbtn(*JOG_DIRS["right"][0:2], JOG_DIRS["right"][2], 1, 2)
        # 鍵盤 i/j/k/l 綁定(打字到輸入框時不觸發)
        for d in JOG_DIRS.values():
            mx, my = d[2]
            self.root.bind(f"<KeyPress-{d[0].lower()}>",
                           lambda e, mx=mx, my=my: self._jog_key(mx, my))
        self._lbl_acc.pack(fill=tk.X, pady=(2, 0))

        # 持續比對:即時顯示三個 die 模板分數,輔助判斷有沒有對準
        self._btn_live.pack(fill=tk.X, pady=2)

        # 重複性測試:用相機量「來回 L4」每次偏多少 -> 判斷固定偏 or 掉步
        rrow = tk.Frame(side, bg="#16213e"); rrow.pack(fill=tk.X, pady=(4, 0))
        tk.Label(rrow, text="Cycles", font=fs, fg="#9fb3c8",
                 bg="#16213e").pack(side=tk.LEFT)
        tk.Entry(rrow, textvariable=self._rep_var, width=5,
                 font=f).pack(side=tk.LEFT, padx=4)
        self._btn_rep = btn("Repeatability test (press at L4)", "#c0392b", self._repeat_test)
        self._btn_rep.pack(fill=tk.X, pady=2)

        # 對位記錄流程(半自動:走估計->你微調->記錄真實步數)
        sec("(4) Align Recording")
        tk.Label(side,
                 text="(1) Align L4 to crosshair -> set origin\n"
                      "(2) Go to L5 estimate -> fine-tune -> record\n"
                      "(3) Back to L4 -> go to K4 estimate -> tune -> record",
                 font=fs, fg="#9fb3c8", bg="#16213e",
                 justify=tk.LEFT).pack(anchor=tk.W)
        self._btn_origin = btn("(1) Set here = L4 origin", "#16a085", self._set_origin)
        self._btn_origin.pack(fill=tk.X, pady=2)
        self._btn_goa = btn("(2) Go to L5 estimate", "#e67e22", self._goto_l5)
        self._btn_goa.pack(fill=tk.X, pady=2)
        self._btn_reca = btn("[OK] Record vec_a (here = L5)", "#27ae60", self._record_a)
        self._btn_reca.pack(fill=tk.X, pady=2)
        self._btn_back = btn("(3) Back to L4 origin", "#7f8c8d", self._back_to_l4)
        self._btn_back.pack(fill=tk.X, pady=2)
        self._btn_gob = btn("(4) Go to K4 estimate", "#e67e22", self._goto_k4)
        self._btn_gob.pack(fill=tk.X, pady=2)
        self._btn_recb = btn("[OK] Record vec_b (here = K4)", "#27ae60", self._record_b)
        self._btn_recb.pack(fill=tk.X, pady=2)

        # 結果
        sec("(5) Result")
        self._lbl_result.pack(fill=tk.X)
        self._lbl_testresult.config(text="Test result: not tested yet\n(press Repeatability test above)")
        self._lbl_testresult.pack(fill=tk.X, pady=(4, 0))

        # 存檔
        self._btn_save = btn("Save session JSON", "#555577", self._save)
        self._btn_save.pack(fill=tk.X, pady=6)
        self._btn_save.config(state=tk.DISABLED)

    # ── 相機 ──────────────────────────────────────────────────────────────────
    def _toggle_cam(self):
        if self.cam.running:
            self.cam.stop()
            self._btn_cam.config(text="Connect camera", bg="#27ae60")
            return
        if not self._cams:
            messagebox.showerror("Camera", "No camera found"); return
        src = self._cams[max(0, self._cam_cb.current())][0]
        self._cam_src = src
        if self.cam.start(src):
            self._btn_cam.config(text="Disconnect camera", bg="#c0392b")
            self._logln(f"Camera connected: {src}")
        else:
            messagebox.showerror("Camera", "Failed to open")

    def _on_frame(self, frame, stats):
        self._latest_raw = frame
        self._last_frame_t = time.time()
        try:
            if self._frame_q.full(): self._frame_q.get_nowait()
            self._frame_q.put_nowait(frame)
        except: pass

    def _poll_render(self):
        latest = None
        try:
            while True: latest = self._frame_q.get_nowait()
        except queue.Empty: pass
        if latest is not None and self.canvas is not None:
            self._draw(latest)          # embed/sidebar 無畫布則跳過
        if self._embed:
            self._update_align_status()
        self._reschedule(33, self._poll_render)

    def _snapshot_btn(self, btn: str):
        host = getattr(self, "_host_app", None)
        if host is not None and hasattr(host, "snapshot_view_state"):
            try:
                host.snapshot_view_state(btn)
            except Exception:
                pass

    def _deskew_view_ctx(self):
        """embed: 依主視窗 deskew 預覽(3b)建立 view 座標系；僅供顯示/量測。"""
        host = getattr(self, "_host_app", None)
        if host is None:
            return None
        if not getattr(host, "_show_deskew", False):
            return None
        ang = getattr(getattr(host, "_deskew", None), "peek_angle", lambda: None)()
        if ang is None:
            ang = getattr(getattr(host, "_deskew", None), "locked_angle", None)
        if ang is None:
            return None
        frame = self._aligner_frame_fn()
        if frame is None:
            return None
        crop_yellow = True
        return deskew_view_context(frame, ang, crop_yellow=crop_yellow)

    def _geom_overlay_offset(self, ov):
        """幾何偏移；置中(4)一律全畫面，其餘依 3b 預覽座標。"""
        parts = _unpack_overlay(ov)
        if parts is None:
            return 0.0, 0.0, None
        dx_px, dy_px, score, label, bbox, sub, rot = parts
        if bbox is None:
            return float(dx_px), float(dy_px), parts
        frame = self._latest_raw
        if frame is None and self._ext_get_frame is not None:
            frame = self._ext_get_frame()
        if frame is None:
            return float(dx_px), float(dy_px), parts
        use_view = not (self._centering_busy or CENTER_STATUS.get("active"))
        ctx = self._deskew_view_ctx() if use_view else None
        gdx, gdy = geom_offset_in_view(bbox, frame, ctx)
        return gdx, gdy, parts

    def _stop_centerline_live(self):
        self._centerline_live_active = False
        job = getattr(self, "_centerline_live_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._centerline_live_job = None

    def _start_centerline_live(self):
        self._stop_centerline_live()
        self._centerline_live_active = True
        ms = int(SETTINGS.get("centerline_live_ms", 800))
        self._centerline_live_job = self.root.after(ms, self._centerline_live_tick)

    def _centerline_live_tick(self):
        if not getattr(self, "_centerline_live_active", False):
            return
        if self._det_state != "running":
            self._stop_centerline_live()
            return
        max_off = float(SETTINGS.get("centerline_live_max_off_px", 60.0))
        if self._match_overlay is not None:
            gdx, gdy, _ = self._geom_overlay_offset(self._match_overlay)
            if abs(gdx) > max_off or abs(gdy) > max_off:
                self._stop_centerline_live()
                self._logln("[centerline] live stopped — anchor off-center")
                return
        threading.Thread(target=self._centerline_live_worker, daemon=True).start()
        ms = int(SETTINGS.get("centerline_live_ms", 800))
        self._centerline_live_job = self.root.after(ms, self._centerline_live_tick)

    def _centerline_live_worker(self):
        try:
            self._run_centerline_measure(live=True)
        except Exception as e:
            self._logln(f"[centerline] live err: {e}")

    def _run_centerline_measure(self, live=False):
        import time as _time
        if not live:
            if self._centering_busy:
                messagebox.showwarning(
                    "Centerline", "Center is still running — wait for step 4 to finish.")
                _det_log("MEASURE blocked: center busy")
                return
            centered = (
                self._flow_done.get(4)
                or CENTER_STATUS.get("ok")
                or _time.time() < float(CENTER_STATUS.get("done_until", 0.0))
            )
            if not centered:
                messagebox.showwarning(
                    "Centerline",
                    "Run step 4 (Center) first and wait until platform is centered.")
                _det_log("MEASURE blocked: center not done")
                return
        frame = self._aligner_frame_fn()
        if frame is None:
            if not live:
                messagebox.showwarning("Centerline", "No camera frame")
            _det_log("MEASURE no frame")
            return
        if not self._live_match and self._match_overlay is None:
            if not live:
                messagebox.showwarning("Centerline", "Start detection (step 2) first.")
            _det_log("MEASURE detection not running")
            return
        aln = self._live_aligner()
        anchor = None
        anchor_label = None
        lk = getattr(aln, "_last_centered_anchor", None)
        if lk and _time.time() < float(lk.get("until", 0.0)) and lk.get("bbox"):
            anchor = lk["bbox"]
            anchor_label = lk.get("label")
            _det_log(f"MEASURE anchor from step-4 lock {anchor_label} {anchor}")
        if anchor is None:
            ov = self._match_overlay
            if ov is not None:
                parts = _unpack_overlay(ov)
                if parts and parts[4] is not None:
                    anchor = parts[4]
                    anchor_label = parts[3]
        if anchor is None and not live:
            messagebox.showwarning(
                "Centerline", "No centered anchor — run step 4 (Center) first.")
            _det_log("MEASURE blocked: no anchor")
            return
        dsk = self._deskew_view_ctx()
        lock_mode = bool(getattr(aln, "_center_lock_mode", False))
        if anchor is not None:
            aln.begin_center_lock(
                frame, overlay_bbox=anchor, overlay_label=anchor_label)
            aln._center_lock_mode = True
        try:
            aln._onnx_match(frame)
        except Exception:
            pass
        finally:
            aln._center_lock_mode = lock_mode
            if not lock_mode:
                aln.clear_center_lock()
        _det_log(f"MEASURE start frame={frame.shape[1]}x{frame.shape[0]} "
                 f"boxes={len(getattr(aln, '_last_boxes_roi', []) or [])} live={live} "
                 f"coord={'deskew' if dsk else 'full'} anchor={'lock' if lk else 'overlay'}")
        offsets, img = aln.measure_centerlines_on_frame(
            frame, anchor_bbox=anchor, deskew_ctx=dsk)
        if not live:
            self.mark_workflow_step(5, done=True)
        if offsets is None:
            msg = str(img)
            if self._lbl_centerline is not None:
                self._lbl_centerline.config(text=f"Centerline: {msg}", fg="#e74c3c")
            _det_log(f"MEASURE failed: {msg}")
            return
        if offsets.get("error"):
            if self._lbl_centerline is not None:
                self._lbl_centerline.config(
                    text=f"Centerline err: {offsets['error']}", fg="#e74c3c")
            self._logln(f"[centerline] {offsets['error']}")
            _det_log(f"MEASURE err: {offsets['error']}")
            return
        xerr = offsets.get("x_axis_error_px")
        yerr = offsets.get("y_axis_error_px")
        txt = (f"Centerline  X err={xerr:.2f}px  Y err={yerr:.2f}px"
               if xerr is not None and yerr is not None
               else f"Centerline  X={xerr}  Y={yerr}  regions={offsets.get('regions')}")
        if self._lbl_centerline is not None:
            self._lbl_centerline.config(text=txt, fg="#2ecc71")
        if not live:
            self._logln(f"[centerline] {txt}")
        _det_log(f"MEASURE OK {txt}")
        if img is not None:
            host = getattr(self, "_host_app", None)
            if host is not None:
                import time as _time
                host._measure_overlay = img
                host._measure_overlay_until = _time.time() + (
                    2.0 if live else 12.0)
                host._measure_overlay_size = (img.shape[1], img.shape[0])
                if not live:
                    host.status_var.set("* Measure overlay (12s) — centerlines on preview")
                if hasattr(host, "_force_canvas_refresh"):
                    host._force_canvas_refresh()
            if not live:
                try:
                    outp = os.path.join(OUTPUT_DIR,
                        f"centerline_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                    cv2.imwrite(outp, img)
                    self._logln(f"[centerline] saved {outp}")
                except Exception as e:
                    self._logln(f"[centerline] save failed: {e}")

    def _update_align_status(self):
        """embed: running 時在 step 2 下方顯示追蹤摘要(ASCII,避免亂碼)。"""
        try:
            if not self._embed:
                return
            lbl = getattr(self, "_lbl_det_track", None)
            if lbl is None:
                return
            if self._det_state != "running":
                lbl.config(text="")
                return
            ov = self._match_overlay
            if ov is None:
                lbl.config(text="Searching...", fg="#e0c060")
                return
            gdx, gdy, parts = self._geom_overlay_offset(ov)
            if parts is None:
                lbl.config(text="Searching...", fg="#e0c060")
                return
            _dx, _dy, score, label, _bbox, _sub, _rot = parts
            ok = score >= float(SETTINGS.get("yolo_conf", 0.25))
            name = str(label).split(":", 1)[-1].split("[", 1)[0]
            txt = f"{name} {score:.2f}  dx={gdx:+.0f} dy={gdy:+.0f}"
            clip_m = re.search(r"\[clip-[A-Z]+\]", str(label))
            if clip_m:
                txt += f"  {clip_m.group()}"
            lbl.config(text=txt, fg="#2ecc71" if ok else "#e67e22")
        except Exception:
            pass

    def _draw(self, frame):
        if getattr(self, "canvas", None) is None:   # embed/sidebar:無重複相機畫面
            return
        try:
            fh, fw = frame.shape[:2]
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw < 4 or ch < 4: return
            scale = min(cw / fw, ch / fh)
            tw, th = max(1, int(fw * scale)), max(1, int(fh * scale))
            disp = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            cx, cy = tw // 2, th // 2
            # 十字
            cv2.line(disp, (cx-20, cy), (cx+20, cy), (0,220,255), 1)
            cv2.line(disp, (cx, cy-20), (cx, cy+20), (0,220,255), 1)
            cv2.circle(disp, (cx, cy), 6, (0,220,255), 1)
            # 模板匹配框(對位執行中)
            ov = self._match_overlay
            if ov is not None:
                dx_px, dy_px, score, label, bbox, sub_boxes, rot = _unpack_overlay(ov)
                ok = score >= MATCH_THRESH
                col = (0, 255, 100) if ok else (0, 80, 200)
                show_subs = False
                if bbox is not None:
                    bcx = (bbox[0] + bbox[2]) * 0.5
                    bcy = (bbox[1] + bbox[3]) * 0.5
                    gdx = bcx - fw / 2.0
                    gdy = bcy - fh / 2.0
                    import time as _t
                    from wafer_align import CENTER_STATUS, anchor_centered_for_sub_overlay
                    _center_ok = (
                        CENTER_STATUS.get("ok")
                        or _t.time() < float(CENTER_STATUS.get("done_until", 0.0))
                    )
                    show_subs = bool(sub_boxes) and (
                        _center_ok
                        or anchor_centered_for_sub_overlay(gdx, gdy, label, tol_px=45.0)
                    )
                if bbox is not None:
                    bx1 = int(bbox[0] * scale); by1 = int(bbox[1] * scale)
                    bx2 = int(bbox[2] * scale); by2 = int(bbox[3] * scale)
                    cv2.rectangle(disp, (bx1, by1), (bx2, by2), col, 2)
                    cv2.putText(disp, f"{_display_label(label)} {score:.2f}",
                                (max(0, bx1), max(12, by1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                    for sx1, sy1, sx2, sy2, sl, scf in (sub_boxes or ()):
                        if not show_subs:
                            continue
                        if _MC is not None and sl not in _MC.OVERLAY_CLASSES:
                            continue
                        cv2.rectangle(disp,
                                      (int(sx1 * scale), int(sy1 * scale)),
                                      (int(sx2 * scale), int(sy2 * scale)),
                                      (255, 200, 0), 1)
                else:
                    sx = int(dx_px * scale); sy = int(dy_px * scale)
                    half = int(TEMPLATE_HALF * scale)
                    x1, y1 = cx + sx - half, cy + sy - half
                    x2, y2 = cx + sx + half, cy + sy + half
                    cv2.rectangle(disp, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(disp, f"{label} {score:.2f}",
                                (max(0, x1), max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
            # 解析度
            cv2.putText(disp, f"{fw}x{fh}", (6,16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,255), 1, cv2.LINE_AA)
            # 自動置中狀態橫幅(進行中/已完成)
            draw_center_status_banner(disp)
            rgb   = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            if self._img_id is None:
                self._img_id = self.canvas.create_image(cw//2, ch//2,
                                                         anchor=tk.CENTER, image=photo)
            else:
                self.canvas.coords(self._img_id, cw//2, ch//2)
                self.canvas.itemconfig(self._img_id, image=photo)
            self.canvas.image = photo
        except Exception:
            pass

    def _watchdog(self):
        try:
            if (self.cam.running and self._cam_src and self._last_frame_t > 0
                    and time.time() - self._last_frame_t > 3.0 and not self._busy):
                self._logln("[!] Frame stalled, reconnecting camera…")
                self.cam.stop()
                if self.cam.start(self._cam_src):
                    self._last_frame_t = time.time()
        finally:
            self._reschedule(1500, self._watchdog)

    def _aligner_frame_fn(self):
        """embed / 獨立模式統一取畫面; embed 優先 host 即時幀。"""
        if self._embed and self._ext_get_frame is not None:
            try:
                f = self._ext_get_frame()
                if f is not None:
                    return f
            except Exception:
                pass
        if self._latest_raw is not None:
            return self._latest_raw
        if self._ext_get_frame is not None:
            try:
                return self._ext_get_frame()
            except Exception:
                return None
        if self.cam.running:
            return self.cam.current_frame
        return None

    def _sync_aligner_bindings(self):
        """確保 Aligner 綁定最新 jig 與畫面來源(embed 模式關鍵)。"""
        fn = self._aligner_frame_fn
        if self._aligner is None:
            return
        self._aligner.jig = self.jig
        self._aligner._get_fn = fn

    # ── 持續比對(顯示分數)──────────────────────────────────────────────────────
    def _live_aligner(self):
        """取得(必要時建立)一個能跑 Live match 偵測的 Aligner。"""
        if self._aligner is None:
            self._aligner = Aligner(self.jig, self._aligner_frame_fn,
                                    self._calib or {}, self._templates or {},
                                    log=self._logasync)
        else:
            self._sync_aligner_bindings()
        return self._aligner

    # ── RF-DETR embed 面板:載入 / 開始 / 停止 / 卸載 ─────────────────────────────
    def _set_det_state(self, state, error=None):
        self._det_state = state
        if error is not None:
            self._det_error = error
        if self._embed and self._lbl_rfdetr_status is not None:
            status_map = {
                "idle":    ("not loaded", "#9fb3c8"),
                "loading": ("loading...", "#e0c060"),
                "ready":   ("loaded (idle)", "#f39c12"),
                "running": ("detecting", "#2ecc71"),
                "failed":  ("load failed", "#e74c3c"),
            }
            txt, col = status_map.get(state, (state, "#9fb3c8"))
            self._lbl_rfdetr_status.config(text=txt, fg=col)
        self._refresh_det_buttons()
        if self._embed:
            self._update_align_status()
            self._update_det_health()
            self._update_model_info_label()
            if state == "ready":
                self._maybe_auto_start_detection()

    def _update_model_info_label(self):
        if not self._embed or self._lbl_model_info is not None:
            return

    def _update_det_health(self):
        """embed: 單行 EP / infer / hit 摘要(step 2 下方)。"""
        lbl = getattr(self, "_lbl_det_health", None)
        if not self._embed or lbl is None:
            return
        info = self._det_model_info or {}
        prov = self._det_active_provider or info.get("provider") or "?"
        p = str(prov)
        if "CUDA" in p:
            ep = "CUDA"
        elif "Tensorrt" in p or "TensorRT" in p:
            ep = "TRT"
        elif "CPU" in p:
            ep = "CPU"
        else:
            ep = p.split("ExecutionProvider")[0][:6] or "?"
        infer_ms = self._det_last_infer_ms or info.get("infer_ms")
        parts = []
        if infer_ms:
            parts.append(f"{ep} {float(infer_ms):.0f}ms")
        elif info.get("load_ms") is not None and self._det_state in ("ready", "running"):
            parts.append(f"{ep} ok")
        if self._det_state == "running":
            parts.append(f"hit {self._det_hit_count}")
        elif self._det_state == "ready":
            parts.append("ready")
        if self._det_state == "failed" and self._det_error:
            parts.append(str(self._det_error)[:40])
        lbl.config(text=" · ".join(parts) if parts else "", fg="#7f8c9b")

    def _refresh_det_buttons(self):
        if not self._embed:
            return
        st = self._det_state
        same_mode = (self._loaded_mode_key is not None
                     and self._loaded_mode_key == self._rfdetr_mode)

        def _en(btn, on):
            if btn is not None:
                btn.config(state=tk.NORMAL if on else tk.DISABLED)

        _en(self._btn_load_rfdetr,
            st != "loading" and not (same_mode and st in ("ready", "running")))
        _en(self._btn_start_detect, st == "ready")
        _en(self._btn_stop_detect, st == "running")
        _en(self._btn_unload_rfdetr, st in ("ready", "failed", "running"))

    def _run_verify_load(self, det=None, reason="manual load"):
        if self._det_load_busy:
            return
        if det is None:
            det = self._det_backend or SETTINGS.get("detector", "rfdetr_onnx")
        self._det_load_busy = True
        self._det_backend = det
        SETTINGS["detector"] = det
        if self._var_detector is not None:
            try:
                self._var_detector.set(det)
            except Exception:
                pass
        self._set_det_state("loading")

        def work():
            try:
                frame = None
                if self._ext_get_frame is not None:
                    frame = self._ext_get_frame()
                result = verify_rfdetr(det, frame, skip_infer=_skip_infer_on_load())
                self._post(lambda: self._on_verify_result(result, reason))
            except Exception as e:
                self._post(lambda: self._on_verify_result({"ok": False, "error": str(e)}, reason))
            finally:
                self._det_load_busy = False

        threading.Thread(target=work, daemon=True).start()

    def _on_verify_result(self, result, reason=""):
        self._det_model_info = result
        if result.get("ok"):
            self._det_error = None
            self._loaded_mode_key = self._rfdetr_mode
            self._det_active_provider = result.get("provider") or ""
            self._set_det_state("ready")
            _det_log(f"LOAD OK reason={reason} {format_model_info(result, compact=True)}")
            self._logln(f"[RF-DETR] {reason} OK")
            self._logln(format_model_info(result, compact=True).replace("\n", " | "))
            self._logln(
                f"  timing: load {result.get('load_ms', 0):.0f}ms, "
                f"infer {result.get('infer_ms', 0):.0f}ms")
            if self._embed and self._cam_ready():
                self.root.after(250, self._probe_live_frame_once)
            # 模型就緒後可選自動開啟即時追蹤(預設開; v6 可設 auto_start_detection=False)
            if (self._embed and self._det_state == "ready"
                    and SETTINGS.get("auto_start_detection", True)):
                self.root.after(300, self._auto_start_detection)
        else:
            err = result.get("error") or "unknown error"
            self._det_error = err
            self._set_det_state("failed", err)
            _det_log(f"LOAD FAILED reason={reason} err={err}")
            self._logln(f"[RF-DETR] {reason} FAILED: {err}")
            if self._embed and self._lbl_det_health is not None:
                hint = err
                if "onnxruntime" in err.lower():
                    hint += " | use: conda activate rfdetrv41121 or ./run_cv5.sh"
                self._lbl_det_health.config(text=f"LOAD FAILED: {hint[:120]}", fg="#e74c3c")
        host = getattr(self, "_host_app", None)
        if host is not None and hasattr(host, "on_model_ready"):
            ok = bool(result.get("ok"))
            self.root.after(0, lambda o=ok: host.on_model_ready(o))
        self._update_model_info_label()

    def _mode_key_from_label(self, label):
        for k, spec in RFDETR_MODES.items():
            if spec["label"] == label:
                return k
        return "v6"

    def _on_rfdetr_mode_select(self, _event=None):
        """下拉選單切換 v6 / v6.1 / v6.2。"""
        label = self._var_rfdetr_mode.get() if self._var_rfdetr_mode else ""
        new_key = self._mode_key_from_label(label)
        if (new_key == self._rfdetr_mode
                and self._loaded_mode_key == new_key
                and self._det_state in ("ready", "running", "loading")):
            return
        self._rfdetr_mode = new_key
        spec = apply_rfdetr_mode(self._rfdetr_mode)
        self._det_backend = spec["detector"]
        SETTINGS["detector"] = self._det_backend
        if self._det_state in ("ready", "running", "failed"):
            if self._det_state == "running":
                self._stop_detection_btn()
            unload_rfdetr(self._det_backend)
            self._aligner = None
            self._det_model_info = None
            self._loaded_mode_key = None
            self._set_det_state("idle")
        self._logln(f"[RF-DETR] Mode -> {spec['label']} (auto-loading...)")
        self.root.after(80, lambda: self._run_verify_load(
            self._det_backend, f"mode {self._rfdetr_mode}"))

    def _maybe_auto_start_detection(self):
        """Camera + model both ready -> auto Start (v6 embed workflow)."""
        if self._det_state != "ready" or self._live_match:
            return
        if not SETTINGS.get("auto_start_detection", True):
            return
        if not self._cam_ready():
            self.root.after(500, self._maybe_auto_start_detection)
            return
        self._start_detection_btn(silent=True)

    def _probe_live_frame_once(self):
        """One live-frame inference sanity check (warn if no anchor on real scene)."""
        if self._det_state not in ("ready", "running"):
            return
        try:
            aln = self._live_aligner()
            t0 = time.time()
            ov = aln._best_match(None, det=self._det_backend)
            self._det_last_infer_ms = (time.time() - t0) * 1000.0
            lbl = getattr(self, "_lbl_det_track", None)
            if ov is None:
                if lbl is not None:
                    lbl.config(
                        text="Live probe: no anchor (check focus/ROI or press 2 Start)",
                        fg="#e67e22")
                _det_log("LIVE_PROBE no_hit")
            else:
                parts = _unpack_overlay(ov)
                if parts and lbl is not None:
                    dx, dy, sc, name = parts[0], parts[1], parts[2], parts[3]
                    lbl.config(
                        text=f"Live probe OK: {str(name).split(':')[-1][:12]} {sc:.2f}",
                        fg="#2ecc71")
                _det_log(f"LIVE_PROBE hit conf={parts[2]:.3f}" if parts else "LIVE_PROBE hit")
        except Exception as e:
            _det_log(f"LIVE_PROBE error: {e}")
        finally:
            self._update_det_health()

    def _auto_start_detection(self):
        """模型載入成功 + 相機就緒 → 自動開始追蹤。"""
        if self._det_state != "ready" or self._live_match:
            return
        if not self._cam_ready():
            self._logln("[RF-DETR] Auto-start waiting for camera...")
            self.root.after(500, self._auto_start_detection)
            return
        self._start_detection_btn(silent=True)
        self._logln("[RF-DETR] Auto-started live detection (tracking on main preview).")

    def _load_rfdetr_btn(self):
        """載入並驗證 RF-DETR,不開始推論。"""
        if self._det_state == "running":
            self._stop_detection_btn()
        apply_rfdetr_mode(self._rfdetr_mode)
        _ONNX_CACHE.clear()
        _RFDETR_CACHE.clear()
        if self._var_rfdetr_mode is not None:
            self._var_rfdetr_mode.set(RFDETR_MODES[self._rfdetr_mode]["label"])
        self._det_backend = SETTINGS.get("detector", "rfdetr_onnx")
        self._snapshot_btn("2a_load")
        self._run_verify_load(self._det_backend, "manual load")

    def _flow_status_text(self) -> str:
        done = [WORKFLOW_STEPS[i - 1] for i in range(1, len(WORKFLOW_STEPS) + 1)
                if self._flow_done.get(i)]
        nxt = self._flow_active
        cur = WORKFLOW_STEPS[nxt - 1] if 1 <= nxt <= len(WORKFLOW_STEPS) else "—"
        lines = [f"Active: {cur}"]
        if done:
            lines.append("Done: " + ", ".join(s.split(".", 1)[0] + "." for s in done))
        return "\n".join(lines)

    def mark_workflow_step(self, step: int, *, done: bool = False, active: bool = False):
        """Update workflow indicator (step 1–5)."""
        if done:
            self._flow_done[step] = True
        if active:
            self._flow_active = step
        elif done and step < len(WORKFLOW_STEPS):
            self._flow_active = step + 1
        if self._lbl_flow_status is not None:
            try:
                self._lbl_flow_status.config(text=self._flow_status_text())
            except Exception:
                pass

    def _refresh_flow_status(self):
        if not self._embed:
            return
        if self._det_state == "running" and self._match_overlay is not None:
            self.mark_workflow_step(2, done=True)
            if self._flow_active < 4:
                self.mark_workflow_step(4, active=True)
        if self._lbl_flow_status is not None:
            try:
                self._lbl_flow_status.config(text=self._flow_status_text())
            except Exception:
                pass

    def _center_platform_once(self):
        """Full-auto center from detection overlay (bbox center drives motors)."""
        if self._centering_busy:
            self._logln("[center] already running — wait for current pass")
            if self._lbl_flow_status is not None:
                self._lbl_flow_status.config(text="Center: busy…")
            return
        if not self._ensure_center_ready():
            return
        self._stop_centerline_live()
        if self._match_overlay is None and not self._cam_ready():
            messagebox.showwarning("Center", "No detection — run step 2 (Start detection) first.")
            return
        parts = _unpack_overlay(self._match_overlay) if self._match_overlay else None
        if parts is not None:
            _dx, _dy, score, _label, bbox, _sub, _rot = parts
            if score < float(SETTINGS.get("yolo_conf", 0.25)):
                messagebox.showwarning(
                    "Center", f"Low confidence ({score:.2f}) — wait for a stable detection.")
                return
            if bbox is not None:
                area = Aligner.bbox_area(bbox)
                min_a = Aligner._center_min_lock_area()
                if area < min_a:
                    self._logln(
                        f"[center] rejected: nmos area={area:.0f} < {min_a:.0f} "
                        f"(wait for full-size detection)")
                    _det_log(f"CENTER reject btn area={area:.0f} min={min_a:.0f}")
                    messagebox.showwarning(
                        "Center",
                        f"nmos 框太小（{area:.0f} px² < {min_a:.0f}）\n"
                        "請等步驟 2 出現完整、穩定的綠框後再按 Center。")
                    return
        aln = self._aligner
        self.mark_workflow_step(4, active=True)
        self._centering_busy = True
        self._logln("[center] starting auto center…")
        self._snapshot_btn("4_center_start")
        _det_log(f"CENTER btn pressed jig={'OK' if self.jig else 'NONE'} "
                 f"mc={'OK' if self.mc else 'NONE'} overlay={'yes' if self._match_overlay else 'no'}")
        if self._lbl_flow_status is not None:
            self._lbl_flow_status.config(text="Center: moving…", fg="#f39c12")
        host = self._host_app
        if host is not None and getattr(host, "status_var", None) is not None:
            try:
                host.status_var.set("* Center platform: running…")
            except Exception:
                pass

        def _run():
            try:
                ok = aln.auto_center_platform(
                    overlay_getter=None,
                    frame_getter=self._aligner_frame_fn,
                    initial_overlay=self._match_overlay,
                    deskew_ctx_getter=None,
                )
                if ok:
                    self.mark_workflow_step(4, done=True)
                    self._logln("[center] auto center complete")
                    self._post(lambda: self._lbl_flow_status and
                               self._lbl_flow_status.config(
                                   text="Center: done", fg="#2ecc71"))
                    self._post(lambda: self._snapshot_btn("4_center_done"))
                else:
                    self._logln("[center] auto center finished (may need another pass)")
                    self._post(self._refresh_flow_status)
            except Exception as e:
                self._logln(f"[center] failed: {e}")
                self._post(lambda: messagebox.showerror("Center", str(e)))
            finally:
                self._centering_busy = False
                if host is not None and getattr(host, "status_var", None) is not None:
                    self._post(lambda: host.status_var.set(
                        "* Center platform: finished"))

        threading.Thread(target=_run, daemon=True).start()

    def _measure_centerlines_btn(self):
        """步驟: AF 完成 → deskew 鎖定 → 閉環置中後,量測框內六類線中線偏移。"""
        try:
            self._run_centerline_measure(live=False)
            self._snapshot_btn("5_measure")
        except Exception as e:
            _det_log(f"MEASURE exception: {e}")
            messagebox.showerror("Centerline", str(e))

    def _start_detection_btn(self, *, silent=False):
        """Start live detection (boxes on main preview)."""
        if self._det_state == "loading":
            if not silent:
                messagebox.showinfo("Detection", "Model is loading, please wait…")
            return
        if self._det_state == "idle":
            if not silent:
                messagebox.showinfo(
                    "Detection",
                    "Model not loaded yet.\nPress '2a Load' or wait for auto-load.")
            self._load_rfdetr_btn()
            return
        if self._det_state == "failed":
            if not silent:
                err = self._det_error or "unknown"
                messagebox.showwarning(
                    "Detection", f"Load failed:\n{err}\n\nRetrying load…")
            self._load_rfdetr_btn()
            return
        if self._det_state != "ready":
            return
        if not self._cam_ready():
            if silent:
                self.root.after(500, lambda: self._auto_start_detection())
                return
            messagebox.showwarning(
                "Camera", "Connect the camera in the CV4 main window first.")
            return
        self.mark_workflow_step(2, active=True)
        SETTINGS["detector"] = self._det_backend
        self._live_aligner()
        self._live_match = True
        self._det_hit_count = 0
        self._det_miss_count = 0
        self._set_det_state("running")
        _det_log(f"START detection backend={self._det_backend} onnx={SETTINGS.get('onnx_path')}")
        try:
            from align.detection.model_client import use_model_daemon, daemon_available
            if use_model_daemon() and daemon_available():
                _det_log("START using model daemon")
        except Exception:
            pass
        try:
            from align.logging import log_session_start
            log_session_start(extra="detection session (log continues)")
        except Exception:
            pass
        self._logln(f"Live detection started ({self._det_backend}).")
        self._snapshot_btn("2_start")

    def _stop_detection_btn(self):
        """停止推論迴圈,模型仍留在 GPU。"""
        if self._det_state != "running":
            return
        self._stop_centerline_live()
        self._live_match = False
        self._match_overlay = None
        if self._aligner is not None:
            self._aligner._anchor_tracker.reset()
        self._set_det_state("ready")
        self._logln("Inference stopped (model still loaded).")
        self._snapshot_btn("2_stop")

    def _unload_rfdetr_btn(self):
        """卸載模型,釋放 GPU 記憶體。"""
        if self._det_state == "running":
            self._live_match = False
            self._match_overlay = None
        unload_rfdetr(self._det_backend)
        self._aligner = None
        self._det_error = None
        self._det_model_info = None
        self._loaded_mode_key = None
        self._set_det_state("idle")
        self._logln(f"Model unloaded ({self._det_backend}).")
        self._snapshot_btn("2_unload")

    def _toggle_live(self):
        if self._live_match:
            self._live_match = False
            self._match_overlay = None
            if self._btn_live is not None:
                self._btn_live.config(text="Live match (show score)", bg="#8e44ad")
            return
        det = SETTINGS.get("detector")
        if det in ("yolo", "rfdetr", "rfdetr_onnx"):
            # 偵測模式:直接做物件辨識,不需要參考截圖(template)。
            self._live_aligner()
            self._live_match = True
            if self._btn_live is not None:
                self._btn_live.config(text="Stop match", bg="#c0392b")
            self._logln(f"Live matching with detector='{det}': detecting largest target, "
                        "showing center offset / area / ratio. No reference template needed.")
            return
        # template 模式才需要參考截圖
        if self._templates is None:
            try:
                self._templates = load_templates()
                self._logln("Templates loaded [OK]")
            except Exception as e:
                messagebox.showerror("Templates", str(e)); return
        self._live_match = True
        if self._btn_live is not None:
            self._btn_live.config(text="Stop match", bg="#c0392b")
        self._logln("Live matching: green box = score OK, red = low. Watch the score while tuning.")

    def _poll_livematch(self):
        try:
            if self._live_match and self._latest_raw is not None and not self._busy:
                det = self._det_backend or SETTINGS.get("detector")
                if det in ("yolo", "rfdetr", "rfdetr_onnx"):
                    # ★ 偵測模式:RF-DETR/ONNX/YOLO 的「前向推論」(尤其第一次載入模型)
                    #   要好幾秒。絕對不能在 Tk 主執行緒(這個 after 回呼)裡跑,
                    #   否則整個 UI 會凍住 = 使用者按 Start match 後「當機」。
                    #   改成丟到背景執行緒跑,主執行緒只負責讀最新結果。
                    if not self._lm_busy:
                        self._lm_busy = True
                        threading.Thread(target=self._livematch_worker,
                                         args=(det,), daemon=True).start()
                else:
                    g = _gray(self._latest_raw)
                    best = None
                    for label, templ in (self._templates or {}).items():
                        dx, dy, sc = find_template(g, templ)
                        if best is None or sc > best[2]:
                            best = (dx, dy, sc, label)
                    self._match_overlay = best   # 只更新畫面框,不灌 log
        finally:
            self._reschedule(350, self._poll_livematch)

    def _livematch_worker(self, det):
        """Background: run one inference pass, write _match_overlay."""
        try:
            aln = self._live_aligner()
            frame = aln._get_frame()
            _sync_roi_ref_from_frame(frame)
            fh, fw = (frame.shape[:2] if frame is not None else (0, 0))
            det_use = self._det_backend or SETTINGS.get("detector", "rfdetr_onnx")
            SETTINGS["detector"] = det_use
            t0 = time.time()
            ov = aln._best_match(None, det=det_use)
            self._det_last_infer_ms = (time.time() - t0) * 1000.0
            if ov is not None:
                self._match_overlay = ov
            elif not (self._centering_busy or CENTER_STATUS.get("active")):
                self._match_overlay = None
            thr = float(SETTINGS.get("yolo_conf", 0.25))
            crop = _crop_center_roi(frame)[0] if frame is not None else None
            crh, crw = (crop.shape[:2] if crop is not None else (0, 0))
            if ov is None:
                self._det_miss_count += 1
                _det_log(f"NO_HIT backend={det_use} frame={fw}x{fh} roi={crw}x{crh} "
                         f"conf_thr={thr} mode={self._rfdetr_mode}")
            else:
                self._det_hit_count += 1
                parts = _unpack_overlay(ov)
                if parts:
                    dx, dy, sc, lbl, bbox, subs, rot = parts
                    rot_m = rot[2] if rot and len(rot) > 2 else None
                    rot_src = rot[3] if rot and len(rot) > 3 else None
                    anchor = str(lbl).split(":", 1)[-1].split("[", 1)[0]
                    area = 0.0
                    if bbox:
                        area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
                    sub_names = [s[4] for s in (subs or ())]
                    _det_log(f"HIT det={det} frame={fw}x{fh} anchor={anchor} area={area:.0f} "
                             f"conf={sc:.3f} subs={sub_names} "
                             f"zone={_offset_zone_text(dx, dy, crw, crh)} "
                             f"offset=({dx:+.1f},{dy:+.1f})px "
                             f"bbox={bbox} rot={rot[0] if rot else None} "
                             f"method={rot_m} deskew_src={rot_src}")
                    self._post(self._refresh_flow_status)
                    # Deskew test when object found (throttled)
                    if bbox and frame is not None and time.time() - self._deskew_last_ts > 8.0:
                        self._deskew_last_ts = time.time()
                        if SETTINGS.get("deskew_save_snapshots", False):
                            try:
                                import importlib.util
                                _root = os.path.dirname(os.path.abspath(__file__))
                                _mod_path = os.path.join(_root, "scripts", "deskew_compare.py")
                                _spec = importlib.util.spec_from_file_location("deskew_compare", _mod_path)
                                _dc = importlib.util.module_from_spec(_spec)
                                _spec.loader.exec_module(_dc)
                                snap = os.path.join(OUTPUT_DIR,
                                    f"det_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                                cv2.imwrite(snap, frame)
                                bx = ",".join(str(int(v)) for v in bbox)
                                _dc.run_compare(snap, bx)
                                _det_log("DESKEW saved from detection bbox -> _deskew_tests/")
                            except Exception as de:
                                _det_log(f"DESKEW skip: {de}")
        except Exception as e:
            _det_log(f"ERROR inference: {e}")
            self._logasync(f"[LiveMatch] inference failed: {e}")
        finally:
            self._lm_busy = False
            if self._embed:
                self._post(lambda: (self._update_align_status(), self._update_det_health()))

    # ── 重複性測試 ──────────────────────────────────────────────────────────────
    def _repeat_test(self):
        """在 L4 按:來回 L5↔L4 N 次,用相機量每次回 L4 的偏移,判斷固定偏 or 掉步。"""
        if self._busy: return
        if not self._cam_ready() or self.jig is None:
            messagebox.showerror("Not ready",
                "Connect camera and motor first" + (" (connect the camera in the CV4 main window)" if self._embed else "")); return
        if not self._ensure_aligner(): return
        try: rounds = max(2, int(self._rep_var.get()))
        except ValueError: rounds = 5
        est = list(self._aligner.vec_a_est)   # 用 L4->L5 估計向量當來回行程
        self._busy = True
        self._btn_rep.config(state=tk.DISABLED)

        def grab_roi():
            t0 = time.time()
            while time.time() - t0 < 4.0:
                f = self._latest_raw
                if f is not None:
                    return cal._center_roi_gray(f)
                time.sleep(0.05)
            raise RuntimeError("Timed out waiting for frame")

        def work():
            try:
                self._post(lambda: self._logln(
                    f"Repeatability test start: {rounds} cycles (travel={tuple(est)} steps)…"))
                # 把目前定為原點,拍基準
                self._aligner.acc = {"X": 0, "Y": 0}
                self._aligner.last_dir = {"X": 0, "Y": 0}
                time.sleep(0.3)
                ref = grab_roi()
                offs = []
                for i in range(rounds):
                    self._aligner.move_by(*est)            # -> L5
                    time.sleep(0.4)
                    self._aligner.move_to(0, 0)            # -> L4
                    time.sleep(0.4)
                    cur = grab_roi()
                    dx, dy, resp = cal.measure_shift(ref, cur)
                    offs.append((dx, dy))
                    self._post(lambda i=i, dx=dx, dy=dy, resp=resp: self._logln(
                        f"  Cycle {i+1} back-to-L4 offset: dx={dx:+.1f} dy={dy:+.1f} px "
                        f"(≈{dx*15:+.0f},{dy*15:+.0f}µm) conf {resp:.2f}"))
                # 分析
                import statistics as st
                xs = [o[0] for o in offs]; ys = [o[1] for o in offs]
                mx, my = st.mean(xs), st.mean(ys)
                sx = st.pstdev(xs); sy = st.pstdev(ys)
                spread = max(sx, sy)
                meanmag = (mx*mx + my*my) ** 0.5
                if spread < 3.0:
                    if meanmag < 3.0:
                        verdict = ("[OK] Very stable! Offset small and consistent -> open-loop is enough; "
                                   "just back out steps/mm from die size.")
                    else:
                        verdict = (f"[!] Fixed-direction bias (mean {mx:+.1f},{my:+.1f}px, low jitter)"
                                   f" -> backlash/scale issue, fixable in software.")
                else:
                    verdict = (f"[X] Offset jumps around (jitter {spread:.1f}px) -> lost steps; "
                               "open-loop can't fix it, must use camera closed-loop.")
                self._post(lambda: self._logln(
                    f"── Result: mean offset ({mx:+.1f},{my:+.1f})px, "
                    f"jitter σ=({sx:.1f},{sy:.1f})px\n{verdict}"))
                summary = (f"Variant: {SETTINGS.get('variant','custom')}\n"
                           f"Settings: swap={SETTINGS['axis_swap']} flipX={SETTINGS['flip_x']} "
                           f"flipY={SETTINGS['flip_y']} seat={SETTINGS['seat_side']} "
                           f"backlash=({self._aligner.backlash['X']},{self._aligner.backlash['Y']}) "
                           f"closed_loop={SETTINGS['closed_loop']} detector={SETTINGS['detector']}"
                           + (f"({SETTINGS['model_path']})" if SETTINGS['detector']=='yolo' else "") + "\n"
                           f"{rounds} cycles\n"
                           f"Mean offset ({mx:+.1f},{my:+.1f}) px\n"
                           f"Jitter σ ({sx:.1f},{sy:.1f}) px\n{verdict}")
                self._post(lambda: self._lbl_testresult.config(text="Test result:\n" + summary))
                self._post(lambda: messagebox.showinfo("Repeatability Test Result", summary))
            except Exception as e:
                msg = f"[X] Test failed: {e}"; print("[wafer_align]", msg)
                self._post(lambda: self._logln(msg))
            finally:
                self._post(lambda: (setattr(self, "_busy", False),
                                    self._update_acc(),
                                    self._btn_rep.config(state=tk.NORMAL)))
        threading.Thread(target=work, daemon=True).start()

    # ── 馬達 ──────────────────────────────────────────────────────────────────
    def _connect_motor(self):
        try:
            self.mc = cal.build_motor(dry_run=False)
        except Exception as e:
            messagebox.showerror("Motor", f"Connection failed: {e}"); return
        mode = "?"
        try: mode = self.mc.get_control_mode()
        except: pass
        self.jig = cal.MotorJig(self.mc, dry_run=False)
        self.jig.speed_us = cal.SAFE_SPEED_US
        self._lbl_mode.config(
            text=f"Mode: {mode}",
            fg="#2ecc71" if mode == "REMOTE" else "#f1c40f")
        self._logln(f"Motor connected, mode={mode}")

    # ── 全馬達控制 V1~V5（按住式）────────────────────────────────────────────
    def _motor_speed_for(self, axis):
        """讀取調速框的 µs 延時，並依軸別夾下限（V4/V5/V6≥500，其餘≥50）。"""
        try:
            if self._var_motor_speed is not None:
                val = int(float(self._var_motor_speed.get()))
            else:
                val = int(SETTINGS.get("center_motor_speed_us", 11000))
        except Exception:
            val = int(SETTINGS.get("center_motor_speed_us", 11000))
        lo = 500 if axis in ("V4", "V5", "V6") else 50
        return max(lo, val)

    def _motor_press(self, axis, forward):
        """按下：該馬達持續往指定方向轉（直接下指令給 mega，不經 aligner）。"""
        if self.mc is None:
            self._logln("Connect the motor first"); return
        try:
            try:
                self.mc.speed(axis, self._motor_speed_for(axis))
            except Exception:
                pass  # 沒有 speed() 也不影響移動
            (self.mc.forward if forward else self.mc.reverse)(axis)
        except Exception as e:
            self._logln(f"{axis} start failed: {e}")

    def _motor_release(self, axis):
        """放開：停該馬達。"""
        if self.mc is None:
            return
        try:
            self.mc.stop(axis)
        except Exception as e:
            self._logln(f"{axis} stop failed: {e}")

    # ── 套用測試設定 -> 寫入 SETTINGS -> 重建 aligner ──────────────────────────
    def _apply_settings(self):
        SETTINGS["axis_swap"]  = bool(self._var_axisswap.get())
        SETTINGS["flip_x"]     = bool(self._var_flipx.get())
        SETTINGS["flip_y"]     = bool(self._var_flipy.get())
        SETTINGS["closed_loop"]= bool(self._var_closed.get())
        SETTINGS["seat_side"]  = self._var_seat.get() or "+"
        SETTINGS["detector"]   = self._var_detector.get() or "template"
        SETTINGS["model_path"] = (self._var_model.get().strip() or None)
        SETTINGS["target_class"] = (self._var_tclass.get().strip() or None)
        try:
            SETTINGS["yolo_conf"] = float(self._var_yconf.get().strip() or 0.25)
        except ValueError:
            messagebox.showerror("Confidence", "Confidence must be a number 0~1"); return
        def _i(s):
            s = s.strip()
            return int(s) if s else None
        try:
            SETTINGS["backlash_x"] = _i(self._var_blx.get())
            SETTINGS["backlash_y"] = _i(self._var_bly.get())
        except ValueError:
            messagebox.showerror("Backlash", "Backlash must be an integer or empty"); return
        self._aligner = None        # 下次動作會用新設定重建
        self._logln(f"[OK] Settings applied: {SETTINGS}")
        self._lbl_variant.config(
            text=f"Variant: {SETTINGS.get('variant','custom')} (applied)")

    def _do_measure_backlash(self, axis):
        """用相機自動量單軸背隙，量完把結果填進輸入框。"""
        if not self._cam_ready():
            messagebox.showerror("Not ready",
                "Connect the camera first" + (" (connect the camera in the CV4 main window)" if self._embed else "")); return
        if not self._ensure_aligner(): return
        def work():
            try:
                self._post(lambda: self._logln(f"Measuring backlash {axis}… (will jog back and forth)"))
                bl, detail = self._aligner.measure_backlash(axis)
                if bl is None:
                    self._post(lambda: self._logln(f"[!] {axis} not measurable (no motion; increase probe or check camera)"))
                else:
                    self._post(lambda: self._logln(f"[OK] {axis} backlash ≈ {bl} steps"))
                    var = self._var_blx if axis == "X" else self._var_bly
                    self._post(lambda: var.set(str(bl)))
            except Exception as e:
                self._post(lambda: self._logln(f"[X] Backlash measure failed: {e}"))
            finally:
                self._post(lambda: setattr(self, "_busy", False))
        if self._busy: return
        self._busy = True
        threading.Thread(target=work, daemon=True).start()

    # ── 半自動對位:點動 + 記錄真實步數 ────────────────────────────────────────
    def _ensure_center_ready(self):
        """Centering needs XY motor only; grid calib file not required."""
        if self.jig is None and self.mc is not None:
            if not self._bind_motor_jig():
                messagebox.showerror("Center", "Motor setup failed.")
                return False
        if self.jig is None:
            messagebox.showerror(
                "Center", "Motor not ready.\nWait for motor connection or check USB.")
            return False
        if self._calib is None:
            self._calib = {}
        if self._aligner is None:
            self._aligner = Aligner(self.jig, self._aligner_frame_fn,
                                    self._calib, self._templates or {},
                                    log=self._logasync)
        else:
            self._sync_aligner_bindings()
        return True

    def _ensure_aligner(self):
        """確保 motor/calib/aligner 就緒。回傳 True 表示可用。"""
        if self.jig is None:
            messagebox.showerror("Not ready", "Connect the motor first"); return False
        if self._calib is None:
            if not os.path.exists(CALIB_JSON):
                messagebox.showerror("Calibration data",
                    f"Not found: {CALIB_JSON}\nRun calibrate_xy_gui.py and save first")
                return False
            with open(CALIB_JSON, encoding="utf-8") as fj:
                self._calib = json.load(fj)
            self._logln("Calibration estimates loaded [OK]")
        if self._aligner is None:
            self._aligner = Aligner(self.jig, self._aligner_frame_fn,
                                    self._calib, self._templates or {},
                                    log=self._logasync)
        else:
            self._sync_aligner_bindings()
        return True

    def _update_acc(self):
        a = self._aligner.acc if self._aligner else {"X": 0, "Y": 0}
        self._lbl_acc.config(text=f"From L4: X {a['X']}  Y {a['Y']}")

    def _run_motor(self, fn, after=None):
        """在背景執行緒跑馬達動作,避免卡 UI;結束更新 acc。"""
        if self._busy: return
        if not self._ensure_aligner(): return
        self._busy = True
        def work():
            try:
                fn()
            except Exception as e:
                msg = f"[X] Action failed: {e}"; print("[wafer_align]", msg)
                self._post(lambda: self._logln(msg))
            finally:
                self._post(lambda: (setattr(self, "_busy", False),
                                    self._update_acc(),
                                    after() if after else None))
        threading.Thread(target=work, daemon=True).start()

    def _jog(self, mx, my):
        """點動:依步數輸入框,送馬達指令 (mx,my)×步數(單向進接,消背隙)。
        mx,my 已是馬達座標符號(由方向盤 JOG_DIRS 對應好畫面方向)。"""
        try: n = int(self._step_var.get())
        except ValueError: n = 20
        self._run_motor(lambda: self._aligner.move_by(mx * n, my * n))

    def _jog_key(self, mx, my):
        """鍵盤 i/j/k/l 觸發點動;焦點在輸入框時不攔截(讓你能打字)。"""
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        self._jog(mx, my)

    def _set_origin(self):
        if not self._ensure_aligner(): return
        # 先做一次 + 收尾把 L4 座緊(往 + 走 overshoot 再回來淨零位移?
        # 不需要 — 直接把目前定為原點,後續 move_to 第一步就會 + 收尾建立座緊)
        self._aligner.acc = {"X": 0, "Y": 0}
        self._aligner.last_dir = {"X": 0, "Y": 0}
        self._vec_a = self._vec_b = None
        self._update_acc()
        self._lbl_result.config(text="vec_a: --\nvec_b: --")
        if self._btn_save is not None:
            self._btn_save.config(state=tk.DISABLED)
        self._logln("(1) Set here as L4 origin. Same-direction jog goes straight; backlash added only on reversal.")

    def _goto_l5(self):
        est = self._aligner.vec_a_est if self._ensure_aligner() else None
        if est is None: return
        self._logln(f"(2) Move vec_a estimate {tuple(est)} -> L5, then fine-tune and record.")
        self._run_motor(lambda: self._aligner.move_by(*est))

    def _record_a(self):
        if not self._ensure_aligner(): return
        acc = dict(self._aligner.acc)
        self._vec_a = [acc["X"], acc["Y"]]
        est = self._aligner.vec_a_est
        dev = [acc["X"] - est[0], acc["Y"] - est[1]]
        self._logln(f"[OK] Recorded vec_a = ({acc['X']}, {acc['Y']})  "
                    f"estimate=({est[0]},{est[1]})  deviation=({dev[0]:+},{dev[1]:+})")
        self._refresh_result()

    def _back_to_l4(self):
        if not self._ensure_aligner(): return
        self._logln("(3) Back to L4 origin.")
        self._run_motor(lambda: self._aligner.move_to(0, 0))

    def _goto_k4(self):
        if not self._ensure_aligner(): return
        est = self._aligner.vec_b_est
        to_k4 = (-est[0], -est[1])   # K4 = L4 沿 -vec_b
        self._logln(f"(4) Move to K4 estimate {to_k4} (= -vec_b), then fine-tune and record.")
        self._run_motor(lambda: self._aligner.move_by(*to_k4))

    def _record_b(self):
        if not self._ensure_aligner(): return
        acc = dict(self._aligner.acc)     # 此處相對 L4 = L4->K4
        self._vec_b = [-acc["X"], -acc["Y"]]   # vec_b = -(L4->K4)
        est = self._aligner.vec_b_est
        dev = [self._vec_b[0] - est[0], self._vec_b[1] - est[1]]
        self._logln(f"[OK] Recorded vec_b = ({self._vec_b[0]}, {self._vec_b[1]})  "
                    f"estimate=({est[0]},{est[1]})  deviation=({dev[0]:+},{dev[1]:+})")
        self._refresh_result()

    def _refresh_result(self):
        va = f"({self._vec_a[0]}, {self._vec_a[1]})" if self._vec_a else "--"
        vb = f"({self._vec_b[0]}, {self._vec_b[1]})" if self._vec_b else "--"
        self._lbl_result.config(text=f"vec_a: {va}\nvec_b: {vb}")
        if self._btn_save is not None:
            self._btn_save.config(
                state=tk.NORMAL if (self._vec_a and self._vec_b) else tk.DISABLED)

    # ── 存檔 ──────────────────────────────────────────────────────────────────
    def _save(self):
        if not (self._vec_a and self._vec_b):
            messagebox.showinfo("Save", "Record vec_a and vec_b first"); return
        data = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "origin_die": "L4",
            "vec_a_steps": [round(x, 2) for x in self._vec_a],
            "vec_b_steps": [round(x, 2) for x in self._vec_b],
            "die_pitch_x_mm":  self._calib.get("die_pitch_x_mm"),
            "die_pitch_y_mm":  self._calib.get("die_pitch_y_mm"),
            "x_um_per_step":   self._calib.get("x_um_per_step"),
            "y_um_per_step":   self._calib.get("y_um_per_step"),
            "backlash_x_steps": self._calib.get("backlash_x_steps"),
            "backlash_y_steps": self._calib.get("backlash_y_steps"),
            "x_axis": X_AXIS, "y_axis": Y_AXIS,
        }
        ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(OUTPUT_DIR, f"session_{ts}.json")
        with open(out, "w", encoding="utf-8") as fj:
            json.dump(data, fj, ensure_ascii=False, indent=2)
        self._logln(f"Saved: {out}")
        messagebox.showinfo("Save", f"Saved:\n{out}\n\nNext: run wafer_scan.py")

    # ── 佇列/log ──────────────────────────────────────────────────────────────
    def _post(self, fn):
        self._ui_q.put(fn)

    def _poll_ui(self):
        try:
            while True: self._ui_q.get_nowait()()
        except queue.Empty: pass
        except Exception: pass
        self._reschedule(50, self._poll_ui)

    def _logln(self, msg):
        if self._log_txt is None:
            print(msg, flush=True)
            return
        self._log_txt.insert(tk.END, msg + "\n")
        self._log_txt.see(tk.END)

    def _logasync(self, msg):
        self._post(lambda: self._logln(msg))

    def on_close(self):
        if not self._embed:
            # 獨立視窗才負責收掉馬達/相機；embed 模式這兩者屬於 CV4，不能動它。
            try:
                if self.mc: self.mc.stop_all(); self.mc.disconnect()
            except: pass
            self.cam.stop()
        self.root.destroy()

