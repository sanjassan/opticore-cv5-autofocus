"""
microscope_ui.py  ─  v0.6
──────────────────────────
Tkinter UI layer. English-only interface.

Motor Axis Reference:
  V1 (A/D)  - NEMA 23  - Coarse Z focus knob     (~820  steps/rev = 1.0 mm/rev)
  V2 (J/L)  - NEMA 17  - Fine Z focus knob        (~3200 steps/rev = 0.2 mm/rev)
  V3 (F/H)  - NEMA 17  - Platform drive screw (Z) (~820  steps/rev = 1.0 mm/rev)
  V4 (W/S)  - TBD      - Horizontal Y (Front/Back)
  V5 (I/K)  - TBD      - Horizontal X (Left/Right)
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

from camera_core import scan_cameras, CameraManager, OUTPUT_DIR
from autofocus_controller import AutofocusController, AutofocusState, COARSE_AXIS, FINE_AXIS

# ── Distance calibration (mm per step) ───────────────────────────────────────
AXIS_MM_PER_STEP = {
    "V1": None,           # V1 coarse Z knob: uncalibrated
    "V2": 0.2  / 3200,   # NEMA 17 fine Z knob:     3200 steps/rev = 0.2 mm/rev
    "V3": 1.0  / 820,    # NEMA 17 drive screw:      820 steps/rev = 1.0 mm/rev
    "V4": None,
    "V5": None,
    "V6": None,
    "V7": None,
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


class MicroscopeApp:
    """Main application window."""

    def __init__(self, root: tk.Tk, camera: CameraManager, af_ctrl: AutofocusController):
        self.root = root
        self.cam = camera
        self.af = af_ctrl

        self.root.title("Microscope Visual Servo System")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)
        self.root.geometry("960x720")
        self.root.minsize(900, 680)

        self.available_cameras = scan_cameras()
        self.camera_source = tk.StringVar(
            value=self.available_cameras[0][0] if self.available_cameras else ""
        )
        self._frame_queue = queue.Queue(maxsize=1)
        self._render_interval_ms = 33
        self._canvas_image_id = None

        # Camera aspect ratio tracking (updated from first real frame)
        self._cam_aspect = 4.0 / 3.0

        # Frame/state-change callbacks
        self.cam.on_frame = self._on_frame
        self.af.on_state_change = self._on_af_state_change

        # Keyboard hotkey state
        self.enable_hotkeys = tk.BooleanVar(value=True)
        self._active_keys: set = set()
        self._release_timers: dict = {}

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


        self._build_ui()

        # Keyboard bindings
        self.root.bind("<KeyPress>",   self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)

        self.root.after(self._render_interval_ms, self._poll_render_queue)

        # Register motor event callback for MPU and safety events
        if self.af.mc:
            try:
                self.af.mc.add_event_callback(self._on_motor_event)
            except Exception as e:
                print(f"[UI] Failed to register motor events: {e}")

        # After 2 s, check if the Arduino reported a hardware MPU fault during boot
        self.root.after(2000, self._check_mpu_hw_error)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self._font_base = tkfont.nametofont("TkDefaultFont").copy()
        self._font_base.configure(size=10)
        self._font_bold = self._font_base.copy()
        self._font_bold.configure(weight="bold")
        self._font_title = self._font_base.copy()
        self._font_title.configure(size=16, weight="bold")
        self._font_small = self._font_base.copy()
        self._font_small.configure(size=9)

        self.status_var = tk.StringVar(value="● Camera disconnected")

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

        # ── Status bar ──
        tk.Label(
            self.root, textvariable=self.status_var,
            font=self._font_small, fg="#aaaaaa", bg="#0d0d1a",
            anchor=tk.W, padx=10, pady=3,
        ).pack(fill=tk.X, side=tk.BOTTOM)

        # ── Main container (left pane + sidebar) ──
        main_container = tk.Frame(self.root, bg="#1a1a2e")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5, side=tk.TOP)

        # Sidebar on the right (widened)
        sidebar = tk.Frame(main_container, bg="#16213e", width=320, padx=12, pady=12)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        sidebar.pack_propagate(False)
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

        # ── Motor panel (bottom of left pane, above status bar) ──
        self.motor_frame = tk.Frame(self.left_pane, bg="#16213e", padx=12, pady=8)
        self.motor_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
        self.motor_panel_visible = True
        self._build_motor_panel(self.motor_frame)

    def _on_cam_frame_configure(self, event):
        """Resize canvas to fill the camera frame while preserving aspect ratio."""
        fw, fh = event.width, event.height
        if fw < 2 or fh < 2:
            return
        # Fit within the frame
        if fw / fh > self._cam_aspect:
            cw = int(fh * self._cam_aspect)
            ch = fh
        else:
            cw = fw
            ch = int(fw / self._cam_aspect)
        x = (fw - cw) // 2
        y = (fh - ch) // 2
        self.canvas.place(x=x, y=y, width=cw, height=ch)

    # ── Sidebar ───────────────────────────────────────────────────────────────

    def _build_sidebar(self, parent):
        def section(text):
            tk.Label(parent, text=text, font=self._font_bold,
                     fg="#7eb8f7", bg="#16213e").pack(anchor=tk.W, pady=(6, 2))

        section("Camera")
        self._cam_label = tk.StringVar()

        def _cam_select(event=None):
            sel = self._cam_label.get()
            if not sel:
                self.camera_source.set("")
                return
            for src, lbl in self.available_cameras:
                if lbl == sel:
                    self.camera_source.set(src)
                    break

        self.cam_cb = ttk.Combobox(parent, textvariable=self._cam_label, state="readonly")
        self.cam_cb.pack(fill=tk.X, pady=(0, 4))
        self.cam_cb.bind("<<ComboboxSelected>>", _cam_select)

        def _rescan():
            self.available_cameras = scan_cameras()
            new_labels = [lbl for _, lbl in self.available_cameras]
            self.cam_cb["values"] = new_labels
            if new_labels:
                self._cam_label.set(new_labels[0])
                self.btn_connect.config(state=tk.NORMAL)
            else:
                self._cam_label.set("")
                self.btn_connect.config(state=tk.DISABLED)
            _cam_select()
            self.status_var.set(f"Scan complete: {len(new_labels)} camera(s)")

        cam_btn_frame = tk.Frame(parent, bg="#16213e")
        cam_btn_frame.pack(fill=tk.X, pady=(0, 4))

        self._btn("Rescan", "#2c3e50", "#3d5166", _rescan, cam_btn_frame).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2)
        )

        self.btn_connect = self._btn(
            "Connect", "#27ae60", "#2ecc71", self._toggle_camera, cam_btn_frame,
            state=tk.NORMAL if self.available_cameras else tk.DISABLED
        )
        self.btn_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        # Initial populate
        if self.available_cameras:
            labels = [lbl for _, lbl in self.available_cameras]
            self.cam_cb["values"] = labels
            self._cam_label.set(labels[0])
            _cam_select()

        section("Capture / Record")
        cap_btn_frame = tk.Frame(parent, bg="#16213e")
        cap_btn_frame.pack(fill=tk.X, pady=4)

        self.btn_snap = self._btn("Snap", "#2980b9", "#3498db",
                                  self._snapshot, cap_btn_frame, state=tk.DISABLED)
        self.btn_snap.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.btn_record = self._btn("Record", "#8e44ad", "#9b59b6",
                                    self._toggle_record, cap_btn_frame, state=tk.DISABLED)
        self.btn_record.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        section("Autofocus (Z)")
        self.btn_af = self._btn("Start autofocus", "#e67e22", "#f39c12",
                                self._toggle_af, parent, state=tk.DISABLED)
        self.btn_af.pack(fill=tk.X, pady=4)
        self.lbl_af_state = tk.Label(parent, text="State:  --",
                                     fg="#f39c12", bg="#16213e", font=self._font_base,
                                     anchor=tk.W)
        self.lbl_af_state.pack(fill=tk.X)

        section("Live stats")
        self.lbl_fps   = tk.Label(parent, text="FPS:  --",
                                  fg="#cccccc", bg="#16213e", font=self._font_base, anchor=tk.W)
        self.lbl_fps.pack(fill=tk.X)
        self.lbl_res   = tk.Label(parent, text="Resolution:  --",
                                  fg="#cccccc", bg="#16213e", font=self._font_base, anchor=tk.W)
        self.lbl_res.pack(fill=tk.X)
        self.lbl_focus = tk.Label(parent, text="Focus score:  --",
                                  fg="#f39c12", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_focus.pack(fill=tk.X)
        self.lbl_rec   = tk.Label(parent, text="Rec time:  --",
                                  fg="#e74c3c", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_rec.pack(fill=tk.X)

        section("MPU Sensor")
        self.mpu_active = tk.BooleanVar(value=False)
        self._mpu_watchdog_id = None   # cancel handle for MPU watchdog timer

        def _toggle_mpu():
            if self.af.mc:
                # Block if a hardware error was already detected
                if self.af.mc.mpu_hw_error:
                    self.mpu_active.set(False)
                    self.status_var.set(
                        f"⚠️ MPU hardware error: {self.af.mc.mpu_hw_error_msg} — cannot enable")
                    return
                try:
                    if self.mpu_active.get():
                        self.af.mc.mpu_on()
                        self.status_var.set("● MPU stream turned ON")
                        # Start watchdog: if no MPU data arrives within 3 s, auto-disable
                        self._mpu_last_data_time = time.time()
                        self._schedule_mpu_watchdog()
                    else:
                        # Cancel any pending watchdog before turning off
                        if self._mpu_watchdog_id is not None:
                            self.root.after_cancel(self._mpu_watchdog_id)
                            self._mpu_watchdog_id = None
                        self.af.mc.mpu_off()
                        self.status_var.set("● MPU stream turned OFF")
                except Exception as e:
                    self.status_var.set(f"● MPU toggle failed: {e}")

        self._mpu_hw_warn_lbl = tk.Label(
            parent, text="", fg="#ff4444", bg="#16213e",
            font=self._font_small, anchor=tk.W, wraplength=220
        )
        self._mpu_hw_warn_lbl.pack(fill=tk.X)

        cb_mpu = tk.Checkbutton(
            parent, text="Enable MPU Sensor", variable=self.mpu_active,
            bg="#16213e", fg="#e2e2e2", selectcolor="#0f0f23",
            activebackground="#16213e", activeforeground="white",
            font=self._font_base, command=_toggle_mpu
        )
        cb_mpu.pack(anchor=tk.W, pady=(0, 4))
        self._mpu_cb_widget = cb_mpu   # keep reference for disabling later

        self.lbl_mpu_pitch_roll = tk.Label(parent, text="Pitch: -- | Roll: --",
                                           fg="#00ffcc", bg="#16213e", font=self._font_bold, anchor=tk.W)
        self.lbl_mpu_pitch_roll.pack(fill=tk.X)

        self.lbl_mpu_accel = tk.Label(parent, text="Accel: X:-- Y:-- Z:-- (g)", fg="#cccccc", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_accel.pack(fill=tk.X, pady=(2, 0))

        self.lbl_mpu_gyro = tk.Label(parent, text="Gyro:  X:-- Y:-- Z:-- (°/s)", fg="#cccccc", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_gyro.pack(fill=tk.X, pady=(2, 0))

        self.lbl_mpu_temp  = tk.Label(parent, text="MPU Temp:  --",
                                      fg="#aaaaaa", bg="#16213e", font=self._font_small, anchor=tk.W)
        self.lbl_mpu_temp.pack(fill=tk.X, pady=(2, 0))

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

    def _btn(self, text, bg, active_bg, command, parent, state=tk.NORMAL):
        b = tk.Button(
            parent, text=text, font=self._font_bold,
            bg=bg, activebackground=active_bg,
            fg="white", activeforeground="white",
            relief=tk.FLAT, bd=0, padx=6, pady=2,
            cursor="hand2", state=state, command=command,
        )
        b.bind("<Enter>", lambda e: b.config(bg=active_bg) if b["state"] != tk.DISABLED else None)
        b.bind("<Leave>", lambda e: b.config(bg=bg)        if b["state"] != tk.DISABLED else None)
        return b

    # ── Motor panel ───────────────────────────────────────────────────────────

    def _build_motor_panel(self, parent):
        # ── Settings row ──
        srow = tk.Frame(parent, bg="#16213e")
        srow.pack(fill=tk.X, pady=(0, 6))

        tk.Label(srow, text="Speed (µs delay):", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.manual_speed_var = tk.StringVar(value="800")
        ent_spd = tk.Entry(srow, textvariable=self.manual_speed_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                           width=6, font=self._font_base)
        ent_spd.pack(side=tk.LEFT, padx=(0, 12))
        ent_spd.bind("<Return>", lambda e: self._confirm_settings())

        tk.Label(srow, text="Steps:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.manual_step_var = tk.StringVar(value="1")
        ent_stp = tk.Entry(srow, textvariable=self.manual_step_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                           width=6, font=self._font_base)
        ent_stp.pack(side=tk.LEFT, padx=(0, 12))
        ent_stp.bind("<Return>", lambda e: self._confirm_settings())

        tk.Label(srow, text="V2 Backlash:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.v2_backlash_var = tk.StringVar(value="2000")
        ent_bl = tk.Entry(srow, textvariable=self.v2_backlash_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                           width=6, font=self._font_base)
        ent_bl.pack(side=tk.LEFT, padx=(0, 12))
        ent_bl.bind("<Return>", lambda e: self._confirm_settings())

        tk.Label(srow, text="Ramp Steps:", fg="#aaaaaa",
                 bg="#16213e", font=self._font_base).pack(side=tk.LEFT, padx=(0, 4))
        self.ramp_steps_var = tk.StringVar(value="0")
        ent_ramp = tk.Entry(srow, textvariable=self.ramp_steps_var,
                           bg="#0f0f23", fg="white", insertbackground="white",
                           bd=0, highlightthickness=1, highlightbackground="#4a90d9",
                           width=6, font=self._font_base)
        ent_ramp.pack(side=tk.LEFT, padx=(0, 12))
        ent_ramp.bind("<Return>", lambda e: self._confirm_settings())

        self._btn("Confirm", "#27ae60", "#2ecc71",
                  self._confirm_settings, srow).pack(side=tk.LEFT, padx=(0, 12))

        tk.Checkbutton(
            srow, text="Keyboard Hotkeys", variable=self.enable_hotkeys,
            bg="#16213e", fg="#e2e2e2", selectcolor="#0f0f23",
            activebackground="#16213e", activeforeground="white",
            font=self._font_base,
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(
            srow, text="V1=A/D  V2=J/L  V3=F/H  V4=W/S  V5=I/K  SyncZ=Z/X",
            fg="#ffcc00", bg="#16213e", font=self._font_small,
        ).pack(side=tk.LEFT, padx=4)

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

        # ── Axis grid ──
        # Columns: Motor Name | Keys | ◀ | ▶ | divider | Count / Distance
        grid = tk.Frame(parent, bg="#16213e")
        grid.pack(fill=tk.X)

        # Header
        headers = [("Motor Name", 15), ("Keys", 7), ("◀ REV", 8), ("FWD ▶", 8), ("", 1), ("Count  /  Distance", 28)]
        for col, (txt, w) in enumerate(headers):
            tk.Label(
                grid, text=txt, font=self._font_bold,
                fg="#4a90d9", bg="#16213e", width=w, anchor=tk.W,
            ).grid(row=0, column=col, padx=4, pady=(0, 2), sticky=tk.W)

        # Row configuration map
        row_map = {
            "V1": 1,
            "V2": 2,
            "V3": 3,
            "V4": 5,
            "V5": 6,
        }

        # Render V1 - V5
        for axis, keys, name in [
            ("V1", "A / D", "V1 Coarse Z"),
            ("V2", "J / L", "V2 Fine Z"),
            ("V3", "F / H", "V3 Stage Vert"),
            ("V4", "W / S", "V4 Y-Axis"),
            ("V5", "I / K", "V5 X-Axis"),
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

            # ◀ Step REV
            btn_rev = self._btn(
                "◀", "#1a5276", "#2980b9",
                None,
                grid,
            )
            btn_rev.grid(row=r, column=2, padx=4, pady=2, sticky=tk.EW)
            self._setup_hold_to_run(btn_rev, axis, False)

            # ▶ Step FWD
            btn_fwd = self._btn(
                "▶", "#1a5276", "#2980b9",
                None,
                grid,
            )
            btn_fwd.grid(row=r, column=3, padx=4, pady=2, sticky=tk.EW)
            self._setup_hold_to_run(btn_fwd, axis, True)

            # Divider
            tk.Frame(grid, bg="#4a90d9", width=2, height=18).grid(
                row=r, column=4, padx=10
            )

            # Count + Distance
            lbl = tk.Label(
                grid, text="Count: +0  /  0.000 mm", font=self._font_bold,
                fg="#ffcc00", bg="#16213e", width=28, anchor=tk.W,
            )
            lbl.grid(row=r, column=5, padx=4, pady=2, sticky=tk.W)
            self.lbl_accumulators[axis] = lbl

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

        # ◀ Sync Z REV
        self._btn(
            "◀", "#1a7030", "#1e9e3e",
            lambda: self._sync_z_jog("REV"),
            grid,
        ).grid(row=r_sync, column=2, padx=4, pady=2, sticky=tk.EW)

        # ▶ Sync Z FWD
        self._btn(
            "▶", "#1a7030", "#1e9e3e",
            lambda: self._sync_z_jog("FWD"),
            grid,
        ).grid(row=r_sync, column=3, padx=4, pady=2, sticky=tk.EW)

        # Divider
        tk.Frame(grid, bg="#4a90d9", width=2, height=18).grid(
            row=r_sync, column=4, padx=10
        )

        # Stop Sync Z Button
        self._btn(
            "■ Stop Sync", "#c0392b", "#e74c3c",
            self._sync_z_stop,
            grid,
        ).grid(row=r_sync, column=5, padx=4, pady=2, sticky=tk.W)

        # ── Active Status Indicators Panel in Column 6 ──
        tk.Label(
            grid, text="Active Status", font=self._font_bold,
            fg="#4a90d9", bg="#16213e", anchor=tk.W
        ).grid(row=0, column=6, padx=(25, 4), pady=(0, 2), sticky=tk.W)

        self.visual_indicators = {}
        visual_axes = [
            ("V1", "A/D"),
            ("V2", "J/L"),
            ("V3", "F/H"),
            ("Sync Z", "Z/X"),
            ("V4", "W/S"),
            ("V5", "I/K"),
        ]
        
        visual_rows = {
            "V1": 1,
            "V2": 2,
            "V3": 3,
            "Sync Z": 4,
            "V4": 5,
            "V5": 6,
        }

        for name, keys in visual_axes:
            r = visual_rows[name]
            sub_f = tk.Frame(grid, bg="#16213e")
            sub_f.grid(row=r, column=6, padx=(25, 4), pady=2, sticky=tk.W)
            
            lbl_name = tk.Label(sub_f, text=f"{name: <7}", fg="#cccccc", bg="#16213e", font=self._font_small, width=7, anchor=tk.W)
            lbl_name.pack(side=tk.LEFT)
            
            lbl_rev = tk.Label(sub_f, text="◀", fg="#666666", bg="#2c3e50", font=self._font_bold, width=3, relief=tk.FLAT)
            lbl_rev.pack(side=tk.LEFT, padx=2)
            
            lbl_fwd = tk.Label(sub_f, text="▶", fg="#666666", bg="#2c3e50", font=self._font_bold, width=3, relief=tk.FLAT)
            lbl_fwd.pack(side=tk.LEFT, padx=2)
            
            self.visual_indicators[(name, "REV")] = lbl_rev
            self.visual_indicators[(name, "FWD")] = lbl_fwd

    # ── Motor helpers ─────────────────────────────────────────────────────────

    def _set_indicator(self, axis: str, direction: str, active: bool):
        """Update the visual state of a movement indicator."""
        lbl = self.visual_indicators.get((axis, direction))
        if lbl:
            if active:
                lbl.config(bg="#00ffcc", fg="#1a1a2e")
            else:
                lbl.config(bg="#2c3e50", fg="#666666")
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

    def _manual_motor_step(self, axis: str, forward: bool):
        """Send a stepped move to one axis, with optional ramp-up acceleration."""
        try:
            steps = int(self.manual_step_var.get())
            if steps <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Step count must be a positive integer.")
            return

        try:
            speed = int(self.manual_speed_var.get())
            if speed < 50:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Speed (delay_us) must be an integer >= 50.")
            return

        try:
            ramp = int(self.ramp_steps_var.get())
            if ramp < 0:
                ramp = 0
        except (ValueError, AttributeError):
            ramp = 0

        if self.recording_steps:
            self.step_accumulators[axis] += (1 if forward else -1) * steps
            self._update_record_labels()

        # Momentarily flash active status indicator
        dir_str = "FWD" if forward else "REV"
        self._set_indicator(axis, dir_str, True)
        self.root.after(200, lambda a=axis, d=dir_str: self._set_indicator(a, d, False))

        if self.af.mc is None:
            print(f"[SIM] STEP {axis} {'FWD' if forward else 'REV'} {steps} @ {speed}µs ramp={ramp}")
            self.status_var.set(f"[SIM] STEP {axis} {'FWD' if forward else 'REV'} ×{steps}")
            return
        try:
            self.af.mc.set_speed(axis, speed)
            if ramp > 0:
                # Use ramp-up acceleration
                self.status_var.set(f"[SEND] RAMP {axis} {'FWD' if forward else 'REV'} ×{steps} (ramp={ramp})")
                self.af.mc.ramp_step(axis, steps, speed, ramp_steps=ramp, forward=forward)
            else:
                self.af.mc.step(axis, steps, forward=forward)
            self.status_var.set(f"[SEND] STEP {axis} {'FWD' if forward else 'REV'} ×{steps}")
        except Exception as e:
            messagebox.showerror("Motor Error", str(e))

    def _manual_motor_continuous(self, axis: str, direction_mode: str):
        """Send FWD / REV / STOP for continuous jog (used by keyboard hotkeys)."""
        try:
            speed = int(self.manual_speed_var.get())
            if speed < 50:
                raise ValueError
        except ValueError:
            return  # silently ignore invalid speed when using keyboard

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
                if current_state == direction_mode:
                    return  # Already running in this direction — skip duplicate
                self._motor_motion_state[axis] = direction_mode
                self.af.mc.set_speed(axis, speed)
                if direction_mode == "FWD":
                    self.af.mc.forward(axis)
                    self.status_var.set(f"[SEND] FWD {axis}")
                else:
                    self.af.mc.reverse(axis)
                    self.status_var.set(f"[SEND] REV {axis}")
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
        try:
            speed = int(self.manual_speed_var.get())
            if speed < 50:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Invalid speed.")
            return

        # Calculate speeds for physical sync:
        # V2 (fine knob) runs at the input speed (fast)
        # V3 (drive screw) runs slower to match physical travel distance
        speed_map = {
            "V2": speed,
            "V3": int(round(speed * 19.512195))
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
                        self.status_var.set("● V2 Sync Backlash Compensation active...")
                        dur = backlash * 300 / 1_000_000
                        self.af.mc.run_for("V2", dur, delay_us=300, forward=(direction == "FWD"))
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

    # ── Travel recording ──────────────────────────────────────────────────────

    def _accumulate_running_continuous(self, axis):
        if axis in self._continuous_start_time:
            t0  = self._continuous_start_time.pop(axis)
            d   = self._continuous_dir.pop(axis, 1)
            spd = self._continuous_speed.pop(axis, 800)
            dur = time.time() - t0
            self.step_accumulators[axis] += d * int(round(dur * 1_000_000 / spd))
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
            self.status_var.set("● Travel recording started")
        else:
            self.recording_steps = False
            for ax in list(self._continuous_start_time):
                self._accumulate_running_continuous(ax)
            self.btn_rec.config(text="Start Recording", bg="#e67e22", activebackground="#f39c12")
            self.lbl_rec_status.config(text="Not Recording", fg="#aaaaaa")
            self.status_var.set("● Travel recording stopped")
            self._show_recording_results()
        self.root.focus()

    def _reset_accumulators(self, show_dialog=True):
        for ax in list(self._continuous_start_time):
            self._accumulate_running_continuous(ax)
        for ax in self.step_accumulators:
            self.step_accumulators[ax] = 0
        self._update_record_labels()
        if show_dialog:
            self.status_var.set("● Counters reset")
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
        self.status_var.set("● Settings confirmed — hotkeys active")

    def _toggle_motor_panel(self):
        if self.motor_panel_visible:
            self.motor_frame.pack_forget()
            self.motor_panel_visible = False
            self.btn_toggle_panel.config(text="Show Motor Panel",
                                         bg="#27ae60", activebackground="#2ecc71")
            self.status_var.set("● Motor panel hidden")
        else:
            self.motor_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
            self.motor_panel_visible = True
            self.btn_toggle_panel.config(text="Hide Motor Panel",
                                         bg="#7f8c8d", activebackground="#95a5a6")
            self.status_var.set("● Motor panel visible")

    # ── Keyboard hotkeys ──────────────────────────────────────────────────────

    _MOTOR_KEY_MAP = {
        'a': ('V1', 'REV'), 'd': ('V1', 'FWD'),
        'j': ('V2', 'REV'), 'l': ('V2', 'FWD'),
        'f': ('V3', 'REV'), 'h': ('V3', 'FWD'),
        'w': ('V4', 'REV'), 's': ('V4', 'FWD'),
        'i': ('V5', 'REV'), 'k': ('V5', 'FWD'),
        'u': ('V6', 'REV'), 'o': ('V6', 'FWD'),
        'q': ('V7', 'REV'), 'e': ('V7', 'FWD'),
    }
    _AXIS_OF_KEY = {k: v[0] for k, v in _MOTOR_KEY_MAP.items()}

    def _on_key_press(self, event):
        if not self.enable_hotkeys.get():
            return
        if isinstance(self.root.focus_get(), tk.Entry):
            return
        key = event.keysym.lower()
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
                    50, lambda k=key: self._real_sync_key_release(k)
                )
            return
        if key not in self._AXIS_OF_KEY:
            return
        if key in self._active_keys:
            self._release_timers[key] = self.root.after(
                50, lambda k=key: self._real_key_release(k)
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

    def _toggle_camera(self):
        if self.cam.running:
            self.af.stop()
            self.cam.stop()
            self.btn_connect.config(text="Connect",
                                    bg="#27ae60", activebackground="#2ecc71")
            for b in (self.btn_snap, self.btn_record, self.btn_af):
                b.config(state=tk.DISABLED)
            self.lbl_fps.config(text="FPS:  --")
            self.lbl_res.config(text="Resolution:  --")
            self.lbl_focus.config(text="Focus score:  --")
            self.lbl_rec.config(text="Rec time:  --")
            self.canvas.delete("all")
            self._canvas_image_id = None
            self.status_var.set("● Camera disconnected")
        else:
            src = self.camera_source.get()
            if not src:
                messagebox.showerror("Error", "No camera. Please rescan.")
                return
            cam_src = src if src.startswith("/dev/") else int(src)
            if not self.cam.start(cam_src):
                messagebox.showerror("Error", f"Failed to open: {src}")
                return
            w, h = self.cam.resolution
            self._cam_aspect = w / h if h > 0 else 4 / 3
            self.btn_connect.config(text="Disconnect",
                                    bg="#c0392b", activebackground="#e74c3c")
            for b in (self.btn_snap, self.btn_record, self.btn_af):
                b.config(state=tk.NORMAL)
            self.lbl_res.config(text=f"Resolution:  {w}×{h}")
            self.status_var.set(f"● Connected  {src}  |  {w}×{h}")
            # Trigger aspect-ratio recalculation
            self._cam_frame.event_generate("<Configure>")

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

    def _toggle_af(self):
        if self.af.enabled:
            self.af.stop()
            self.btn_af.config(text="Start autofocus",
                               bg="#e67e22", activebackground="#f39c12")
        else:
            self.af.start()
            self.btn_af.config(text="Stop autofocus",
                               bg="#c0392b", activebackground="#e74c3c")

    def _on_af_state_change(self, state: str, score: float):
        self.root.after(0, self._update_af_ui, state, score)

    def _update_af_ui(self, state: str, score: float):
        labels = {
            AutofocusState.IDLE:          "Idle",
            AutofocusState.COARSE_SEARCH: "Coarse scan...",
            AutofocusState.FINE_TUNE:     "Fine tune...",
            AutofocusState.DONE:          f"Done (score {score:.0f})",
        }
        self.lbl_af_state.config(text=f"State:  {labels.get(state, state)}")
        if state in (AutofocusState.IDLE, AutofocusState.DONE):
            self.btn_af.config(text="Start autofocus",
                               bg="#e67e22", activebackground="#f39c12")

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _on_frame(self, frame, stats: dict):
        try:
            if self._frame_queue.full():
                self._frame_queue.get_nowait()
            self._frame_queue.put_nowait((frame, stats))
        except (queue.Empty, queue.Full):
            pass
        self.af.tick_focus(stats["focus"])
        self.af.update(stats["focus"])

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

    def _render(self, frame, stats: dict):
        # ROI overlay: 991×557 region relative to 1920×1080 sensor
        _ROI_W, _ROI_H, _SRC_W, _SRC_H = 991, 557, 1920, 1080

        try:
            import cv2
            # Update aspect ratio from actual frame dimensions
            fh, fw = frame.shape[:2]
            if fw > 0 and fh > 0:
                new_asp = fw / fh
                if abs(new_asp - self._cam_aspect) > 0.01:
                    self._cam_aspect = new_asp
                    self._cam_frame.event_generate("<Configure>")

            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw < 2 or ch < 2:
                return
            scale = min(cw / fw, ch / fh)
            tw = max(1, int(fw * scale))
            th = max(1, int(fh * scale))
            if tw != fw or th != fh:
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)

            # Draw ROI rectangle scaled proportionally from 1920×1080 → displayed size
            sx = tw / _SRC_W
            sy = th / _SRC_H
            roi_x0 = int((_SRC_W - _ROI_W) / 2 * sx)
            roi_y0 = int((_SRC_H - _ROI_H) / 2 * sy)
            roi_x1 = roi_x0 + int(_ROI_W * sx)
            roi_y1 = roi_y0 + int(_ROI_H * sy)
            cv2.rectangle(frame, (roi_x0, roi_y0), (roi_x1, roi_y1), (0, 220, 255), 2)

            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            if self._canvas_image_id is None:
                self._canvas_image_id = self.canvas.create_image(
                    cw // 2, ch // 2, anchor=tk.CENTER, image=photo
                )
            else:
                self.canvas.coords(self._canvas_image_id, cw // 2, ch // 2)
                self.canvas.itemconfig(self._canvas_image_id, image=photo)
            self.canvas.image = photo
        except Exception:
            pass

        self.lbl_fps.config(text=f"FPS:  {stats['fps']:.1f}")
        self.lbl_focus.config(text=f"Focus score:  {stats['focus']:.0f}")
        if stats["recording"]:
            s = int(stats["rec_elapsed"])
            self.lbl_rec.config(
                text=f"Recording  {s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
            )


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
            self.root.after(0, self._update_mpu_ui, mpu_data)
        elif event["type"] == "ERROR":
            msg = event.get("message", "")
            if "MPU" in msg.upper():
                self.root.after(0, self._handle_mpu_hw_error, msg)
        elif event["type"] == "ESTOP":
            self.root.after(0, lambda src=event.get("source", "Unknown"): 
                            self.status_var.set(f"🔴 EMERGENCY STOP TRIGGERED: {src}"))
        elif event["type"] == "LIMIT":
            self.root.after(0, lambda axis=event.get("axis", ""), pin=event.get("pin", ""):
                            self.status_var.set(f"⚠️ Limit switch triggered on {axis} (Pin {pin})"))

    # ── MPU hardware-error helpers ────────────────────────────────────────────

    def _check_mpu_hw_error(self):
        """Called 2 s after startup to update the MPU section if a hardware fault was seen."""
        if self.af.mc and self.af.mc.mpu_hw_error:
            self._handle_mpu_hw_error(self.af.mc.mpu_hw_error_msg)

    def _handle_mpu_hw_error(self, msg: str):
        """Disable MPU toggle and show a red warning when a hardware fault is detected."""
        try:
            self._mpu_hw_warn_lbl.config(
                text=f"⚠️ MPU 硬體錯誤: {msg}")
            self._mpu_cb_widget.config(state=tk.DISABLED, fg="#888888")
            self.mpu_active.set(False)
            # Cancel any running watchdog
            if self._mpu_watchdog_id is not None:
                self.root.after_cancel(self._mpu_watchdog_id)
                self._mpu_watchdog_id = None
            # Emergency: if MPU was ON, send MPU OFF to prevent Arduino lockup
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
            self.status_var.set("⚠️ MPU 偵測不到資料，已自動關閉（請檢查感測器連接）")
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
        self.af.stop()
        self.cam.stop()
        self.root.destroy()
