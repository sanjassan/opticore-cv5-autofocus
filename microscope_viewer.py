import cv2
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import datetime
import os
import threading

# ── Output folder ────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def scan_cameras(max_index=10):
    """Scan for available cameras and return list of (index, label) tuples."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append((i, f"相機 {i}  ({w}×{h})"))
            cap.release()
        else:
            cap.release()
    return found


class MicroscopeViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("🔬 顯微鏡影像系統")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)

        # State
        self.cap = None
        self.running = False
        self.recording = False
        self.video_writer = None
        self.current_frame = None
        self.frame_count = 0

        # Scan cameras before building UI
        self.available_cameras = scan_cameras()
        # camera_var stores the integer index of the selected camera
        default_idx = self.available_cameras[0][0] if self.available_cameras else 0
        self.camera_index = tk.IntVar(value=default_idx)

        self._build_ui()

    # ── UI Construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        # Title bar
        title_frame = tk.Frame(self.root, bg="#16213e", pady=8)
        title_frame.pack(fill=tk.X)
        tk.Label(
            title_frame,
            text="🔬  顯微鏡即時影像系統",
            font=("Segoe UI", 16, "bold"),
            fg="#e2e2e2",
            bg="#16213e",
        ).pack()

        # Main area: canvas + sidebar
        main_frame = tk.Frame(self.root, bg="#1a1a2e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Video canvas
        self.canvas = tk.Canvas(
            main_frame, bg="#0f0f23", width=800, height=600,
            highlightthickness=2, highlightbackground="#4a90d9"
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Sidebar
        sidebar = tk.Frame(main_frame, bg="#16213e", width=220, padx=12, pady=12)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        self._build_sidebar(sidebar)

        # Status bar
        self.status_var = tk.StringVar(value="● 未連接相機")
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            fg="#aaaaaa",
            bg="#0d0d1a",
            anchor=tk.W,
            padx=10,
            pady=4,
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_sidebar(self, parent):
        def section_label(text):
            tk.Label(
                parent, text=text,
                font=("Segoe UI", 9, "bold"),
                fg="#7eb8f7", bg="#16213e"
            ).pack(anchor=tk.W, pady=(14, 2))

        # Camera selector
        section_label("相機選擇")
        if self.available_cameras:
            labels = [label for _, label in self.available_cameras]
            self._cam_label_var = tk.StringVar(value=labels[0])

            def _on_cam_select(event=None):
                sel = self._cam_label_var.get()
                for idx, lbl in self.available_cameras:
                    if lbl == sel:
                        self.camera_index.set(idx)
                        break

            cam_combo = ttk.Combobox(
                parent, textvariable=self._cam_label_var,
                values=labels, state="readonly", font=("Segoe UI", 9)
            )
            cam_combo.pack(fill=tk.X, pady=(0, 4))
            cam_combo.bind("<<ComboboxSelected>>", _on_cam_select)
            _on_cam_select()  # set initial index

            # Rescan button
            def _rescan():
                self.available_cameras = scan_cameras()
                if self.available_cameras:
                    new_labels = [l for _, l in self.available_cameras]
                    cam_combo["values"] = new_labels
                    self._cam_label_var.set(new_labels[0])
                    _on_cam_select()
                    self.status_var.set(f"🔄 重新掃描完成，找到 {len(new_labels)} 個相機")
                else:
                    self.status_var.set("⚠️ 未找到任何相機")

            self._make_button(
                parent, "🔄  重新掃描相機", "#2c3e50", "#3d5166", _rescan
            ).pack(fill=tk.X, pady=(0, 4))
        else:
            tk.Label(parent, text="⚠️ 未找到相機\n請插入 USB 顯微鏡後\n點下方重新掃描",
                     fg="#e74c3c", bg="#16213e", font=("Segoe UI", 9),
                     justify=tk.LEFT).pack(anchor=tk.W, pady=4)

        # Connect button
        self.btn_connect = self._make_button(
            parent, "▶  連接相機", "#27ae60", "#2ecc71", self._toggle_camera
        )
        self.btn_connect.pack(fill=tk.X, pady=(8, 4))

        # Snapshot button
        section_label("截圖 / 錄影")
        self.btn_snap = self._make_button(
            parent, "📷  截圖", "#2980b9", "#3498db", self._take_snapshot,
            state=tk.DISABLED
        )
        self.btn_snap.pack(fill=tk.X, pady=4)

        # Record button
        self.btn_record = self._make_button(
            parent, "⏺  開始錄影", "#8e44ad", "#9b59b6", self._toggle_recording,
            state=tk.DISABLED
        )
        self.btn_record.pack(fill=tk.X, pady=4)

        # Info
        section_label("即時數據")
        self.lbl_fps = tk.Label(parent, text="FPS:  --",
                                 fg="#cccccc", bg="#16213e", font=("Segoe UI", 9), anchor=tk.W)
        self.lbl_fps.pack(fill=tk.X)
        self.lbl_res = tk.Label(parent, text="解析度:  --",
                                 fg="#cccccc", bg="#16213e", font=("Segoe UI", 9), anchor=tk.W)
        self.lbl_res.pack(fill=tk.X)
        self.lbl_focus = tk.Label(parent, text="清晰度分數:  --",
                                 fg="#f39c12", bg="#16213e", font=("Segoe UI", 9, "bold"), anchor=tk.W)
        self.lbl_focus.pack(fill=tk.X)
        self.lbl_rec_time = tk.Label(parent, text="錄影時長:  --",
                                      fg="#e74c3c", bg="#16213e",
                                      font=("Segoe UI", 9, "bold"), anchor=tk.W)
        self.lbl_rec_time.pack(fill=tk.X)

        # Output folder button
        section_label("輸出資料夾")
        self._make_button(
            parent, "📁  開啟儲存資料夾", "#555577", "#6666aa", self._open_output_folder
        ).pack(fill=tk.X, pady=4)

    def _make_button(self, parent, text, bg, active_bg, command, state=tk.NORMAL):
        btn = tk.Button(
            parent, text=text, font=("Segoe UI", 10, "bold"),
            bg=bg, activebackground=active_bg,
            fg="white", activeforeground="white",
            relief=tk.FLAT, bd=0, padx=8, pady=8,
            cursor="hand2", state=state, command=command
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=active_bg))
        btn.bind("<Leave>", lambda e: btn.config(bg=bg) if btn["state"] != tk.DISABLED else None)
        return btn

    # ── Camera control ────────────────────────────────────────────────────────
    def _toggle_camera(self):
        if self.running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        idx = self.camera_index.get()
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # CAP_DSHOW for Windows USB cam
        if not cap.isOpened():
            messagebox.showerror("錯誤", f"無法開啟相機 (編號 {idx})\n請確認 USB 顯微鏡已連接。")
            return

        # 強制使用 MJPEG（大多數 USB 顯微鏡的原生格式），避免畫面破損
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # 清空緩衝區、只保留最新 1 幀，避免讀到舊的壞幀
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # 嘗試提高解析度（相機會自動退回支援的最高值，不會損毀畫面）
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        self.cap = cap
        self.running = True
        self.btn_connect.config(text="⏹  斷開相機", bg="#c0392b", activebackground="#e74c3c")
        self.btn_snap.config(state=tk.NORMAL)
        self.btn_record.config(state=tk.NORMAL)

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        self.actual_fps = fps
        self.lbl_res.config(text=f"解析度:  {w}×{h}")
        self.lbl_fps.config(text=f"FPS:  {fps:.0f}")
        self.status_var.set(f"● 已連接  相機 #{idx}  |  {w}×{h}")

        self._rec_start_time = None
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _stop_camera(self):
        self.running = False
        if self.recording:
            self._stop_recording()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_connect.config(text="▶  連接相機", bg="#27ae60", activebackground="#2ecc71")
        self.btn_snap.config(state=tk.DISABLED)
        self.btn_record.config(state=tk.DISABLED)
        self.lbl_fps.config(text="FPS:  --")
        self.lbl_res.config(text="解析度:  --")
        self.lbl_focus.config(text="清晰度分數:  --")
        self.lbl_rec_time.config(text="錄影時長:  --")
        self.canvas.delete("all")
        self.status_var.set("● 未連接相機")

    # ── Capture loop (background thread) ─────────────────────────────────────
    def _capture_loop(self):
        import time
        prev_time = time.time()
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            self.current_frame = frame.copy()

            # Write to video if recording
            if self.recording and self.video_writer:
                self.video_writer.write(frame)
                self.frame_count += 1

            # FPS calculation
            now = time.time()
            elapsed = now - prev_time
            if elapsed > 0:
                live_fps = 1.0 / elapsed
                self.lbl_fps.config(text=f"FPS:  {live_fps:.1f}")
            prev_time = now

            # Focus Measure (Variance of Laplacian)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            focus_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            self.lbl_focus.config(text=f"清晰度分數:  {focus_score:.0f}")

            # Update recording timer
            if self.recording and self._rec_start_time:
                rec_secs = int(time.time() - self._rec_start_time)
                h, m, s = rec_secs // 3600, (rec_secs % 3600) // 60, rec_secs % 60
                self.lbl_rec_time.config(text=f"⏺ 錄影中  {h:02d}:{m:02d}:{s:02d}")

            # Schedule UI update on main thread
            self.root.after(0, self._update_canvas, frame)

        self.root.after(0, self._stop_camera) if self.running else None

    def _update_canvas(self, frame):
        try:
            canvas_w = self.canvas.winfo_width()
            canvas_h = self.canvas.winfo_height()
            if canvas_w < 2 or canvas_h < 2:
                return
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail((canvas_w, canvas_h), Image.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            # Center on canvas
            x = canvas_w // 2
            y = canvas_h // 2
            self.canvas.create_image(x, y, anchor=tk.CENTER, image=photo)
            self.canvas.image = photo  # prevent GC
        except Exception:
            pass

    # ── Screenshot ────────────────────────────────────────────────────────────
    def _take_snapshot(self):
        if self.current_frame is None:
            messagebox.showwarning("提示", "尚未接收到影像。")
            return
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = os.path.join(OUTPUT_DIR, f"snapshot_{ts}.png")
        cv2.imwrite(filename, self.current_frame)
        self.status_var.set(f"📷 截圖已儲存：{os.path.basename(filename)}")

    # ── Recording ─────────────────────────────────────────────────────────────
    def _toggle_recording(self):
        if self.recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        import time
        if self.current_frame is None:
            messagebox.showwarning("提示", "尚未接收到影像。")
            return
        h, w = self.current_frame.shape[:2]
        fps = getattr(self, "actual_fps", 30) or 30
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(OUTPUT_DIR, f"video_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
        self.recording = True
        self.frame_count = 0
        self._rec_start_time = time.time()
        self._rec_filename = filename
        self.btn_record.config(text="⏹  停止錄影", bg="#c0392b", activebackground="#e74c3c")
        self.status_var.set(f"⏺ 錄影中：{os.path.basename(filename)}")

    def _stop_recording(self):
        self.recording = False
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        self.btn_record.config(text="⏺  開始錄影", bg="#8e44ad", activebackground="#9b59b6")
        self.lbl_rec_time.config(text="錄影時長:  --")
        fname = getattr(self, "_rec_filename", "")
        self.status_var.set(f"✅ 錄影已儲存：{os.path.basename(fname)}")

    # ── Utilities ─────────────────────────────────────────────────────────────
    def _open_output_folder(self):
        os.startfile(OUTPUT_DIR)

    def on_close(self):
        self._stop_camera()
        self.root.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = MicroscopeViewer(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
