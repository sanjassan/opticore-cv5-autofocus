"""
calibrate_xy_gui.py  ─  晶圓格線標定(精簡版,專為「歪片」設計)
═══════════════════════════════════════════════════════════════════════════════
只做你現在真正在做的事:
    1. 看即時畫面
    2. 連馬達(REMOTE)
    3. 用 X+Y 一起點動,沿著「斜的」die 列開到鄰居 die,對齊同一特徵
    4. 標記兩個「格線基底向量」(都用馬達步數表示):
         a = 原點 die → 行+1 鄰居 = (ax, ay) 步
         b = 原點 die → 列+1 鄰居 = (bx, by) 步
    5. 填 die 實際 pitch(X=8mm、Y=7mm)→ 自動算每軸 µm/step 與晶圓旋轉角
    6. 存檔

為什麼用「向量」而不是「某軸幾步」:
    晶圓擺歪時,從 die(0,0) 到 die(1,0) 不是只動 X,而是 X、Y 一起動才到得了。
    a、b 兩個向量同時包含 pitch + 旋轉,歪斜自動算進去(這就是對位轉換)。
    之後任一 die(格座標 u,v)的馬達位置 = 原點 + u·a + v·b。

注意:別和 main.py 同時開(搶相機/序列埠);馬達板實體 A4 要切 REMOTE。
"""

import os
import time
import json
import queue
import threading
import datetime
import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont

# Jetson 穩定性:在 import 相機模組前降解析度、關閉每幀清晰度計算
os.environ.setdefault("CAMERA_WIDTH", "1280")
os.environ.setdefault("CAMERA_HEIGHT", "720")
os.environ.setdefault("CAMERA_FPS", "15")
os.environ.setdefault("PREVIEW_MAX_WIDTH", "960")
os.environ.setdefault("FOCUS_EVERY_N_FRAMES", "100000")
try:
    import cv2
    cv2.setNumThreads(2)
except Exception:
    pass

from PIL import Image, ImageTk
from camera_core import scan_cameras, CameraManager, OUTPUT_DIR
import calibrate_xy as cal
import alignment

X_AXIS = "V5"            # 截圖介面:V5 = X
Y_AXIS = "V4"            # 截圖介面:V4 = Y
SPEED_MIN_US = 500       # V4/V5 速度下限;再小會失步
SPEED_SAFE_HINT = 1200   # 低於此提醒偏快


def solve_um_per_step(a, b, px_um, py_um):
    """
    由兩個格線向量 a=(ax,ay)、b=(bx,by)(馬達步)與實際 pitch(µm)解每軸 µm/step。
    假設馬達 X⊥Y、die 格 X⊥Y:
        (ax·sx)² + (ay·sy)² = px_um²
        (bx·sx)² + (by·sy)² = py_um²
    令 p=sx²、q=sy²,為線性方程組。回傳 (sx, sy) 或 None(退化)。
    """
    ax, ay = a
    bx, by = b
    A11, A12 = ax * ax, ay * ay
    A21, A22 = bx * bx, by * by
    det = A11 * A22 - A12 * A21
    if abs(det) < 1e-9:
        return None
    r1, r2 = px_um * px_um, py_um * py_um
    p = (r1 * A22 - r2 * A12) / det
    q = (A11 * r2 - A21 * r1) / det
    if p <= 0 or q <= 0:
        return None
    return (p ** 0.5, q ** 0.5)


class GridGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("晶圓格線標定")
        root.configure(bg="#1a1a2e")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(1000, max(700, sw - 40))
        h = min(680, max(420, sh - 80))
        root.geometry(f"{w}x{h}+{max(0,(sw-w)//2)}+{max(0,(sh-h)//2-20)}")
        root.minsize(640, 400)
        if sw <= 1280 or sh <= 800:
            try:
                root.attributes("-zoomed", True)
            except Exception:
                pass

        self.cam = CameraManager()
        self.mc = None
        self.jig = None

        self._frame_q = queue.Queue(maxsize=1)
        self._ui_q = queue.Queue()
        self._img_id = None
        self._busy = False
        self._cam_src = None
        self._last_frame_t = 0.0
        self._latest_raw = None   # 最新原始幀,供截圖用

        # 累積步數(一趟 die→die 移動,X、Y 同時累積)
        self._acc = {"X": 0, "Y": 0}
        self.vec_a = None      # (ax, ay) 行+1
        self.vec_b = None      # (bx, by) 列+1

        # 背隙(掉頭補償):每軸反向時前幾步是空走、不算位移
        self.backlash = {"X": 60, "Y": 150}
        self._last_dir = {"X": 0, "Y": 0}   # 上次該軸方向 +1/-1/0(偵測掉頭)

        self._build_ui()
        self.cam.on_frame = self._on_frame
        self.var_px.trace_add("write", lambda *_: self._update_results())
        self.var_py.trace_add("write", lambda *_: self._update_results())
        root.after(50, self._poll_render)
        root.after(50, self._poll_ui)
        root.after(1500, self._watchdog)

    # ── UI ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.f = tkfont.nametofont("TkDefaultFont").copy(); self.f.configure(size=10)
        self.fb = self.f.copy(); self.fb.configure(weight="bold")
        self.fs = self.f.copy(); self.fs.configure(size=9)

        main = tk.Frame(self.root, bg="#1a1a2e"); main.pack(fill=tk.BOTH, expand=True)

        # 左:即時畫面
        left = tk.Frame(main, bg="#0f0f23"); left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(left, bg="#0f0f23", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 右:控制(可捲動)
        outer = tk.Frame(main, bg="#16213e", width=330); outer.pack(side=tk.RIGHT, fill=tk.Y); outer.pack_propagate(False)
        cv = tk.Canvas(outer, bg="#16213e", highlightthickness=0, width=312)
        sb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=cv.yview)
        side = tk.Frame(cv, bg="#16213e", padx=10, pady=8)
        win = cv.create_window((0, 0), window=side, anchor=tk.NW, width=312)
        side.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>", lambda e: cv.itemconfig(win, width=e.width))
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)

        def wheel(e):
            cv.yview_scroll(-3 if getattr(e, "num", 0) == 4 else (3 if getattr(e, "num", 0) == 5 else int(-e.delta / 120)), "units")
        for wdg in (cv, side):
            wdg.bind("<MouseWheel>", wheel); wdg.bind("<Button-4>", wheel); wdg.bind("<Button-5>", wheel)

        def sec(t):
            tk.Label(side, text=t, font=self.fb, fg="#7eb8f7", bg="#16213e").pack(anchor=tk.W, pady=(8, 2))

        # 相機
        sec("① 相機")
        self.cams = scan_cameras()
        self.cam_cb = ttk.Combobox(side, state="readonly", values=[l for _, l in self.cams])
        self.cam_cb.pack(fill=tk.X)
        if self.cams:
            self.cam_cb.current(0)
        cam_row = tk.Frame(side, bg="#16213e"); cam_row.pack(fill=tk.X, pady=3)
        self.btn_cam = self._btn(cam_row, "連接相機", "#27ae60", self._toggle_cam)
        self.btn_cam.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self._btn(cam_row, "📷截圖", "#1a6b8a", self._snapshot).pack(side=tk.LEFT)

        # 馬達
        sec("② 馬達")
        self.lbl_mode = tk.Label(side, text="模式:--", font=self.f, fg="#cccccc", bg="#16213e", anchor=tk.W); self.lbl_mode.pack(fill=tk.X)
        self.btn_motor = self._btn(side, "連接馬達", "#2980b9", self._connect_motor); self.btn_motor.pack(fill=tk.X, pady=3)

        # 移動
        sec("③ 移動(沿斜的 die 列開)")
        self.var_speed = tk.StringVar(value=str(cal.SAFE_SPEED_US))
        self.var_jog = tk.StringVar(value="2")
        self._row(side, "速度 µs(大=慢=穩)", self.var_speed)
        self._row(side, "每次點動步數", self.var_jog)
        pad = tk.Frame(side, bg="#16213e"); pad.pack(pady=2)
        self._btn(pad, "Y+", "#34495e", lambda: self._jog("Y", True), width=5).grid(row=0, column=1, padx=2, pady=2)
        self._btn(pad, "◀ X−", "#34495e", lambda: self._jog("X", False), width=5).grid(row=1, column=0, padx=2, pady=2)
        self._btn(pad, "X+ ▶", "#34495e", lambda: self._jog("X", True), width=5).grid(row=1, column=2, padx=2, pady=2)
        self._btn(pad, "Y−", "#34495e", lambda: self._jog("Y", False), width=5).grid(row=2, column=1, padx=2, pady=2)
        self.lbl_acc = tk.Label(side, text="累積  X:0  Y:0 步", font=self.fb, fg="#f1c40f", bg="#16213e", anchor=tk.W); self.lbl_acc.pack(fill=tk.X)
        self._btn(side, "設為原點 / 歸零", "#7f8c8d", self._zero).pack(fill=tk.X, pady=2)

        # 標記向量
        sec("④ 標記格線向量")
        tk.Label(side, text="對齊原點 die → 開到行+1 鄰居 → 標 a;\n再開到列+1 鄰居 → 標 b",
                 font=self.fs, fg="#9fb3c8", bg="#16213e", justify=tk.LEFT).pack(anchor=tk.W)
        mk = tk.Frame(side, bg="#16213e"); mk.pack(fill=tk.X, pady=2)
        self._btn(mk, "標記 a(行+1)", "#16a085", lambda: self._mark("a")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._btn(mk, "標記 b(列+1)", "#16a085", lambda: self._mark("b")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self.lbl_ab = tk.Label(side, text="a:--  b:--", font=self.f, fg="#1abc9c", bg="#16213e", anchor=tk.W, justify=tk.LEFT); self.lbl_ab.pack(fill=tk.X)
        # 驗證:用算出來的向量自動開到「預測的下一顆」,你親眼看準不準
        self._btn(side, "驗證:預測下一顆並前往(用 a)", "#e67e22", lambda: self._predict_go("a")).pack(fill=tk.X, pady=(2, 0))
        self._btn(side, "驗證:預測下一顆並前往(用 b)", "#e67e22", lambda: self._predict_go("b")).pack(fill=tk.X, pady=(0, 2))

        # pitch + 結果
        sec("⑤ die pitch(mm)→ µm/step")
        self.var_px = tk.StringVar(value="8")
        self.var_py = tk.StringVar(value="7")
        self._row(side, "行間距 X pitch(mm)", self.var_px)
        self._row(side, "列間距 Y pitch(mm)", self.var_py)
        self.lbl_res = tk.Label(side, text="結果:標記 a、b 後顯示", font=self.f, fg="#2ecc71", bg="#16213e",
                                anchor=tk.W, justify=tk.LEFT, wraplength=300); self.lbl_res.pack(fill=tk.X, pady=(2, 0))

        # 背隙
        sec("⑥ 背隙(掉頭要補幾步)")
        tk.Label(side, text="自動量「反向後第幾步畫面才動」\n對焦 die 格線、速度≥1200µs 較穩",
                 font=self.fs, fg="#9fb3c8", bg="#16213e", justify=tk.LEFT).pack(anchor=tk.W)
        bl = tk.Frame(side, bg="#16213e"); bl.pack(fill=tk.X, pady=2)
        self._btn(bl, "量背隙 X", "#9b59b6", lambda: self._measure_backlash("X")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self._btn(bl, "量背隙 Y", "#9b59b6", lambda: self._measure_backlash("Y")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=1)
        self.lbl_bl = tk.Label(side, text="背隙  X:60 Y:150 步", font=self.f, fg="#bb8fce", bg="#16213e", anchor=tk.W); self.lbl_bl.pack(fill=tk.X)
        self.var_blx = tk.StringVar(value="60")
        self.var_bly = tk.StringVar(value="150")
        self._row(side, "手動 X 背隙(步)", self.var_blx)
        self._row(side, "手動 Y 背隙(步)", self.var_bly)
        self._btn(side, "套用背隙(手動)", "#6c3483", self._apply_manual_backlash).pack(fill=tk.X, pady=2)

        self._btn(side, "存檔 JSON", "#555577", self._save).pack(fill=tk.X, pady=6)

        # log
        self.log = tk.Text(self.root, height=4, bg="#0f0f23", fg="#cfd8e3", font=self.fs); self.log.pack(fill=tk.X, side=tk.BOTTOM)

    def _row(self, parent, label, var):
        r = tk.Frame(parent, bg="#16213e"); r.pack(fill=tk.X, pady=1)
        tk.Label(r, text=label, font=self.fs, fg="#cccccc", bg="#16213e", anchor=tk.W).pack(side=tk.LEFT)
        tk.Entry(r, textvariable=var, width=7, bg="#0f0f23", fg="#fff", insertbackground="#fff").pack(side=tk.RIGHT)

    def _btn(self, parent, text, bg, cmd, width=None):
        return tk.Button(parent, text=text, bg=bg, fg="white", font=self.f, activebackground=bg,
                         relief=tk.FLAT, command=cmd, padx=4, pady=4, width=width)

    # ── 相機 ────────────────────────────────────────────────────────────────
    def _toggle_cam(self):
        if self.cam.running:
            self.cam.stop(); self.btn_cam.config(text="連接相機", bg="#27ae60"); return
        if not self.cams:
            messagebox.showerror("相機", "找不到相機"); return
        self._cam_src = self.cams[max(0, self.cam_cb.current())][0]
        if self.cam.start(self._cam_src):
            self.btn_cam.config(text="斷開相機", bg="#c0392b")
            rw, rh = self.cam.resolution
            self._logln(f"相機已連接:{self._cam_src}  擷取 {rw}×{rh}  預覽≤960px")
        else:
            messagebox.showerror("相機", "開啟失敗")

    def _on_frame(self, frame, stats):
        self._last_frame_t = time.time()
        self._latest_raw = frame   # 保留最新原始幀
        try:
            if self._frame_q.full():
                self._frame_q.get_nowait()
            self._frame_q.put_nowait(frame)
        except (queue.Empty, queue.Full):
            pass

    def _poll_render(self):
        latest = None
        try:
            while True:
                latest = self._frame_q.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._draw(latest)
        self.root.after(33, self._poll_render)

    def _draw(self, frame):
        try:
            fh, fw = frame.shape[:2]
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw < 4 or ch < 4:
                return
            scale = min(cw / fw, ch / fh)
            tw, th = max(1, int(fw * scale)), max(1, int(fh * scale))
            disp = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            # 中心十字準星(用來對齊同一特徵)
            cx, cy = tw // 2, th // 2
            cv2.line(disp, (cx - 20, cy), (cx + 20, cy), (0, 220, 255), 1)
            cv2.line(disp, (cx, cy - 20), (cx, cy + 20), (0, 220, 255), 1)
            cv2.circle(disp, (cx, cy), 6, (0, 220, 255), 1)
            # 疊加:相機解析度(左上)
            cv2.putText(disp, f"{fw}x{fh}px", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
            # 疊加:100px 比例尺(左下)
            bar_y = th - 10
            cv2.line(disp, (10, bar_y), (110, bar_y), (0, 220, 255), 2)
            cv2.line(disp, (10, bar_y - 4), (10, bar_y + 4), (0, 220, 255), 1)
            cv2.line(disp, (110, bar_y - 4), (110, bar_y + 4), (0, 220, 255), 1)
            cv2.putText(disp, "100 px", (115, bar_y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
            # 疊加:目前累積步數(左下第二行)
            cv2.putText(disp, f"acc X:{self._acc['X']} Y:{self._acc['Y']}",
                        (8, th - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            if self._img_id is None:
                self._img_id = self.canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=photo)
            else:
                self.canvas.coords(self._img_id, cw // 2, ch // 2)
                self.canvas.itemconfig(self._img_id, image=photo)
            self.canvas.image = photo
        except Exception:
            pass

    def _snapshot(self):
        """截取當前幀(全解析度原圖),疊上十字+資訊,存到 captures/。"""
        frame = self._latest_raw
        if frame is None:
            messagebox.showinfo("截圖", "尚未收到畫面,請先連接相機"); return
        img = frame.copy()
        fh, fw = img.shape[:2]
        cx, cy = fw // 2, fh // 2
        # 十字準星
        cv2.line(img, (cx - 30, cy), (cx + 30, cy), (0, 220, 255), 1)
        cv2.line(img, (cx, cy - 30), (cx, cy + 30), (0, 220, 255), 1)
        cv2.circle(img, (cx, cy), 8, (0, 220, 255), 1)
        # 資訊疊加
        cv2.putText(img, f"{fw}x{fh}px", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"acc X:{self._acc['X']} Y:{self._acc['Y']}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 1, cv2.LINE_AA)
        bl_x = self.backlash.get("X", "--"); bl_y = self.backlash.get("Y", "--")
        cv2.putText(img, f"backlash X:{bl_x} Y:{bl_y}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 150, 255), 1, cv2.LINE_AA)
        if self.vec_a:
            cv2.putText(img, f"a={self.vec_a}", (10, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 150), 1, cv2.LINE_AA)
        if self.vec_b:
            cv2.putText(img, f"b={self.vec_b}", (10, 112),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 150), 1, cv2.LINE_AA)
        # 100px 比例尺
        cv2.line(img, (10, fh - 14), (110, fh - 14), (0, 220, 255), 2)
        cv2.putText(img, "100px", (115, fh - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
        # 存檔
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(OUTPUT_DIR, f"snap_{ts}.png")
        cv2.imwrite(out, img)
        # 另存「乾淨原圖」(無十字/文字疊加)供 template matching 使用
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"snap_{ts}_raw.png"), frame)
        # 存 JSON sidecar(讓我讀取當時狀態)
        meta = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "frame_px": [fw, fh], "acc": dict(self._acc),
            "vec_a": self.vec_a, "vec_b": self.vec_b,
            "backlash": {k: v for k, v in self.backlash.items()},
        }
        with open(out.replace(".png", ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        self._logln(f"截圖已存:{out}")
        messagebox.showinfo("截圖", f"已存:\n{out}")

    def _watchdog(self):
        try:
            if self.cam.running and self._cam_src and self._last_frame_t > 0:
                if time.time() - self._last_frame_t > 3.0 and not self._busy:
                    self._logln("⚠️ 畫面停住,嘗試重連相機…")
                    self.cam.stop()
                    if self.cam.start(self._cam_src):
                        self._last_frame_t = time.time(); self._logln("相機已重連。")
        finally:
            self.root.after(1500, self._watchdog)

    # ── 馬達 ────────────────────────────────────────────────────────────────
    def _connect_motor(self):
        try:
            self.mc = cal.build_motor(dry_run=False)
        except Exception as e:
            messagebox.showerror("馬達", f"連線失敗:{e}"); return
        mode = "?"
        try:
            mode = self.mc.get_control_mode()
        except Exception:
            pass
        self.jig = cal.MotorJig(self.mc, dry_run=False)
        self.lbl_mode.config(text=f"模式:{mode}", fg="#2ecc71" if mode == "LOCAL" else "#f1c40f")
        self._logln(f"馬達已連接,模式={mode}")

    def _read_speed(self):
        try:
            sp = int(float(self.var_speed.get()))
        except ValueError:
            messagebox.showerror("速度", "速度需為數字"); return None
        if sp < SPEED_MIN_US:
            messagebox.showerror("速度過快", f"不可低於 {SPEED_MIN_US}µs(會失步)"); return None
        if sp < SPEED_SAFE_HINT and not messagebox.askyesno("偏快", f"{sp}µs 偏快可能失步,繼續?"):
            return None
        return sp

    # ── 點動 + 累積 ──────────────────────────────────────────────────────────
    def _jog(self, axis_label, forward):
        if self._busy:
            return
        if not self.cam.running or self.jig is None:
            messagebox.showerror("尚未就緒", "請先連接相機與馬達"); return
        sp = self._read_speed()
        if sp is None:
            return
        try:
            n = int(self.var_jog.get())
        except ValueError:
            messagebox.showerror("步數", "點動步數需為整數"); return
        if n <= 0:
            return
        self.jig.speed_us = sp
        axis_name = X_AXIS if axis_label == "X" else Y_AXIS

        # 掉頭偵測:反向時自動補背隙步數(馬達多送,但累積器只算真實位移)
        newdir = 1 if forward else -1
        reversed_axis = self._last_dir[axis_label] != 0 and self._last_dir[axis_label] != newdir
        self._last_dir[axis_label] = newdir

        bl = self.backlash.get(axis_label) or 0
        cmd_steps = n  # 實際送給馬達的步數
        if reversed_axis:
            if bl > 0:
                cmd_steps = n + bl
                self._logln(f"↩ {axis_label} 反向:補背隙 {bl} 步 → 送 {cmd_steps} 步,累積仍 ±{n}")
            else:
                self._logln(f"⚠️ {axis_label} 反向但背隙未設定,請先填背隙值")

        self._busy = True

        def work():
            ok = self.jig.step(axis_name, cmd_steps, forward=forward)
            if ok:
                self._acc[axis_label] += (n if forward else -n)   # 只記真實位移
                self._post(self._refresh_acc)
            else:
                self._post(lambda: self._logln(f"點動 {axis_label} 失敗:{self.jig.last_error}"))
            self._post(lambda: setattr(self, "_busy", False))
        threading.Thread(target=work, daemon=True).start()

    def _refresh_acc(self):
        self.lbl_acc.config(text=f"累積  X:{self._acc['X']}  Y:{self._acc['Y']} 步")

    def _measure_backlash(self, axis_label):
        """視覺量背隙:試走診斷 → 預載 → 反向逐步偵測。"""
        if self._busy:
            return
        if not self.cam.running or self.jig is None:
            messagebox.showerror("尚未就緒", "請先連接相機與馬達"); return
        sp = self._read_speed()
        if sp is None:
            return
        self.jig.speed_us = sp
        axis_name = X_AXIS if axis_label == "X" else Y_AXIS
        self._busy = True
        self._logln(f"── 量背隙 {axis_label}({axis_name}) @ {sp}µs ──")

        def work():
            try:
                res = cal.measure_backlash_visual(
                    self.cam, self.jig, axis_name, log=self._logasync)
                self._last_dir[axis_label] = 1
                if res.get("ok"):
                    n = res["backlash_steps"]
                    self.backlash[axis_label] = n
                    self._post(lambda: self._logln(f"背隙 {axis_label} ≈ {n} 步"))
                else:
                    self._post(lambda: self._logln(f"背隙 {axis_label} 失敗: {res.get('error', '?')}"))
                self._post(self._refresh_bl)
            finally:
                self._busy = False
        threading.Thread(target=work, daemon=True).start()

    def _apply_manual_backlash(self):
        for label, var in (("X", self.var_blx), ("Y", self.var_bly)):
            s = var.get().strip()
            if not s:
                continue
            try:
                n = int(float(s))
                if n < 0:
                    raise ValueError
                self.backlash[label] = n
                self._logln(f"手動設定背隙 {label} = {n} 步")
            except ValueError:
                messagebox.showerror("背隙", f"{label} 需為 ≥0 的整數"); return
        self._refresh_bl()

    def _refresh_bl(self):
        x = self.backlash["X"]; y = self.backlash["Y"]
        self.lbl_bl.config(text=f"背隙  X:{x if x is not None else '--'} Y:{y if y is not None else '--'} 步")

    def _zero(self):
        self._acc = {"X": 0, "Y": 0}; self._refresh_acc()

    def _mark(self, which):
        if self._acc["X"] == 0 and self._acc["Y"] == 0:
            messagebox.showinfo("標記", "累積步數為 0,請先點動到鄰居 die 對齊再標記"); return
        vec = (self._acc["X"], self._acc["Y"])
        if which == "a":
            self.vec_a = vec
        else:
            self.vec_b = vec
        self._logln(f"標記 {which} = {vec} 步")
        self._zero()
        self._update_ab_label()
        self._update_results()

    def _predict_go(self, which):
        """用已標記的向量(a 或 b)預測下一顆 die,自動開過去,讓使用者親眼驗證準不準。"""
        vec = self.vec_a if which == "a" else self.vec_b
        if not vec:
            messagebox.showinfo("驗證", f"請先標記 {which} 向量再驗證"); return
        if self._busy or not self.cam.running or self.jig is None:
            messagebox.showerror("尚未就緒", "請先連接相機與馬達,且勿在忙碌中"); return
        sp = self._read_speed()
        if sp is None:
            return
        self.jig.speed_us = sp
        dx, dy = vec
        bl = {k: (self.backlash.get(k) or 0) for k in ("X", "Y")}
        cmds, newdir = alignment.plan_move(dx, dy, self._last_dir, bl)
        self._logln(f"預測下一顆({which}):向量=({dx},{dy})  指令(含補背隙)={cmds}")
        self._busy = True

        def work():
            ok = True
            for axis, n, fwd in cmds:
                axis_name = X_AXIS if axis == "X" else Y_AXIS
                if not self.jig.step(axis_name, n, forward=fwd):
                    self._post(lambda a=axis: self._logln(f"  {a} 移動失敗:{self.jig.last_error}")); ok = False; break
            self._last_dir = newdir
            if ok:
                self._post(lambda: self._logln("→ 已到『預測位置』。看十字中央是不是正好對齊那顆 die?"))
                self._post(lambda: messagebox.showinfo("驗證",
                    "已開到模型預測的下一顆 die。\n請看畫面十字中央:\n"
                    "• 正好對齊 → 模型正確,可以信。\n"
                    "• 偏掉 → 偏多少就是誤差,告訴我或多量幾顆校正。"))
            self._post(lambda: setattr(self, "_busy", False))
        threading.Thread(target=work, daemon=True).start()

    def _update_ab_label(self):
        a = f"({self.vec_a[0]},{self.vec_a[1]})" if self.vec_a else "--"
        b = f"({self.vec_b[0]},{self.vec_b[1]})" if self.vec_b else "--"
        self.lbl_ab.config(text=f"a(行+1):{a}  b(列+1):{b}")

    def _update_results(self):
        if not (self.vec_a and self.vec_b):
            return
        try:
            px_um = float(self.var_px.get()) * 1000.0
            py_um = float(self.var_py.get()) * 1000.0
        except ValueError:
            return
        sol = solve_um_per_step(self.vec_a, self.vec_b, px_um, py_um)
        ax, ay = self.vec_a
        import math
        # 晶圓旋轉角:以 a 向量(行方向)在馬達座標的角度近似
        if sol:
            sx, sy = sol
            theta = math.degrees(math.atan2(ay * sy, ax * sx))
            self.lbl_res.config(
                text=(f"X 馬達:{sx:.2f} µm/step\n"
                      f"Y 馬達:{sy:.2f} µm/step\n"
                      f"晶圓旋轉 θ≈{theta:.1f}°\n"
                      f"a={self.vec_a}  b={self.vec_b}"))
        else:
            self.lbl_res.config(text="a、b 退化(可能共線或其一為 0),請重量")

    # ── 佇列/log ────────────────────────────────────────────────────────────
    def _post(self, fn):
        self._ui_q.put(fn)

    def _poll_ui(self):
        try:
            while True:
                self._ui_q.get_nowait()()
        except queue.Empty:
            pass
        except Exception:
            pass
        self.root.after(50, self._poll_ui)

    def _logln(self, msg):
        self.log.insert(tk.END, msg + "\n"); self.log.see(tk.END)

    def _logasync(self, msg):
        self._post(lambda: self._logln(msg))

    def _save(self):
        if not (self.vec_a and self.vec_b):
            messagebox.showinfo("存檔", "請先標記 a、b"); return
        try:
            px = float(self.var_px.get()); py = float(self.var_py.get())
        except ValueError:
            px = py = None
        sol = solve_um_per_step(self.vec_a, self.vec_b, (px or 0) * 1000, (py or 0) * 1000) if px and py else None
        data = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "vec_a_steps": self.vec_a, "vec_b_steps": self.vec_b,
            "die_pitch_x_mm": px, "die_pitch_y_mm": py,
            "x_um_per_step": sol[0] if sol else None,
            "y_um_per_step": sol[1] if sol else None,
            "backlash_x_steps": self.backlash["X"],
            "backlash_y_steps": self.backlash["Y"],
            "x_axis": X_AXIS, "y_axis": Y_AXIS,
        }
        out = os.path.join(OUTPUT_DIR, f"grid_calib_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        self._logln(f"已存檔:{out}")
        messagebox.showinfo("存檔", f"已存:\n{out}")

    def on_close(self):
        try:
            if self.mc:
                self.mc.stop_all(); self.mc.disconnect()
        except Exception:
            pass
        self.cam.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = GridGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
