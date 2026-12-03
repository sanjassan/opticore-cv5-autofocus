"""
nmos_scan.py  ─  一個區域 5×5 NMOS 的逐顆掃描(相機閉環,抗晶圓歪斜)
═══════════════════════════════════════════════════════════════════════
重用 wafer_align 的移動(換向才補背隙)+ 模板比對。

對付「晶圓歪」用兩層:
  1. 教導實際間距向量:你示範「右一格 / 下一格」走幾步,
     斜角自動包進向量(整片陣列斜角一致,量一次就準)。
  2. 每顆相機對中:走到位後比對 NMOS 樣板,量偏移→換算步數→拉回正中,
     殘差/掉步當場修掉,誤差不累積。

操作流程(右側面板由上到下):
  ① 連相機 → 連馬達
  ② 點動(ijkl)把第一顆 NMOS(左上角)對到十字 → 「設樣板+原點」
  ③ 點動到右邊一顆 → 「記錄 右一格」;回原點 → 點動到下面一顆 → 「記錄 下一格」
  ④ 「校正 像素↔步數」(動一下,建立相機-馬達對應,給對中用)
  ⑤ 「🎯 對中一次」先測對中有沒有效(關鍵驗證點)
  ⑥ 「▶ 掃描 5×5」蛇行掃完 25 顆,每顆對中+拍照,存到 nmos_scan_out/
"""

import os, time, json, queue, threading, datetime
import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont
import numpy as np

os.environ.setdefault("CAMERA_WIDTH", "640")
os.environ.setdefault("CAMERA_HEIGHT", "480")
os.environ.setdefault("CAMERA_FPS", "8")
os.environ.setdefault("PREVIEW_MAX_WIDTH", "480")
os.environ.setdefault("PREVIEW_UI_HZ", "10")
os.environ.setdefault("CAMERA_GRAB_FLUSH", "0")
os.environ.setdefault("FOCUS_EVERY_N_FRAMES", "100000")
try:
    import cv2; cv2.setNumThreads(2)
except Exception:
    pass
from PIL import Image, ImageTk

from camera_core import CameraManager, OUTPUT_DIR, scan_cameras
import calibrate_xy as cal
import wafer_align as wa          # 重用 Aligner / find_template / _gray / _prep

OUT_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "nmos_scan_out")

GRID_N        = 5        # 每個區域 5×5
TEMPLATE_HALF = 90       # NMOS 樣板半徑(px),依實際 NMOS 大小可調
MATCH_THRESH  = 0.45     # 比對分數門檻
CENTER_TOL    = 8        # 對中容差(px)
CENTER_ITER   = 5        # 對中最大迭代
JAC_STEP      = 200      # 校正像素↔步數時每軸移動步數(>背隙,單向進接已消背隙)
PROC_MAX_W    = 480      # 預覽/比對用寬度(與 PREVIEW_MAX_WIDTH 一致)
MATCH_SCALE   = 0.5      # 模板比對時再縮一半 → 快 4 倍(精度足夠,容差 8px)


def _match(frame_gray, template_raw):
    """縮小後做 CLAHE + 模板比對,回傳 (dx,dy,score)(已換回原尺度像素)。"""
    fs = cv2.resize(frame_gray, None, fx=MATCH_SCALE, fy=MATCH_SCALE,
                    interpolation=cv2.INTER_AREA)
    ts = cv2.resize(template_raw, None, fx=MATCH_SCALE, fy=MATCH_SCALE,
                    interpolation=cv2.INTER_AREA)
    fs = wa._prep(fs); ts = wa._prep(ts)
    res = cv2.matchTemplate(fs, ts, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    th, tw = ts.shape; fh, fw = fs.shape
    dx = (mx + tw // 2 - fw // 2) / MATCH_SCALE
    dy = (my + th // 2 - fh // 2) / MATCH_SCALE
    return dx, dy, float(score)


class NmosScanner:
    """純邏輯:對中、量間距、掃描。movement 用 wafer_align.Aligner(單向進接)。"""

    def __init__(self, aligner, get_frame_fn, log=print):
        self.al   = aligner
        self.getf = get_frame_fn
        self.log  = log
        self.template = None          # 對中用 NMOS 樣板(CLAHE 後灰階)
        self.J = None                 # 2×2 像素/步 Jacobian
        self.vec_right = None         # 右一格的步數(含斜角)
        self.vec_down  = None         # 下一格的步數

    # ── 影像 ──────────────────────────────────────────────────────────────────
    def _frame(self):
        f = self.getf()
        if f is None:
            raise RuntimeError("尚無畫面")
        return f

    def set_template(self):
        """把目前畫面中央裁成 NMOS 樣板(存原圖,比對時才縮放),並設原點。"""
        g = wa._gray(self._frame())
        self.template = wa._crop_center(g, TEMPLATE_HALF)   # 原尺度,不先 CLAHE
        self.al.acc = {"X": 0, "Y": 0}
        self.al.last_dir = {"X": 0, "Y": 0}
        self.log("✓ 已設 NMOS 樣板 + 原點(0,0)")

    def _find(self):
        """回傳目前畫面中 NMOS 相對中心的 (dx,dy,score)(縮放加速)。"""
        return _match(wa._gray(self._frame()), self.template)

    # ── 像素↔步數 校正(Jacobian)───────────────────────────────────────────────
    def calibrate_axes(self):
        """各動 JAC_STEP 步,用相位相關量影像位移,建立 2×2 像素/步矩陣。"""
        cols = []
        for axis, (dx, dy) in (("X", (JAC_STEP, 0)), ("Y", (0, JAC_STEP))):
            f1 = cal._center_roi_gray(self._frame())
            self.al.move_by(dx, dy)
            time.sleep(0.4)
            f2 = cal._center_roi_gray(self._frame())
            self.al.move_by(-dx, -dy)            # 換向時自動補背隙
            time.sleep(0.4)
            sx, sy, resp = cal.measure_shift(f1, f2)
            cols.append([sx / JAC_STEP, sy / JAC_STEP])
            self.log(f"  {axis}軸: 影像位移 ({sx:+.1f},{sy:+.1f})px / {JAC_STEP}步 (信賴{resp:.2f})")
        self.J = np.array(cols, dtype=float).T   # J @ [dX,dY]steps = [dpx_x,dpx_y]
        det = float(np.linalg.det(self.J))
        if abs(det) < 1e-4:
            raise RuntimeError(f"座標校正退化(det={det:.5f}),確認馬達有動、畫面有紋理")
        self.log(f"✓ 像素↔步數校正完成 (det={det:.4f})")

    def _px_to_steps(self, dx_px, dy_px):
        v, *_ = np.linalg.lstsq(self.J, np.array([dx_px, dy_px], float), rcond=None)
        return v[0], v[1]

    # ── 對中 ──────────────────────────────────────────────────────────────────
    def center(self, tol=CENTER_TOL, max_iter=CENTER_ITER):
        """把畫面中的 NMOS 拉到正中。回傳 (ok, score, final_offset_px)。"""
        if self.template is None or self.J is None:
            raise RuntimeError("尚未設樣板或未校正座標")
        last = (0, 0)
        for i in range(max_iter):
            time.sleep(0.15)
            dx, dy, score = self._find()
            last = (dx, dy)
            if score < MATCH_THRESH:
                return False, score, last
            if abs(dx) < tol and abs(dy) < tol:
                return True, score, last
            # NMOS 在 (dx,dy);要把影像移動 -(dx,dy) → 步數 = J⁻¹·(-offset)
            sX, sY = self._px_to_steps(-dx, -dy)
            self.al.move_by(sX, sY)
        return True, score, last   # 迭代用完也算完成(已盡量靠近)

    # ── 量間距(教導,長基線除以格數 → 精度高)────────────────────────────────────
    def record_right(self, cells=1):
        cells = max(1, int(cells))
        self.vec_right = [self.al.acc["X"] / cells, self.al.acc["Y"] / cells]
        self.log(f"✓ vec_right = ({self.vec_right[0]:.1f},{self.vec_right[1]:.1f}) 步/格"
                 f"(走了 {cells} 格,累積 {self.al.acc['X']},{self.al.acc['Y']})")

    def record_down(self, cells=1):
        cells = max(1, int(cells))
        self.vec_down = [self.al.acc["X"] / cells, self.al.acc["Y"] / cells]
        self.log(f"✓ vec_down = ({self.vec_down[0]:.1f},{self.vec_down[1]:.1f}) 步/格"
                 f"(走了 {cells} 格,累積 {self.al.acc['X']},{self.al.acc['Y']})")

    def goto_origin(self):
        self.al.move_to(0, 0)

    # ── 掃描 5×5 / 單排 ───────────────────────────────────────────────────────
    def _visit_die(self, r, c, region_name, save_dir, capture_fn):
        """走到 (r,c) → 相機對中(含上下微調) → 拍照。回傳 (ok, score, offset)。"""
        ax, ay = self.vec_right
        bx, by = self.vec_down
        tx = c * ax + r * bx
        ty = c * ay + r * by
        self.al.move_to(tx, ty)
        time.sleep(0.25)
        ok, score, off = self.center()
        status = "✓" if ok else "⚠️低分"
        self.log(f"  [{r},{c}] {status} score={score:.2f} 殘差=({off[0]:+.0f},{off[1]:+.0f})px")
        time.sleep(0.1)
        path = os.path.join(save_dir, f"{region_name}_r{r}_c{c}.png")
        capture_fn(path)
        return ok, score, off

    def scan_row(self, region_name, row, ncol, save_dir, capture_fn, stop_flag):
        """
        掃一整排(晶圓歪時靠 vec_right 的 Y 分量走斜線 + 每顆 center() 上下微調)。
        row: 第幾排(0=最上排); ncol: 這排幾顆。
        """
        if not (self.vec_right and self.vec_down):
            raise RuntimeError("尚未記錄 右一格 / 下一格")
        os.makedirs(save_dir, exist_ok=True)
        n = 0
        self.log(f"▶ 掃第 {row} 排,共 {ncol} 顆(估計位+相機對中)")
        for c in range(ncol):
            if stop_flag():
                self.log("⏹ 掃描中止")
                return n
            self._visit_die(row, c, region_name, save_dir, capture_fn)
            n += 1
        return n

    def scan(self, region_name, save_dir, capture_fn, stop_flag):
        """
        蛇行掃描 5×5。每顆:走到估計位 → 相機對中 → 拍照。
        capture_fn(path):把目前畫面存到 path。stop_flag():回 True 則中止。
        回傳已拍張數。
        """
        if not (self.vec_right and self.vec_down):
            raise RuntimeError("尚未記錄 右一格 / 下一格")
        os.makedirs(save_dir, exist_ok=True)
        n = 0
        for r in range(GRID_N):
            cols = range(GRID_N) if r % 2 == 0 else range(GRID_N - 1, -1, -1)
            for c in cols:
                if stop_flag():
                    self.log("⏹ 掃描中止"); return n
                self._visit_die(r, c, region_name, save_dir, capture_fn)
                n += 1
        return n


# ── GUI ────────────────────────────────────────────────────────────────────────
class ScanGUI:
    def __init__(self, root):
        self.root = root
        root.title("NMOS 區域掃描 (5×5)")
        root.configure(bg="#1a1a2e")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(940, max(700, sw - 40))
        h = min(680, max(480, sh - 60))
        root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
        root.minsize(680, 480)
        if sw <= 1366 or sh <= 800:
            try:
                root.attributes("-zoomed", True)
            except Exception:
                pass

        self.cam = CameraManager()
        self.mc = None; self.jig = None
        self.al = None; self.sc = None
        self._raw = None
        self._q = queue.Queue(maxsize=1)
        self._uiq = queue.Queue()
        self._img_id = None
        self._busy = False
        self._cam_src = None
        self._stop = False
        self._region_var = None
        self._overlay = None     # (dx,dy,score)

        self._build()
        self.cam.on_frame = self._on_frame
        root.after(100, self._poll_render)
        root.after(50, self._poll_ui)

    # ---- UI ----
    def _build(self):
        f = tkfont.nametofont("TkDefaultFont").copy(); f.configure(size=10)
        fb = f.copy(); fb.configure(weight="bold")
        fs = f.copy(); fs.configure(size=9)
        main = tk.Frame(self.root, bg="#1a1a2e"); main.pack(fill=tk.BOTH, expand=True)
        left = tk.Frame(main, bg="#0f0f23")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.canvas = tk.Canvas(left, bg="#0f0f23", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        right = tk.Frame(main, bg="#16213e", width=320)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        side_cv = tk.Canvas(right, bg="#16213e", highlightthickness=0, width=302)
        side_sb = ttk.Scrollbar(right, orient=tk.VERTICAL, command=side_cv.yview)
        side = tk.Frame(side_cv, bg="#16213e", padx=10, pady=6)
        side_win = side_cv.create_window((0, 0), window=side, anchor=tk.NW, width=302)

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

        def sec(t): tk.Label(side, text=t, font=fb, fg="#7eb8f7", bg="#16213e").pack(anchor=tk.W, pady=(8,2))
        def btn(t, bg, cmd):
            b = tk.Button(side, text=t, bg=bg, fg="white", font=f, relief=tk.FLAT,
                          activebackground=bg, command=cmd, padx=4, pady=4)
            b.pack(fill=tk.X, pady=2); return b

        sec("① 相機 / 馬達")
        cams = scan_cameras()
        self._cam_cb = ttk.Combobox(side, state="readonly", values=[l for _, l in cams])
        self._cam_cb.pack(fill=tk.X)
        if cams: self._cam_cb.current(0)
        self._cams = cams
        self._btn_cam = btn("連接相機", "#27ae60", self._toggle_cam)
        self._lbl_mode = tk.Label(side, text="馬達:--", font=fs, fg="#ccc", bg="#16213e", anchor=tk.W)
        self._lbl_mode.pack(fill=tk.X)
        btn("連接馬達", "#2980b9", self._connect_motor)

        sec("② 點動 (Y背隙150 / X背隙60)")
        jr = tk.Frame(side, bg="#16213e"); jr.pack(fill=tk.X)
        tk.Label(jr, text="步數", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        self._step_var = tk.StringVar(value="20")
        tk.Entry(jr, textvariable=self._step_var, width=6, font=f).pack(side=tk.LEFT, padx=4)
        pad = tk.Frame(side, bg="#16213e"); pad.pack(pady=2)
        for label, arrow, mxy, r, c in [
            ("Y+", "↑", (0, 1), 0, 1), ("X-", "←", (-1, 0), 1, 0),
            ("X+", "→", (1, 0), 1, 2), ("Y-", "↓", (0, -1), 2, 1)]:
            mx, my = mxy
            tk.Button(pad, text=f"{arrow}{label}", bg="#2c3e60", fg="white", font=fb, width=5,
                      relief=tk.FLAT, command=lambda mx=mx, my=my: self._jog(mx, my)).grid(
                row=r, column=c, padx=2, pady=2)
        for d in wa.JOG_DIRS.values():
            mx, my = d[2]
            self.root.bind(f"<KeyPress-{d[0].lower()}>",
                           lambda e, mx=mx, my=my: self._jog_key(mx, my))
        tk.Label(side, text="I/K=Y上下  J/L=X左右(回原點為單向進接)",
                 font=fs, fg="#6b7a99", bg="#16213e").pack(anchor=tk.W)
        self._lbl_acc = tk.Label(side, text="acc: X 0  Y 0", font=fs, fg="#f1c40f", bg="#16213e", anchor=tk.W)
        self._lbl_acc.pack(fill=tk.X)

        sec("③ 教導(對第一顆後)")
        btn("設樣板 + 原點", "#16a085", self._set_template)
        cr = tk.Frame(side, bg="#16213e"); cr.pack(fill=tk.X)
        tk.Label(cr, text="走了幾格", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        self._cells_var = tk.StringVar(value="4")   # 5×5 建議走到底排第5顆=4格
        tk.Entry(cr, textvariable=self._cells_var, width=5, font=f).pack(side=tk.LEFT, padx=4)
        tk.Label(side, text="(走到該排/列最後一顆再記錄,精度較高)",
                 font=fs, fg="#6b7a99", bg="#16213e").pack(anchor=tk.W)
        btn("記錄 右向 vec_right", "#27ae60", self._rec_right)
        btn("回原點", "#7f8c8d", self._goto_origin)
        btn("記錄 下向 vec_down", "#27ae60", self._rec_down)

        sec("④ 校正 + 驗證")
        btn("校正 像素↔步數", "#2980b9", self._calib)
        btn("🎯 對中一次(驗證)", "#8e44ad", self._center_once)
        self._btn_live = btn("🔍 持續比對", "#8e44ad", self._toggle_live)
        self._live = False

        sec("⑤ 掃描")
        tk.Label(side, text="晶圓歪:vec_right 含上下分量;\n每顆自動 center() 微調",
                 font=fs, fg="#6b7a99", bg="#16213e", justify=tk.LEFT).pack(anchor=tk.W)
        rr = tk.Frame(side, bg="#16213e"); rr.pack(fill=tk.X)
        tk.Label(rr, text="區域名", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        self._region_var = tk.StringVar(value="R1")
        tk.Entry(rr, textvariable=self._region_var, width=8, font=f).pack(side=tk.LEFT, padx=4)
        sr = tk.Frame(side, bg="#16213e"); sr.pack(fill=tk.X, pady=2)
        tk.Label(sr, text="第幾排", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        self._row_var = tk.StringVar(value="0")
        tk.Entry(sr, textvariable=self._row_var, width=4, font=f).pack(side=tk.LEFT, padx=4)
        tk.Label(sr, text="每排顆數", font=fs, fg="#9fb3c8", bg="#16213e").pack(side=tk.LEFT)
        self._ncol_var = tk.StringVar(value="5")
        tk.Entry(sr, textvariable=self._ncol_var, width=4, font=f).pack(side=tk.LEFT, padx=4)
        btn("▶ 掃描一整排", "#e67e22", self._scan_row)
        self._btn_scan = btn("▶ 掃描 5×5", "#d35400", self._scan)
        btn("⏹ 停止", "#c0392b", self._stop_scan)

        self._log = tk.Text(self.root, height=4, bg="#0f0f23", fg="#cfd8e3", font=fs)
        self._log.pack(fill=tk.X, side=tk.BOTTOM)

    # ---- camera ----
    def _toggle_cam(self):
        if self.cam.running:
            self.cam.stop(); self._btn_cam.config(text="連接相機", bg="#27ae60"); return
        if not self._cams: messagebox.showerror("相機","找不到相機"); return
        src = self._cams[max(0,self._cam_cb.current())][0]; self._cam_src = src
        if self.cam.start(src):
            self._btn_cam.config(text="斷開相機", bg="#c0392b")
            rw, rh = self.cam.resolution
            self._logln(f"相機已連:{src}  擷取 {rw}×{rh}  預覽≤480px @10Hz")
        else: messagebox.showerror("相機","開啟失敗")

    def _on_frame(self, frame, stats):
        # camera_core 已縮放;若仍偏大再壓到 PROC_MAX_W
        h, w = frame.shape[:2]
        if w > PROC_MAX_W:
            s = PROC_MAX_W / w
            frame = cv2.resize(frame, (PROC_MAX_W, int(h * s)), interpolation=cv2.INTER_AREA)
        self._raw = frame
        try:
            if self._q.full():
                self._q.get_nowait()
            self._q.put_nowait(frame)
        except (queue.Empty, queue.Full):
            pass

    def _poll_render(self):
        latest = None
        try:
            while True: latest = self._q.get_nowait()
        except queue.Empty: pass
        if latest is not None: self._draw(latest)
        self.root.after(100, self._poll_render)

    def _draw(self, frame):
        try:
            fh, fw = frame.shape[:2]
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if cw < 4 or ch < 4:
                return
            s = min(cw / fw, ch / fh)
            tw, th = max(1, int(fw * s)), max(1, int(fh * s))
            if tw != fw or th != fh:
                disp = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
            else:
                disp = frame
            cx, cy = tw // 2, th // 2
            cv2.line(disp, (cx - 20, cy), (cx + 20, cy), (0, 220, 255), 1)
            cv2.line(disp, (cx, cy - 20), (cx, cy + 20), (0, 220, 255), 1)
            ov = self._overlay
            if ov is not None:
                dx, dy, score = ov
                col = (0, 255, 100) if score >= MATCH_THRESH else (0, 80, 200)
                hx = int(TEMPLATE_HALF * s)
                px, py = cx + int(dx * s), cy + int(dy * s)
                cv2.rectangle(disp, (px - hx, py - hx), (px + hx, py + hx), col, 2)
                cv2.putText(disp, f"{score:.2f}", (px - hx, py - hx - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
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

    # ---- motor ----
    def _connect_motor(self):
        try:
            self.mc = cal.build_motor(dry_run=False)
        except Exception as e:
            messagebox.showerror("馬達", f"連線失敗:{e}"); return
        mode = "?"
        try: mode = self.mc.get_control_mode()
        except: pass
        self.jig = cal.MotorJig(self.mc, dry_run=False); self.jig.speed_us = cal.SAFE_SPEED_US
        self.al = wa.Aligner(self.jig, lambda: self._raw,
                             {"vec_a_steps":[0,0],"vec_b_steps":[0,0],
                              "backlash_x_steps": 60, "backlash_y_steps": 180}, {}, log=self._logasync)
        self.sc = NmosScanner(self.al, lambda: self._raw, log=self._logasync)
        self._lbl_mode.config(text=f"馬達:{mode}", fg="#2ecc71" if mode == "LOCAL" else "#f1c40f")
        self._logln(f"馬達已連,模式={mode}")

    def _ready(self):
        if self.al is None: messagebox.showerror("尚未就緒","請先連接馬達"); return False
        if not self.cam.running: messagebox.showerror("尚未就緒","請先連接相機"); return False
        return True

    def _run(self, fn, after=None):
        if self._busy or not self._ready(): return
        self._busy = True
        def work():
            try: fn()
            except Exception as e:
                msg=f"❌ {e}"; print("[nmos_scan]",msg); self._post(lambda: self._logln(msg))
            finally:
                self._post(lambda:(setattr(self,"_busy",False), self._upd_acc(), after() if after else None))
        threading.Thread(target=work, daemon=True).start()

    def _upd_acc(self):
        a = self.al.acc if self.al else {"X":0,"Y":0}
        self._lbl_acc.config(text=f"acc: X {a['X']}  Y {a['Y']}")

    # ---- jog ----
    def _jog(self, mx, my):
        try: n=int(self._step_var.get())
        except: n=20
        self._run(lambda: self.al.move_by(mx*n, my*n))
    def _jog_key(self, mx, my):
        if isinstance(self.root.focus_get(), tk.Entry): return
        self._jog(mx, my)

    # ---- teach ----
    def _set_template(self):
        if self._ready(): self.sc.set_template(); self._upd_acc()
    def _cells(self):
        try: return max(1, int(self._cells_var.get()))
        except ValueError: return 1
    def _rec_right(self):
        if self._ready(): self.sc.record_right(self._cells())
    def _rec_down(self):
        if self._ready(): self.sc.record_down(self._cells())
    def _goto_origin(self):
        self._run(lambda: self.sc.goto_origin())

    # ---- calib / center ----
    def _calib(self):
        self._run(lambda: self.sc.calibrate_axes())
    def _center_once(self):
        def go():
            ok, score, off = self.sc.center()
            self._post(lambda: self._logln(
                f"{'✓ 對中完成' if ok else '⚠️ 分數低'} score={score:.2f} 殘差=({off[0]:+.0f},{off[1]:+.0f})px"))
        self._run(go)

    def _toggle_live(self):
        if self._live:
            self._live=False; self._overlay=None; self._btn_live.config(text="🔍 持續比對", bg="#8e44ad"); return
        if self.sc is None or self.sc.template is None:
            messagebox.showinfo("提示","請先連馬達並『設樣板』"); return
        self._live=True; self._btn_live.config(text="⏹ 停比對", bg="#c0392b")
        self.root.after(450, self._poll_live)
    def _poll_live(self):
        if not self._live: return
        try:
            if self._raw is not None and not self._busy:
                dx,dy,sc = self.sc._find(); self._overlay=(dx,dy,sc)
        except: pass
        self.root.after(450, self._poll_live)

    # ---- scan ----
    def _capture(self, path):
        if self._raw is not None: cv2.imwrite(path, self._raw)
    def _stop_scan(self): self._stop=True

    def _scan_row(self):
        if not self._ready():
            return
        if self.sc.template is None or self.sc.J is None:
            messagebox.showerror("尚未就緒", "請先 設樣板、記錄右/下一格、校正像素↔步數")
            return
        if not (self.sc.vec_right and self.sc.vec_down):
            messagebox.showerror("尚未就緒", "請先『記錄 右一格 / 下一格』")
            return
        try:
            row = max(0, int(self._row_var.get()))
            ncol = max(1, int(self._ncol_var.get()))
        except ValueError:
            messagebox.showerror("參數", "第幾排、每排顆數需為整數")
            return
        self._stop = False
        region = self._region_var.get().strip() or "R1"
        save_dir = os.path.join(OUT_DIR, region)

        def go():
            self._post(lambda: self._logln(
                f"▶ 掃描 {region} 第 {row} 排 × {ncol} 顆 → {save_dir}"))
            n = self.sc.scan_row(region, row, ncol, save_dir, self._capture, lambda: self._stop)
            self._post(lambda: self._logln(f"✅ 完成,共 {n} 張 → {save_dir}"))
            self._post(lambda: messagebox.showinfo("完成", f"{region} 第{row}排: {n} 張\n{save_dir}"))
        self._run(go)

    def _scan(self):
        if not self._ready(): return
        if self.sc.template is None or self.sc.J is None:
            messagebox.showerror("尚未就緒","請先 設樣板、記錄右/下一格、校正像素↔步數"); return
        if not (self.sc.vec_right and self.sc.vec_down):
            messagebox.showerror("尚未就緒","請先『記錄 右一格 / 下一格』"); return
        self._stop=False
        region = self._region_var.get().strip() or "R1"
        save_dir = os.path.join(OUT_DIR, region)
        def go():
            self._post(lambda: self._logln(f"▶ 掃描 {region}(5×5)→ {save_dir}"))
            n = self.sc.scan(region, save_dir, self._capture, lambda: self._stop)
            self._post(lambda: self._logln(f"✅ 完成,共 {n} 張 → {save_dir}"))
            self._post(lambda: messagebox.showinfo("完成", f"{region}: {n} 張\n{save_dir}"))
        self._run(go)

    # ---- ui queue ----
    def _post(self, fn): self._uiq.put(fn)
    def _poll_ui(self):
        try:
            while True: self._uiq.get_nowait()()
        except queue.Empty: pass
        except Exception: pass
        self.root.after(50, self._poll_ui)
    def _logln(self, m):
        self._log.insert(tk.END, m+"\n"); self._log.see(tk.END)
    def _logasync(self, m): self._post(lambda: self._logln(m))

    def on_close(self):
        try:
            if self.mc: self.mc.stop_all(); self.mc.disconnect()
        except: pass
        self.cam.stop(); self.root.destroy()


def main():
    root = tk.Tk()
    app = ScanGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
