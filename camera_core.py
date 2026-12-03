"""
camera_core.py
──────────────
USB microscope camera abstraction.
Responsibilities: scan cameras, grab live frames, compute focus score, snapshot, recording.
The UI should call the public APIs here without touching OpenCV internals.
"""

import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"

import cv2
try:
    cv2.setLogLevel(0)  # LOG_LEVEL_SILENT / ERROR
except Exception:
    pass
import datetime
import platform
import subprocess
import threading
import time
import contextlib
import io
import glob

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CAMERA_WIDTH = int(os.environ.get("CAMERA_WIDTH", "1920"))
CAMERA_HEIGHT = int(os.environ.get("CAMERA_HEIGHT", "1080"))
CAMERA_FPS = int(os.environ.get("CAMERA_FPS", "30"))
FOCUS_EVERY_N_FRAMES = max(1, int(os.environ.get("FOCUS_EVERY_N_FRAMES", "3")))
FOCUS_MAX_WIDTH = max(160, int(os.environ.get("FOCUS_MAX_WIDTH", "640")))

# ── 可選解析度清單(UI 下拉用;不刪減,只增加)──────────────────────────────
# (width, height, label)。實際是否支援取決於相機;UI 切換後會重開擷取確認真值。
RESOLUTIONS = [
    (640, 480, "640×480 (VGA)"),
    (800, 600, "800×600 (SVGA)"),
    (1024, 768, "1024×768 (XGA)"),
    (1280, 720, "1280×720 (HD 720p)"),
    (1280, 960, "1280×960 (SXGA-)"),
    (1600, 1200, "1600×1200 (UXGA)"),
    (1920, 1080, "1920×1080 (FHD 1080p)"),
    (2048, 1536, "2048×1536 (QXGA 3MP)"),
    (2592, 1944, "2592×1944 (5MP)"),
    (3264, 2448, "3264×2448 (8MP)"),
    (3840, 2160, "3840×2160 (4K UHD)"),
]
# 預覽/回呼用最大寬度;擷取仍可依 CAMERA_WIDTH,但 UI 不搬運超大幀
PREVIEW_MAX_WIDTH = max(320, int(os.environ.get("PREVIEW_MAX_WIDTH", "1920")))
# 擷取前額外 grab 次數;>0 在低 FPS 相機上會變卡,預設 0
GRAB_FLUSH = max(0, int(os.environ.get("CAMERA_GRAB_FLUSH", "0")))
# UI 回呼最高頻率(Hz);擷取與顯示解耦,減輕 Tk 負擔
PREVIEW_UI_HZ = max(5.0, float(os.environ.get("PREVIEW_UI_HZ", "12")))


def _preferred_capture_backend():
    """
    選擇較適合當前平台的 OpenCV VideoCapture backend。
    - Windows: DirectShow
    - Linux (Jetson): V4L2
    - 其他：交給 OpenCV 自動選擇
    """
    system = platform.system().lower()
    if system == "windows":
        return cv2.CAP_DSHOW
    if system == "linux":
        return cv2.CAP_V4L2
    return 0


def _try_open(source, width: int = None, height: int = None, fps: int = None) -> cv2.VideoCapture:
    """
    盡量用「平台偏好 backend」開啟，失敗就回退交給 OpenCV 自動選擇。
    source 可以是 int (index) 或 str (例如 /dev/video0)。
    Linux 上優先嘗試低解析度 MJPEG GStreamer(低延遲、少解碼)。
    """
    system = platform.system().lower()
    w = width or CAMERA_WIDTH
    h = height or CAMERA_HEIGHT
    fp = fps or CAMERA_FPS

    # Jetson/Linux：低解析度 GStreamer 管線(硬體 MJPEG → 小圖)
    if system == "linux" and isinstance(source, str) and source.startswith("/dev/video"):
        for gw, gh in [(w, h), (640, 480), (320, 240)]:
            gst = (
                f"v4l2src device={source} io-mode=2 ! "
                f"image/jpeg,width={gw},height={gh},framerate={fp}/1 ! "
                "jpegdec ! videoconvert ! "
                "video/x-raw,format=BGR ! "
                "appsink drop=true max-buffers=1 sync=false"
            )
            cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap
            cap.release()

        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
        cap.release()

        gst = (
            f"v4l2src device={source} ! "
            "image/jpeg,framerate=30/1 ! "
            "jpegdec ! videoconvert ! "
            "appsink drop=1"
        )
        cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap
        cap.release()

    # int index：先試平台偏好，失敗再回退
    backend = _preferred_capture_backend()
    cap = cv2.VideoCapture(source, backend)
    if cap.isOpened():
        return cap
    cap.release()
    return cv2.VideoCapture(source)


def _suppress_cv_stderr():
    """掃描相機時暫時關閉 OpenCV VIDEOIO 警告(非 capture 的 /dev/video 節點)。"""
    return contextlib.redirect_stderr(io.StringIO())


def _device_sysfs_name(dev: str) -> str:
    base = os.path.basename(dev)
    p = f"/sys/class/video4linux/{base}/name"
    try:
        with open(p, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _is_likely_capture_node(dev: str) -> bool:
    """略過 Metadata / 非擷取節點,減少 V4L2 警告。"""
    name = _device_sysfs_name(dev).lower()
    if not name:
        return True
    skip_kw = ("metadata", "isp", "depth", "ir ", "infrared", "touch")
    return not any(k in name for k in skip_kw)


def _device_busy(dev: str) -> bool:
    try:
        r = subprocess.run(
            ["fuser", dev], capture_output=True, text=True, timeout=2)
        return r.returncode == 0 and bool(r.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def release_camera_holders(devices=None) -> list[str]:
    """強制釋放佔用 /dev/video* 的程序(fuser -k)。回傳已釋放的裝置清單。"""
    devs = list(devices) if devices else sorted(glob.glob("/dev/video*"))
    freed: list[str] = []
    for dev in devs:
        if not os.path.exists(dev):
            continue
        if not _device_busy(dev):
            continue
        try:
            subprocess.run(
                ["fuser", "-k", dev], capture_output=True, text=True, timeout=3)
            freed.append(dev)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
    if freed:
        time.sleep(0.35)
    return freed


def _probe_capture_device(dev: str) -> tuple[bool, str, int, int]:
    """嘗試開啟並讀一幀(以 1920×1080 為目標)。回傳 (ok, label_suffix, w, h)。"""
    with _suppress_cv_stderr():
        cap = _try_open(dev, 1920, 1080, CAMERA_FPS)
        if not cap.isOpened():
            cap.release()
            if _device_busy(dev):
                return False, " (busy)", 0, 0
            return False, " (no capture)", 0, 0
        try:
            for _ in range(2):
                cap.grab()
            ret, frame = cap.retrieve()
            if not ret or frame is None or frame.size == 0:
                cap.grab()
                ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                name = _device_sysfs_name(dev)
                tag = f" — {name}" if name else ""
                return True, tag, w, h
            got = _negotiate_capture_size(cap, 1920, 1080)
            if got[0] > 0 and got[1] > 0:
                name = _device_sysfs_name(dev)
                tag = f" — {name}" if name else ""
                return True, tag, got[0], got[1]
            return False, " (open but no frame)", 0, 0
        finally:
            cap.release()


def scan_cameras(max_index: int = 8, try_release: bool = False) -> list[tuple[str, str]]:
    """
    掃描可用相機，回傳 [(source, label), ...]
    - source: "0" / "1" (index 字串) 或 "/dev/video0" (Linux 裝置路徑)
    - try_release: 若 True,掃描前先 fuser -k 釋放被佔用的裝置
    """
    if try_release and platform.system().lower() == "linux":
        release_camera_holders()

    found: list[tuple[str, str]] = []

    if platform.system().lower() == "linux":
        candidates = [f"/dev/video{i}" for i in range(max_index)
                      if os.path.exists(f"/dev/video{i}")]
        for dev in candidates:
            if not _is_likely_capture_node(dev):
                continue
            ok, suffix, w, h = _probe_capture_device(dev)
            if ok:
                found.append((dev, f"{dev}  ({w}×{h}){suffix}"))
            elif suffix == " (busy)":
                found.append((dev, f"{dev}  (busy — 按 Release cam){suffix}"))
    else:
        for i in range(max_index):
            with _suppress_cv_stderr():
                cap = _try_open(i)
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    found.append((str(i), f"相機 {i}  ({w}×{h})"))
                cap.release()

    uniq: list[tuple[str, str]] = []
    seen = set()
    for src, lbl in found:
        if src in seen:
            continue
        seen.add(src)
        uniq.append((src, lbl))
    return uniq


def compute_focus_score(frame) -> float:
    """
    Focus score (higher is usually sharper).

    0925 最佳化(公式不變,數值差 < 0.1%):先轉灰階再縮小(資料量少 3 倍)、改用 32 位元浮點。
    實機影像 1920x1080:100% 區域 1.29 → 0.73 ms/幀,60% 區域 0.99 → 0.40 ms/幀。
    計算區域比例 FOCUS_ROI_FRAC(預設 0.6 = 中央 60%;UI 設 1.0 = 整個畫面)。
    """
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    h0, w0 = gray.shape[:2]
    if w0 > FOCUS_MAX_WIDTH:
        scale = FOCUS_MAX_WIDTH / float(w0)
        gray = cv2.resize(gray, (FOCUS_MAX_WIDTH, int(h0 * scale)), interpolation=cv2.INTER_AREA)

    h, w = gray.shape[:2]
    frac = min(1.0, max(0.2, float(os.environ.get("FOCUS_ROI_FRAC", "0.6") or 0.6)))
    roi_w = int(w * frac)
    roi_h = int(h * frac)
    x0 = max((w - roi_w) // 2, 0)
    y0 = max((h - roi_h) // 2, 0)
    roi = gray[y0 : y0 + roi_h, x0 : x0 + roi_w]

    # Light denoise to reduce single-frame spikes
    roi = cv2.GaussianBlur(roi, (3, 3), 0)

    # Metric A: Variance of Laplacian (good general-purpose sharpness)
    lap_var = float(cv2.Laplacian(roi, cv2.CV_32F).var())

    # Metric B: Tenengrad (Sobel gradient energy) — often more stable on structured patterns (e.g., PCB)
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(cv2.mean(gx * gx + gy * gy)[0])

    # Blend (weights can be tuned)
    return float(lap_var + 0.15 * tenengrad)


def _downscale_preview(frame, max_w: int = PREVIEW_MAX_WIDTH):
    """縮小預覽幀,減少記憶體搬運與 UI 繪製負擔。"""
    h, w = frame.shape[:2]
    if w <= max_w:
        return frame
    s = max_w / float(w)
    return cv2.resize(frame, (max_w, max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def _negotiate_capture_size(cap, target_w: int, target_h: int) -> tuple[int, int]:
    """逐一嘗試解析度(由高到低),以實際讀到的幀尺寸為準。"""
    tried = []
    candidates = [(target_w, target_h)]
    for w, h, _ in RESOLUTIONS:
        if (w, h) not in candidates and w <= target_w and h <= target_h:
            candidates.append((w, h))
    for w, h in candidates + [(1280, 720), (1024, 768), (800, 600), (640, 480), (320, 240)]:
        if (w, h) in tried:
            continue
        tried.append((w, h))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        for _ in range(3):
            cap.grab()
        ret, probe = cap.retrieve()
        if ret and probe is not None and probe.size > 0:
            aw, ah = probe.shape[1], probe.shape[0]
            if aw <= w + 80 and ah <= h + 80:
                return aw, ah
    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return aw, ah


class CameraManager:
    """
    管理 USB 相機的背景擷取執行緒。

    使用方式：
        cam = CameraManager()
        cam.on_frame   = lambda frame, stats: ...  # 每幀回呼
        cam.start(camera_index)
        cam.stop()
        cam.take_snapshot()
        cam.toggle_recording()
    """

    def __init__(self):
        self.cap = None
        self.running = False
        self.recording = False
        self._thread = None
        self._source = None        # 記住目前相機來源,供切換解析度時重開

        # 公開屬性
        self.current_frame = None
        self.focus_score: float = 0.0
        self.live_fps: float = 0.0
        self.resolution: tuple[int, int] = (0, 0)
        self.rec_elapsed: float = 0.0      # 錄影秒數

        # 回呼：每幀呼叫，參數 (frame, stats_dict)
        self.on_frame = None
        # 0925:每算一次銳利度就直接送給對焦程式(附拍攝時間戳),不經過限速 12 Hz 的預覽回呼
        self.on_focus = None
        # 0925:CPU 保護 —— 銳利度計算耗時超過預算時自動改成隔幾幀算一次
        self.focus_ms = 0.0          # 最近的單次計算耗時(ms,移動平均)
        self.focus_hz = 0.0          # 實際每秒算幾次
        self._focus_auto_n = 1       # 自動加上的「每 N 幀算一次」
        self._focus_count = 0
        self._focus_rate_t0 = time.time()
        self._focus_budget_t = time.time()

        self._video_writer = None
        self._rec_start_time: float | None = None
        self._rec_filename: str = ""
        self._lock = threading.Lock()
        self._last_ui_cb = 0.0
        self._ui_cb_interval = 1.0 / PREVIEW_UI_HZ

    # ── 公開控制方法 ──────────────────────────────────────────────────────────

    def start(self, camera_source) -> bool:
        """開啟相機，啟動背景擷取執行緒。回傳 True 表示成功。"""
        self._source = camera_source
        if isinstance(camera_source, str) and camera_source.startswith("/dev/video"):
            if _device_busy(camera_source):
                release_camera_holders([camera_source])
        with _suppress_cv_stderr():
            cap = _try_open(camera_source, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
        if not cap.isOpened():
            return False

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

        got = _negotiate_capture_size(cap, CAMERA_WIDTH, CAMERA_HEIGHT)
        if got[0] > CAMERA_WIDTH * 1.2 or got[1] > CAMERA_HEIGHT * 1.2:
            print(f"[camera] 警告:請求 {CAMERA_WIDTH}x{CAMERA_HEIGHT},"
                  f"相機仍輸出 {got[0]}x{got[1]} — 預覽將縮放以降低延遲")

        self.cap = cap
        self.resolution = got
        print(f"[camera] capture active {got[0]}x{got[1]}")
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def set_resolution(self, width: int, height: int) -> bool:
        """切換擷取解析度:停止目前擷取 → 改全域請求值 → 用同一相機來源重開。
        回傳 True 表示重開成功。實際輸出解析度存於 self.resolution。"""
        global CAMERA_WIDTH, CAMERA_HEIGHT
        src = self._source
        if src is None:
            # 尚未開過相機,只更新請求值
            CAMERA_WIDTH, CAMERA_HEIGHT = int(width), int(height)
            print(f"[camera] resolution request {width}x{height} (camera not open)")
            return False
        was_running = self.running
        if was_running:
            self.stop()
        CAMERA_WIDTH, CAMERA_HEIGHT = int(width), int(height)
        print(f"[camera] resolution request {width}x{height}")
        if was_running:
            return self.start(src)
        return True

    def stop(self):
        """停止擷取，釋放資源。"""
        self.running = False
        if self.recording:
            self._stop_recording()

        # Wait up to 150ms for the grab thread to exit naturally
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.15)

        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.current_frame = None

    def take_snapshot(self) -> str | None:
        """儲存目前畫面，回傳檔案路徑；失敗回傳 None。"""
        with self._lock:
            frame = self.current_frame
        if frame is None:
            return None
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(OUTPUT_DIR, f"snapshot_{ts}.png")
        cv2.imwrite(path, frame)
        return path

    def toggle_recording(self) -> bool:
        """切換錄影狀態，回傳 True=開始錄影 / False=停止錄影。"""
        if self.recording:
            self._stop_recording()
            return False
        else:
            self._start_recording()
            return True

    @property
    def rec_filename(self) -> str:
        return os.path.basename(self._rec_filename)

    # ── 內部方法 ──────────────────────────────────────────────────────────────

    def _loop(self):
        prev_time = time.time()
        frame_count = 0
        while self.running and self.cap and self.cap.isOpened():
            # 只讀一幀;BUFFERSIZE=1 + GStreamer drop=1 已足夠,勿連續 grab(會等多幀→卡頓)
            if GRAB_FLUSH > 0:
                for _ in range(GRAB_FLUSH):
                    self.cap.grab()
            ret, frame = self.cap.read()
            t_cap = time.time()                  # 0925:拍攝時間戳(cap.read() 回傳的時間)
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            full = cv2.rotate(frame, cv2.ROTATE_180)
            preview = _downscale_preview(full)
            with self._lock:
                self.current_frame = full

            frame_count += 1
            _focus_n = max(1, int(os.environ.get("FOCUS_EVERY_N_FRAMES", FOCUS_EVERY_N_FRAMES)))
            _focus_n = max(_focus_n, self._focus_auto_n)
            if frame_count == 1 or frame_count % _focus_n == 0:
                _t0 = time.perf_counter()
                self.focus_score = compute_focus_score(full)
                _dt = (time.perf_counter() - _t0) * 1000.0
                self.focus_ms = _dt if self.focus_ms == 0 else 0.9 * self.focus_ms + 0.1 * _dt
                self._focus_count += 1
                self._focus_guard(_focus_n)
                cb = self.on_focus
                if cb is not None:
                    try:
                        cb(self.focus_score, t_cap)
                    except Exception as e:
                        print(f"[camera] on_focus failed: {e!r}")

            now = time.time()
            elapsed = now - prev_time
            if elapsed > 0:
                self.live_fps = 1.0 / elapsed
            prev_time = now

            if self.recording and self._video_writer:
                self._video_writer.write(full)
                self.rec_elapsed = time.time() - self._rec_start_time

            if self.on_frame and (now - self._last_ui_cb) >= self._ui_cb_interval:
                self._last_ui_cb = now
                self.on_frame(preview, {
                    "fps": self.live_fps,
                    "focus": self.focus_score,
                    "resolution": self.resolution,
                    "capture_size": (full.shape[1], full.shape[0]),
                    "preview_size": (preview.shape[1], preview.shape[0]),
                    "recording": self.recording,
                    "rec_elapsed": self.rec_elapsed,
                })

    def _focus_guard(self, n_now):
        """每 2 秒檢查一次:銳利度計算佔用超過預算(預設一顆核心的 25%)就隔更多幀才算;
        用量降到預算一半以下再慢慢恢復。避免相機執行緒被拖慢、畫面卡頓。"""
        now = time.time()
        if now - self._focus_rate_t0 >= 1.0:
            self.focus_hz = self._focus_count / (now - self._focus_rate_t0)
            self._focus_count, self._focus_rate_t0 = 0, now
        if now - self._focus_budget_t < 2.0:
            return
        self._focus_budget_t = now
        budget = float(os.environ.get("FOCUS_CPU_BUDGET", "0.25") or 0.25)
        load = self.focus_ms / 1000.0 * max(1.0, self.live_fps) / max(1, n_now)
        base_n = max(1, int(os.environ.get("FOCUS_EVERY_N_FRAMES", FOCUS_EVERY_N_FRAMES)))
        if load > budget and self._focus_auto_n < 6:
            self._focus_auto_n = max(self._focus_auto_n, n_now) + 1
            print(f"[camera] 銳利度計算佔用 {load:.0%} > 預算 {budget:.0%} → 改成每 {self._focus_auto_n} 幀算一次")
        elif load < budget / 2 and self._focus_auto_n > base_n:
            self._focus_auto_n -= 1
            print(f"[camera] 銳利度計算佔用 {load:.0%},恢復為每 {max(base_n, self._focus_auto_n)} 幀算一次")

    def _start_recording(self):
        with self._lock:
            frame = self.current_frame
        if frame is None:
            return
        h, w = frame.shape[:2]
        fps = max(self.live_fps, 15.0)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._rec_filename = os.path.join(OUTPUT_DIR, f"video_{ts}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(self._rec_filename, fourcc, fps, (w, h))
        self._rec_start_time = time.time()
        self.rec_elapsed = 0.0
        self.recording = True

    def _stop_recording(self):
        self.recording = False
        if self._video_writer:
            self._video_writer.release()
            self._video_writer = None
