"""
calibrate_xy.py  ─  XY 軸 steps↔µm 視覺校正工具(獨立程式,不依賴 main.py / UI)
═══════════════════════════════════════════════════════════════════════════════
目的
    量出 V5(X)、V4(Y)兩軸的「每一步移動多少」:
      1) pixels/step  ── 用相機影像 + 相位相關(cv2.phaseCorrelate)自動量,核心輸出。
      2) µm/step      ── 需要「一個長度基準」把像素換成 µm(三選一,見下)。

原理(務必先懂,否則數字會是錯的)
    • 「一步」= 韌體 `STEP axis N` 送出的一個脈衝(精確),對應固定物理位移,與速度無關。
      所以本工具一律用精確的 step(axis, N),不用時間制的 run_for。
    • `delay_us`(SPD)只改脈衝快慢=速度,不改每步距離;但「太快會失步」會少走,
      因此校正固定用安全慢速(V4/V5 預設 1500µs)。
    • 影像只能給 pixels/step。要 µm/step 必須提供下列任一基準:
        (A) 直接輸入相機的 µm/pixel(已知就最快)。
        (B) 已知的某物理長度,以及它在畫面上量到的像素數 → 自動算 µm/pixel。
        (C) 都沒有 → 只輸出 pixels/step(仍可做影像相對掃描,但非絕對 µm)。

額外好處
    每軸還會回報「載物台 X/Y 在影像座標中的方向角」,這正是日後 §7 對位(求 θ)會用到的資料。

硬體前置
    • A4=LOCAL 時搖桿/實體按鈕可用;A4=REMOTE 時搖桿停用。序列埠 STEP 兩種模式皆可。
    • 視野內要有「有紋理、夠對比」的圖樣(NMOS 陣列 / 校正片刻度),空白區相位相關會抓不準。
    • 移動前確認 XY 行程內無碰撞風險。

用法
    python3 calibrate_xy.py                 # 互動式(會列相機、問基準)
    python3 calibrate_xy.py --camera /dev/video0 --moves 8 --steps 0  # 0=自動決定步數
    python3 calibrate_xy.py --um-per-pixel 0.55   # 直接給基準,跑完即得 µm/step
    USE_REAL_MOTOR=0 python3 calibrate_xy.py --dry-run  # 無硬體時走流程自檢(不會真的動)
"""

import os
import sys
import json
import time
import argparse
import datetime
import threading

import numpy as np
import cv2

from camera_core import scan_cameras, CameraManager, OUTPUT_DIR

# ── 預設參數 ──────────────────────────────────────────────────────────────────
X_AXIS = "V5"          # 截圖介面:V5 = X-Axis(左右)
Y_AXIS = "V4"          # 截圖介面:V4 = Y-Axis(前後)
SAFE_SPEED_US = 1500   # V4/V5 delay 須 ≥500µs;1500 偏慢、扭力穩、不失步
DEFAULT_MOVES = 6      # 每軸做幾段累積移動(越多擬合越穩,但走太遠會跑出 die)
# ⚠️ 實測這組馬達「一步」就走 ~23(X)~74(Y)像素,非常粗;以下步伐刻意設小,
#    避免把畫面一次甩出視野(會抓不到位移、且容易撞行程)。
TAKEUP_STEPS = 6       # 量測前朝量測方向走的「吃背隙」步數(單向逼近);粗馬達不用多
SETTLE_S = 0.35        # 每次移動後等影像穩定再拍
PROBE_STEPS = 2        # 自動決定步數時的試探步數(一步就很大,2 步足夠量到)
TARGET_PX_PER_MOVE = 55.0   # 期望每段移動的像素位移(相位相關甜蜜區,須 < ROI/3)
ROI_FRAC = 0.6         # 取畫面中央比例做相位相關
ROI_MAX_PX = 512       # ROI 邊長上限(像素):限制計算量+避免大位移混疊,Jetson 上更穩
MIN_STEPS_PER_MOVE = 1 # 容許每段最小 1 步(這組馬達一步已很大)


# ── 影像位移量測 ──────────────────────────────────────────────────────────────
def _center_roi_gray(frame: np.ndarray) -> np.ndarray:
    """取中央 ROI(邊長受 ROI_MAX_PX 上限)、轉灰階 float32,給相位相關用。"""
    h, w = frame.shape[:2]
    rw = min(int(w * ROI_FRAC), ROI_MAX_PX)
    rh = min(int(h * ROI_FRAC), ROI_MAX_PX)
    x0, y0 = (w - rw) // 2, (h - rh) // 2
    roi = frame[y0:y0 + rh, x0:x0 + rw]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return np.asarray(gray, dtype=np.float32)


def measure_shift(prev_gray: np.ndarray, cur_gray: np.ndarray):
    """
    回傳 (dx, dy, response):cur 相對 prev 的像素平移(次像素)與信賴度 0~1。
    用 Hanning 窗降低邊緣假訊號。
    """
    win = cv2.createHanningWindow((prev_gray.shape[1], prev_gray.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(prev_gray, cur_gray, win)
    return float(dx), float(dy), float(response)


# ── 馬達層(精確 step + 等待 DONE)──────────────────────────────────────────────
class MotorJig:
    """包一層,專門做『精確 N 步並等 EVENT DONE』。dry_run 時不真的送指令。"""

    def __init__(self, mc, dry_run=False, speed_us=SAFE_SPEED_US):
        self.mc = mc
        self.dry_run = dry_run or (mc is None)
        self.speed_us = int(speed_us)   # 移動速度(脈衝間隔µs);越大越慢越安全
        self._done = threading.Event()
        self._wait_axis = None
        self.last_error = None      # 最近一次 step 失敗原因(供呼叫端判斷)
        self._limit_hit = False
        if self.mc is not None:
            self.mc.add_event_callback(self._on_event)

    def _on_event(self, ev):
        ax = ev.get("axis")
        if ax != self._wait_axis:
            return
        if ev.get("type") == "LIMIT":
            self.last_error = f"限位觸發 {ax}"
            self._limit_hit = True
            self._done.set()
        elif ev.get("type") == "DONE":
            self._done.set()

    def step(self, axis: str, n: int, forward: bool):
        """走精確 n 步;回傳 True=確實收到 DONE。失敗時設 self.last_error 並回傳 False。"""
        self.last_error = None
        if n <= 0:
            return True
        if self.dry_run:
            # 估算等效時間,純走流程
            time.sleep(min(n * 2 * self.speed_us / 1e6, 1.0))
            return True
        self._wait_axis = axis
        self._done.clear()
        self._limit_hit = False
        try:
            self.mc.speed(axis, self.speed_us)
            self.mc.step(axis, n, forward=forward)   # 內含 FWD/REV 設向 + STEP(會等 OK)
        except Exception as e:
            # 最常見:ERR NOT REMOTE MODE(實體 A4 開關不在 REMOTE)
            self.last_error = str(e)
            print(f"  [錯誤] {axis} 指令被拒:{e}")
            return False
        # 等待完成:預估時間 +1.5s 緩衝
        est = n * 2 * self.speed_us / 1e6 + 1.5
        ok = self._done.wait(timeout=est)
        if self._limit_hit:
            return False
        if not ok:
            self.last_error = "等 DONE 逾時(未收到完成事件)"
            print(f"  [警告] {axis} 等 DONE 逾時({est:.1f}s)")
        return ok

    def close(self):
        if self.mc is not None:
            try:
                self.mc.remove_event_callback(self._on_event)
            except Exception:
                pass


# ── 相機層 ────────────────────────────────────────────────────────────────────
def grab_fresh(cam: CameraManager, wait_s: float = 1.0):
    """等到有可用畫面後回傳一份拷貝。"""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        f = cam.current_frame
        if f is not None:
            return f.copy()
        time.sleep(0.03)
    return None


def _frame_signature(frame: np.ndarray) -> float:
    """中央小塊平均亮度,用來判斷畫面是否已更新。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    patch = gray[max(0, h // 2 - 12):h // 2 + 12, max(0, w // 2 - 12):w // 2 + 12]
    return float(patch.mean())


def grab_after_motion(cam: CameraManager, settle_s: float = None, wait_change_s: float = 0.8):
    """馬達動完後等穩定,盡量取到『有變化』的新幀(避免比對到運動前的舊畫面)。"""
    settle_s = SETTLE_S if settle_s is None else settle_s
    time.sleep(settle_s)
    before = cam.current_frame
    sig0 = _frame_signature(before) if before is not None else None
    t0 = time.time()
    latest = before.copy() if before is not None else None
    while time.time() - t0 < wait_change_s:
        f = cam.current_frame
        if f is not None:
            latest = f.copy()
            if sig0 is not None and abs(_frame_signature(f) - sig0) > 0.25:
                return latest
        time.sleep(0.04)
    return latest if latest is not None else grab_fresh(cam)


def roi_texture_score(gray: np.ndarray) -> float:
    """ROI 紋理強度;太低時相位相關不可靠。"""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def probe_axis_motion(cam: CameraManager, jig: MotorJig, axis: str,
                      steps: int = 4, forward: bool = True, *, log=print) -> dict:
    """試走幾步,看畫面是否有位移(診斷馬達/紋理是否正常)。"""
    prev = grab_after_motion(cam, settle_s=0.2, wait_change_s=0.15)
    if prev is None:
        return {"ok": False, "error": "無相機畫面"}
    prev_g = _center_roi_gray(prev)
    tex = roi_texture_score(prev_g)
    if tex < 20:
        log(f"  ⚠️ ROI 紋理偏弱({tex:.0f}),對焦或換有 die 線條的區域")
    if not jig.step(axis, steps, forward=forward):
        return {"ok": False, "error": jig.last_error or "馬達指令失敗", "texture": tex}
    cur = grab_after_motion(cam)
    if cur is None:
        return {"ok": False, "error": "運動後無畫面", "texture": tex}
    cur_g = _center_roi_gray(cur)
    dx, dy, resp = measure_shift(prev_g, cur_g)
    mag = float(np.hypot(dx, dy))
    log(f"  試走 {steps} 步 → 位移 {mag:.1f}px, resp={resp:.2f}, 紋理={tex:.0f}")
    return {"ok": mag >= 2.0 or resp >= 0.08, "mag_px": mag, "response": resp,
            "texture": tex, "dx": dx, "dy": dy}


BACKLASH_PRELOAD = 90       # 預載背隙(單向頂住);須 > 實測背隙(X~40/Y~60),否則沒頂到底
BACKLASH_MAX_STEPS = 120     # 反向最多試幾步(背隙大,需放寬)
BACKLASH_THRESH_PX = 3.0     # 判定「畫面開始動」的位移門檻
BACKLASH_MIN_RESPONSE = 0.06 # 相位相關信賴度下限


def measure_backlash_visual(cam: CameraManager, jig: MotorJig, axis: str, *,
                            max_steps: int = BACKLASH_MAX_STEPS,
                            thresh_px: float = BACKLASH_THRESH_PX,
                            preload: int = BACKLASH_PRELOAD,
                            log=print) -> dict:
    """
    視覺量背隙:先 + 向預載 → 反向逐步走,找第幾步畫面才動。
    回傳 {ok, backlash_steps, probe, steps_log, error}
    """
    probe = probe_axis_motion(cam, jig, axis, steps=4, forward=True, log=log)
    if not probe.get("ok"):
        err = probe.get("error") or "試走 4 步畫面幾乎沒動"
        hint = "請目視確認馬達是否轉、A4/韌體、對焦與 die 紋理"
        if probe.get("mag_px", 0) < 2 and probe.get("texture", 0) < 20:
            hint = "視野可能太糊或空白,請對焦到有格線的 die 區"
        return {"ok": False, "error": f"{err} — {hint}", "probe": probe}

    # 回到試走起點附近
    jig.step(axis, 4, forward=False)
    grab_after_motion(cam, settle_s=0.25, wait_change_s=0.3)

    log(f"  預載 +{preload} 步(吃正方向背隙)…")
    if not jig.step(axis, preload, forward=True):
        return {"ok": False, "error": jig.last_error or "預載失敗", "probe": probe}
    ref_frame = grab_after_motion(cam)
    if ref_frame is None:
        return {"ok": False, "error": "預載後無畫面", "probe": probe}
    ref_g = _center_roi_gray(ref_frame)
    tex = roi_texture_score(ref_g)
    log(f"  參考幀紋理={tex:.0f}, 開始反向逐步偵測(最多 {max_steps} 步)…")

    steps_log = []
    found = None
    for k in range(1, max_steps + 1):
        if not jig.step(axis, 1, forward=False):
            return {"ok": False, "error": jig.last_error or f"第 {k} 步失敗",
                    "probe": probe, "steps_log": steps_log}
        cur_frame = grab_after_motion(cam, settle_s=0.2, wait_change_s=0.5)
        if cur_frame is None:
            continue
        cur_g = _center_roi_gray(cur_frame)
        dx, dy, resp = measure_shift(ref_g, cur_g)
        mag = float(np.hypot(dx, dy))
        steps_log.append({"step": k, "mag_px": mag, "resp": resp})
        if k <= 5 or k % 10 == 0 or mag >= thresh_px:
            log(f"    反向第 {k} 步: 位移 {mag:.1f}px resp={resp:.2f}")
        if mag >= thresh_px and resp >= BACKLASH_MIN_RESPONSE:
            found = k - 1
            break

    # 回復到預載後的 + 向位置
    rewind = (found if found is not None else max_steps) + 1
    jig.step(axis, rewind, forward=True)
    grab_after_motion(cam, settle_s=0.2, wait_change_s=0.3)

    if found is not None:
        log(f"  ✅ 背隙 ≈ {found} 步")
        return {"ok": True, "backlash_steps": found, "probe": probe, "steps_log": steps_log}

    last_mag = steps_log[-1]["mag_px"] if steps_log else 0.0
    return {
        "ok": False,
        "error": (
            f"{max_steps} 步內位移最大僅 {last_mag:.1f}px(門檻 {thresh_px}px)。"
            f"可能:背隙>{max_steps}步、馬達沒實際動、或視野無紋理"
        ),
        "probe": probe,
        "steps_log": steps_log,
    }


class MovementError(Exception):
    """馬達未實際移動(指令被拒、逾時、或影像零位移)時拋出,避免產生假數據。"""


# ── 單軸校正 ──────────────────────────────────────────────────────────────────
def calibrate_axis(name: str, axis: str, cam: CameraManager, jig: MotorJig,
                   moves: int, steps_per_move: int, forward: bool = True,
                   *, log=print, on_move=None, should_abort=None) -> dict:
    """
    對單一軸做校正:單向逼近吃背隙 → 連續 N 段等步移動 → 擬合 pixels/step。
    回傳 dict(含 pixels_per_step、R²、方向角)。

    log(msg)            : 進度輸出(GUI 可導向到畫面);預設 print。
    on_move(info: dict) : 每量完一段呼叫,info 含 i/moves/dx/dy/cum_steps/cum_px/resp,供即時繪圖。
    should_abort()->bool: 回 True 即中止(GUI 的 Stop 鍵)。
    """
    def _abort() -> bool:
        return bool(should_abort and should_abort())

    log(f"── 校正 {name} 軸({axis})  speed={jig.speed_us}µs ──")

    # 1) 單向逼近:先朝量測方向吃掉背隙,確保後續每步都真的有位移
    log(f"吃背隙:朝 {'FWD' if forward else 'REV'} 走 {TAKEUP_STEPS} 步…")
    if not jig.step(axis, TAKEUP_STEPS, forward=forward):
        raise MovementError(f"{axis} 指令未完成({jig.last_error});請確認電源、接線")
    time.sleep(SETTLE_S)
    if _abort():
        return {"axis": axis, "ok": False, "error": "使用者中止"}

    # 2) 自動決定步數(若 steps_per_move<=0):用試探步換算到目標像素位移
    if steps_per_move <= 0:
        prev = _center_roi_gray(grab_fresh(cam))
        if not jig.step(axis, PROBE_STEPS, forward=forward):
            raise MovementError(f"{axis} 試探移動未完成({jig.last_error})")
        time.sleep(SETTLE_S)
        cur = _center_roi_gray(grab_fresh(cam))
        dx, dy, resp = measure_shift(prev, cur)
        px = float(np.hypot(dx, dy))
        if px < 1.0:
            # 收到 DONE 但畫面沒位移 → 馬達脈衝有出、齒輪卻沒轉(電源/驅動器/聯軸器/失步)
            raise MovementError(
                f"{axis} 收到完成事件但影像幾乎沒位移({px:.2f}px)。"
                f"代表『有下指令、齒輪沒實際轉』——請檢查:馬達電源、驅動器 ENA、"
                f"聯軸器/止付螺絲是否鬆脫、或視野是否在空白無紋理區。"
            )
        steps_per_move = int(max(MIN_STEPS_PER_MOVE, round(PROBE_STEPS * TARGET_PX_PER_MOVE / px)))
        log(f"自動步數:每段 {steps_per_move} 步(試探 {PROBE_STEPS} 步 → {px:.1f}px = {px/PROBE_STEPS:.1f}px/step,resp={resp:.2f})")

    # 3) 連續等步移動,逐段量位移向量
    vecs = []          # 每段 (dx,dy)
    responses = []
    prev = _center_roi_gray(grab_fresh(cam))
    for i in range(moves):
        if _abort():
            log("使用者中止。")
            break
        if not jig.step(axis, steps_per_move, forward=forward):
            raise MovementError(f"{axis} 第 {i+1} 段移動未完成({jig.last_error})")
        time.sleep(SETTLE_S)
        cur = _center_roi_gray(grab_fresh(cam))
        dx, dy, resp = measure_shift(prev, cur)
        vecs.append((dx, dy))
        responses.append(resp)
        log(f"段 {i+1}/{moves}: d=({dx:+.2f},{dy:+.2f})px  |d|={np.hypot(dx,dy):5.1f}  resp={resp:.2f}")
        if on_move:
            on_move({
                "i": i + 1, "moves": moves, "dx": dx, "dy": dy, "resp": resp,
                "cum_steps": (i + 1) * steps_per_move,
                "cum_px": float(np.cumsum([np.hypot(*v) for v in vecs])[-1]),
            })
        prev = cur

    if len(vecs) < 2:
        return {"axis": axis, "ok": False, "error": "量測段數不足"}

    vecs = np.array(vecs, dtype=np.float64)        # shape (moves,2)
    moves = len(vecs)
    total = vecs.sum(axis=0)
    norm = float(np.hypot(*total))
    if norm < 1e-6:
        log("[錯誤] 累積位移近乎 0,無法擬合(檢查紋理/REMOTE/接線)")
        return {"axis": axis, "ok": False}
    unit = total / norm                            # 平均運動方向(影像座標)
    proj = vecs @ unit                             # 每段在主方向上的投影(px)

    # 4) 過原點線性擬合:cumulative_px = slope * cumulative_steps
    cum_steps = np.arange(1, moves + 1) * steps_per_move
    cum_px = np.cumsum(proj)
    slope = float(np.sum(cum_steps * cum_px) / np.sum(cum_steps * cum_steps))  # px/step
    pred = slope * cum_steps
    ss_res = float(np.sum((cum_px - pred) ** 2))
    ss_tot = float(np.sum((cum_px - cum_px.mean()) ** 2)) or 1e-9
    r2 = 1.0 - ss_res / ss_tot

    angle_deg = float(np.degrees(np.arctan2(unit[1], unit[0])))   # 載物台此軸在影像中的角度

    result = {
        "axis": axis,
        "ok": True,
        "pixels_per_step": abs(slope),
        "r2": r2,
        "steps_per_move": steps_per_move,
        "moves": moves,
        "image_dir_deg": angle_deg,
        "mean_response": float(np.mean(responses)),
        "speed_us": jig.speed_us,
    }
    log(f"→ {name}: {abs(slope):.4f} px/step  (R²={r2:.4f}, 方向={angle_deg:+.1f}°, 平均信賴={np.mean(responses):.2f})")
    if r2 < 0.9 or np.mean(responses) < 0.3:
        log("[提醒] R² 偏低或信賴度低:位移可能太大(相位相關混疊)或紋理不足,建議重跑或換視野。")
    return result


# ── µm 基準 ───────────────────────────────────────────────────────────────────
def resolve_um_per_pixel(args) -> float | None:
    """決定 µm/pixel:命令列 > 互動輸入 > 無(只輸出 pixels/step)。"""
    if args.um_per_pixel and args.um_per_pixel > 0:
        return float(args.um_per_pixel)
    if args.no_interactive:
        return None
    print("\n── µm 基準(把 pixels 換成 µm)──────────────────────────")
    print("  (A) 直接輸入 µm/pixel    (B) 已知長度+像素數    (Enter) 跳過,只存 pixels/step")
    sel = input("  選 A / B / 直接 Enter:").strip().upper()
    try:
        if sel == "A":
            return float(input("  µm/pixel = ").strip())
        if sel == "B":
            um = float(input("  已知物理長度 (µm) = ").strip())
            px = float(input("  它在畫面上量到的像素數 = ").strip())
            return um / px if px else None
    except (ValueError, EOFError):
        print("  輸入無效,跳過 µm 換算。")
    return None


# ── 主流程 ────────────────────────────────────────────────────────────────────
def pick_camera(args) -> str | None:
    if args.camera:
        return args.camera
    cams = scan_cameras()
    if not cams:
        print("[錯誤] 找不到相機。")
        return None
    if len(cams) == 1 or args.no_interactive:
        print(f"使用相機:{cams[0][1]}")
        return cams[0][0]
    print("可用相機:")
    for i, (src, lbl) in enumerate(cams):
        print(f"  [{i}] {lbl}")
    try:
        idx = int(input("選擇相機編號:").strip())
        return cams[idx][0]
    except (ValueError, IndexError, EOFError):
        return cams[0][0]


def build_motor(dry_run: bool, force: bool = False):
    if dry_run:
        print("[dry-run] 不連馬達。")
        return None
    env = os.environ.get("USE_REAL_MOTOR", "1")
    if env.strip() in {"0", "false", "False", "no", "NO"}:
        print("[USE_REAL_MOTOR=0] 不連馬達(模擬)。")
        return None
    from mega_controller import MegaController
    mc = MegaController("auto", 115200)
    print(f"[馬達] 已連線:{mc.motor_port or 'auto'}")
    mode = mc.get_control_mode()
    print(f"[馬達] 控制模式 = {mode} (A4=LOCAL 時搖桿仍可用,序列埠 STEP 不受限)")
    return mc


def jog_test(axis_list, dry_run=False):
    """純馬達點動測試(不用相機):每軸正轉一小段、量 DONE 時間,確認馬達會動。"""
    mc = build_motor(dry_run)
    jig = MotorJig(mc, dry_run=dry_run)
    try:
        for axis in axis_list:
            print(f"\n── 點動 {axis}:正轉 {PROBE_STEPS*4} 步 @ {SAFE_SPEED_US}µs ──")
            t0 = time.time()
            ok = jig.step(axis, PROBE_STEPS * 4, forward=True)
            dt = time.time() - t0
            if ok:
                print(f"  ✅ {axis} 收到 DONE,耗時 {dt:.2f}s — 馬達有回應(請目視確認齒輪是否真的轉)")
            else:
                print(f"  ❌ {axis} 失敗:{jig.last_error}")
    finally:
        jig.close()
        if mc is not None:
            try:
                mc.stop_all(); mc.disconnect()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="XY 軸 steps↔µm 視覺校正工具")
    ap.add_argument("--camera", help="相機來源,如 /dev/video0;省略則互動選擇")
    ap.add_argument("--x-axis", default=X_AXIS, help=f"X 軸(預設 {X_AXIS})")
    ap.add_argument("--y-axis", default=Y_AXIS, help=f"Y 軸(預設 {Y_AXIS})")
    ap.add_argument("--moves", type=int, default=DEFAULT_MOVES, help="每軸量測段數")
    ap.add_argument("--steps", type=int, default=0, help="每段步數;0=自動決定")
    ap.add_argument("--um-per-pixel", type=float, default=0.0, help="已知 µm/pixel 就直接給")
    ap.add_argument("--dry-run", action="store_true", help="不連馬達,只走流程自檢")
    ap.add_argument("--no-interactive", action="store_true", help="全程不問問題(批次)")
    ap.add_argument("--jog-test", action="store_true", help="只做純馬達點動測試(不用相機),確認馬達會動")
    ap.add_argument("--force", action="store_true", help="即使不在 REMOTE 也強制執行(不建議)")
    args = ap.parse_args()

    # 純馬達點動測試:先確認馬達會動,再回來做校正
    if args.jog_test:
        try:
            jog_test([args.x_axis, args.y_axis], dry_run=args.dry_run)
        except MovementError as e:
            print(f"\n[中止] {e}")
            sys.exit(2)
        return

    src = pick_camera(args)
    if not src:
        sys.exit(1)

    cam = CameraManager()
    if not cam.start(src):
        print("[錯誤] 相機開啟失敗。")
        sys.exit(1)
    # 等相機暖機、自動曝光穩定
    print("相機暖機中…")
    time.sleep(1.5)
    if grab_fresh(cam, wait_s=3.0) is None:
        print("[錯誤] 取不到畫面。")
        cam.stop()
        sys.exit(1)

    try:
        mc = build_motor(args.dry_run, force=args.force)
    except MovementError as e:
        print(f"\n[中止] {e}")
        cam.stop()
        sys.exit(2)
    jig = MotorJig(mc, dry_run=args.dry_run)

    results = {}
    try:
        results["X"] = calibrate_axis("X", args.x_axis, cam, jig, args.moves, args.steps, forward=True)
        results["Y"] = calibrate_axis("Y", args.y_axis, cam, jig, args.moves, args.steps, forward=True)
    except KeyboardInterrupt:
        print("\n[中斷] 使用者停止。")
    except MovementError as e:
        print(f"\n[中止] 偵測到馬達未實際移動,停止校正以免產生假數據:\n  {e}")
        results.setdefault("X", {"ok": False, "error": str(e)})
    finally:
        jig.close()
        if mc is not None:
            try:
                mc.stop_all()
                mc.disconnect()
            except Exception:
                pass
        cam.stop()

    # µm 換算
    upp = resolve_um_per_pixel(args)
    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "um_per_pixel": upp,
        "speed_us": SAFE_SPEED_US,
        "axes": {},
    }
    print("\n══════════ 校正結果 ══════════")
    for key in ("X", "Y"):
        r = results.get(key, {})
        if not r.get("ok"):
            print(f"{key}({r.get('axis','?')}): 失敗")
            summary["axes"][key] = r
            continue
        pps = r["pixels_per_step"]
        entry = dict(r)
        if upp:
            entry["um_per_step"] = pps * upp
            entry["steps_per_um"] = (1.0 / (pps * upp)) if pps * upp else None
            print(f"{key}({r['axis']}): {pps:.4f} px/step → {pps*upp:.4f} µm/step  (R²={r['r2']:.3f})")
        else:
            print(f"{key}({r['axis']}): {pps:.4f} px/step  (R²={r['r2']:.3f})  ※未提供 µm 基準")
        summary["axes"][key] = entry

    # 相機 vs 載物台夾角(對位用):X、Y 影像方向差應接近 90°
    if results.get("X", {}).get("ok") and results.get("Y", {}).get("ok"):
        ang = abs(results["X"]["image_dir_deg"] - results["Y"]["image_dir_deg"])
        ang = min(ang, 360 - ang)
        summary["xy_image_angle_deg"] = ang
        print(f"影像中 X、Y 軸夾角 ≈ {ang:.1f}°(理想 90°;偏差反映相機與載物台的旋轉/非正交)")

    out = os.path.join(OUTPUT_DIR, f"xy_calibration_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n已存檔:{out}")


if __name__ == "__main__":
    main()
