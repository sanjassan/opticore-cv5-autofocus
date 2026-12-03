"""0922 SmartAF2 — 依 0921 實測 log 重新設計的三種找峰方案(不改 0919 的 smart.py)。

0921 實測(slope/model 共 20 筆 log 的所有掃描點)重建出來的對焦曲線:
  - 峰值 2450~2830;半高半寬約 470 step(0919 模擬器假設 70,寬 7 倍)
  - 尾巴很長、近似冪次衰減 S ∝ d^-1.5:離峰 2000 step 剩 12%、6000 step 剩 1.3%、1 萬 step 剩 0.7%
  - 起點 20~40 分時峰在 6000~9400 step 外;0919 版單側只搜 8000 → 找不到
  - 尾巴上的小起伏(1.5 分)曾被當成峰
但 06-30 的樣品峰寬只有約 80 step —— 峰寬會隨樣品差 6 倍,所以這裡的峰寬一律「邊找邊量」,
0921 的數字只當起始猜測,每次成功對焦後用擬合結果更新。

三個方案共用:ln 分數 + 就地量雜訊、單向細掃 + 拋物線擬合、先退過頭再同向逼近吃齒隙、落點驗證,
以及新的「峰深度檢查」:細掃兩端都要比峰頂低 0.3 ln 以上(≈ 26%),否則視為尾巴上的起伏,繼續找。
  slope2   — 0919 slope 的校正版:步距上限 3000、單側行程 15000、細掃步距跟著峰寬走
  tailfit  — 用「峰形模型」直接估峰位置:量兩三點 → 依尾巴冪次反推距離 → 直接跳過去;
             每次成功後學習峰寬 w 與冪次 p
  liveseek — 連續邊走邊測(舊版 SEEK 的做法,但不用 120 分門檻):以最快速度一路掃,
             分數先升後降到峰值一半就煞車,由時間換算峰的位置,再回來細掃
"""

import math
import os
import statistics
import threading
import time

import numpy as np

from align.af import controller as _c
from align.af.controller import AutofocusController, AutofocusState

# ── 速度 / 位置(step = 運轉秒數 × 1e6 / delay_us) ─────────────────────────────
SPEED_DELAY = _c.COARSE_SPEED     # 2200 µs:細掃
FAST_DELAY = 900                  # 長距離停步移動(舊版 SEEK 用過)
LIVE_DELAY = 550                  # 連續掃描(= 舊版 COARSE_SPEED_ULTRA)
FAST_MIN_STEPS = 300
MIN_MOVE_STEPS = 18
TAKEUP_STEPS = 150                # 需 > 齒隙
# 單側最遠(0921 實測峰最遠在出發點 9400 step 外)。Z 軸機械安全範圍未知 → 預設保守,
# 確認不會撞到平台後可用環境變數放寬:AF_TRAVEL_LIMIT=30000 ./run_cv5.sh
TRAVEL_LIMIT = int(os.environ.get("AF_TRAVEL_LIMIT", "15000"))
# ── 統計 ──────────────────────────────────────────────────────────────────────
NOISE_EVALS = 5
SIG_K = 4.0
SIG_FLOOR = 0.03
EDGE_DROP_MIN = 0.3               # 細掃兩端至少比峰頂低這麼多(ln)才算真峰
MAX_ROUNDS = 4                    # 搜尋 → 細掃 被判定不是峰後,最多重來幾輪
MAX_LAND_RETRY = 1
# ── 峰形初值(0921 實測;每次成功後更新) ────────────────────────────────────────
PEAK_W0 = 470.0                   # 半高半寬(step)
TAIL_P0 = 1.5                     # 尾巴冪次


def _ln(v):
    return math.log(max(float(v), 1e-3))


def _fit_peak(pts):
    """[(z, lnS)] 二次擬合 → (頂點 z, 頂點 lnS, σ);凹向下且頂點在範圍內才回傳。"""
    if len(pts) < 3:
        return None
    z = np.array([p[0] for p in pts], float)
    l = np.array([p[1] for p in pts], float)
    zc = z.mean()
    try:
        a, b, c = np.polyfit(z - zc, l, 2)
    except Exception:
        return None
    if not a < 0:
        return None
    zv = -b / (2 * a)
    if not (z.min() - zc) <= zv <= (z.max() - zc):
        return None
    return zc + zv, c - b * b / (4 * a), math.sqrt(-1.0 / (2 * a))


def _peak_shape(d, w, p):
    return 1.0 / (1.0 + (abs(d) / w) ** p)


def _fit_z0(pts, w, p, span=40000.0):
    """固定峰形(w, p),找最符合 [(z, lnS)] 的峰位置 z0(ln 空間最小平方,峰高自由)。"""
    z = np.array([q[0] for q in pts], float)
    l = np.array([q[1] for q in pts], float)
    best = None
    lo, hi = z.min() - span, z.max() + span
    for step in (span / 200, span / 4000, span / 40000):
        grid = np.arange(lo, hi + step, step)
        lf = np.log(1.0 / (1.0 + (np.abs(z[None, :] - grid[:, None]) / w) ** p))
        lnA = (l[None, :] - lf).mean(axis=1)
        res = ((l[None, :] - lf - lnA[:, None]) ** 2).mean(axis=1)
        k = int(res.argmin())
        best = (float(grid[k]), float(lnA[k]), float(res[k]))
        lo, hi = best[0] - 2 * step, best[0] + 2 * step
    return best


class SmartAF2(AutofocusController):
    ALGO = "slope2"
    STEP0 = 150
    STEP_MAX = 3000
    SLOPE_GAIN = 1.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._z = 0.0
        self._last_dir = 0
        self._gen = None
        self._sig = SIG_FLOOR
        self._w = PEAK_W0
        self._p = TAIL_P0
        self._run_pts = []
        self._live = None

    # ── UI 介面 ──────────────────────────────────────────────────────────────
    def start(self, passes: int = 1):
        super().start(passes)
        self._log(f"[SAF2] algo={self.ALGO} 峰寬猜測 w={self._w:.0f} 尾巴冪次 p={self._p:.2f} "
                  f"行程±{TRAVEL_LIMIT} z={self._z:.0f}")
        self._run_pts = []
        self._gen = self._run()
        next(self._gen)

    def _do_coarse(self, score):
        if self._gen is None:
            return
        try:
            self._gen.send(float(score))
        except StopIteration:
            self._gen = None
        except Exception as e:
            self._gen = None
            self._log(f"[SAF2][ERR] {e!r}")
            self._finish(getattr(self, "_best_l", 0.0), f"error {e!r}")

    # ── 馬達 ────────────────────────────────────────────────────────────────
    def _zmove(self, dz, delay=None):
        n = max(MIN_MOVE_STEPS, int(round(abs(dz))))
        d = 1 if dz > 0 else -1
        if self._stopped or not self.enabled:
            return
        delay = delay or (FAST_DELAY if n >= FAST_MIN_STEPS else SPEED_DELAY)
        run_s = n * delay / 1e6
        self._z += d * n
        self._last_dir = d
        self._move_count += 1
        self._log(f"[SAF2][MOVE {self._move_count}] {'FWD' if d > 0 else 'REV'} {n} step "
                  f"@{delay}us ({run_s:.3f}s) → z={self._z:.0f}")
        self._motor_abort.clear()
        self._raw_move(run_s, delay, d > 0)
        self._last_move_time = time.time()
        self._eval_buf.clear()

    def _raw_move(self, run_s, delay, forward):
        if self.sync_move_fn is not None:
            self.sync_move_fn(run_s, delay, forward)
        elif self.mc is not None:
            self.mc.run_for(_c.COARSE_AXIS, run_s, delay_us=delay, forward=forward)
        else:
            time.sleep(run_s)

    def _goto_approach(self, zt, d):
        pre = zt - d * TAKEUP_STEPS
        if abs(pre - self._z) >= 1:
            self._zmove(pre - self._z)
        self._zmove(zt - self._z)

    def _meas(self):
        l = _ln((yield))
        self._note(l)
        return l

    def _note(self, l):
        self._last_l = l
        self._min_l = min(self._min_l, l)
        self._run_pts.append((self._z, l))
        if l > self._best_l:
            self._best_l = l
            self.best_score = math.exp(l)

    def _finish(self, l, reason):
        with self._lock:
            self.state = AutofocusState.DONE
            self.enabled = False
        self._stop_all_motors()
        self._notify()
        self._log_done_summary(math.exp(l), reason)

    # ── 主流程 ──────────────────────────────────────────────────────────────
    def _run(self):
        self._best_l, self._min_l = -1e9, 1e9
        self._land_retries = 0
        ls = []
        for _ in range(NOISE_EVALS):
            ls.append(_ln((yield)))
        l0 = statistics.median(ls)
        self._sig = max(SIG_K * statistics.stdev(ls), SIG_FLOOR)
        self._note(l0)
        self._log(f"[SAF2][NOISE] start={math.exp(l0):.1f} 雜訊門檻 {self._sig:.3f} ln")
        d, lcur = 1, l0
        for rnd in range(MAX_ROUNDS):
            region = yield from self._search(lcur, d, rnd)
            if region is None:
                return
            zc, w, d = region
            res = yield from self._refine(zc, w, d)
            if res == "ok":
                return
            if isinstance(res, tuple):          # ("edge", 方向):峰在掃描範圍外,朝那邊繼續
                d = res[1]
            lcur = self._last_l
            self._log(f"[SAF2] 第 {rnd + 1} 輪不是峰({res}) → 繼續搜尋 dir={d:+d}")
        self._finish(self._best_l, "FAIL no peak after rounds")

    # ── 共用:細掃 → 擬合 → 深度檢查 → 落點 ─────────────────────────────────
    def _refine(self, zc, w, d, depth=0):
        W = 1.5 * w
        sf = min(250.0, max(MIN_MOVE_STEPS, 0.35 * w))
        self._goto_approach(zc - d * W, d)
        ls = []
        for _ in range(3):
            ls.append((yield from self._meas()))
        self._sig = max(SIG_K * statistics.stdev(ls), SIG_FLOOR)
        pts = [(self._z, statistics.median(ls))]
        extended = 0
        while True:
            self._zmove(d * sf)
            l = yield from self._meas()
            pts.append((self._z, l))
            i = max(range(len(pts)), key=lambda k: pts[k][1])
            after = len(pts) - 1 - i
            covered = d * (self._z - (zc - d * W)) >= 2 * W
            passed = after >= 2 and pts[i][1] - l > max(self._sig, EDGE_DROP_MIN)
            if passed or len(pts) >= 30:
                break
            if covered and after >= 2:
                break
            if covered and after < 2 and extended < W:    # 最高點還在尾端 → 往前延伸
                extended += sf
                continue
            if covered:
                break
        i = max(range(len(pts)), key=lambda k: pts[k][1])
        lmax = pts[i][1]
        dl, dr = lmax - pts[0][1], lmax - pts[-1][1]
        self._log(f"[SAF2][FINE] {len(pts)} 點 步距 {sf:.0f} 峰頂 {math.exp(lmax):.1f}@{pts[i][0]:.0f} "
                  f"兩端下降 {dl:.2f}/{dr:.2f} ln")
        if i == 0:
            return ("edge", -d)
        if i == len(pts) - 1:
            return ("edge", d)
        if min(dl, dr) < EDGE_DROP_MIN:
            if depth == 0 and max(dl, dr) < EDGE_DROP_MIN:
                # 兩端都幾乎沒降:可能峰比猜的寬很多 → 用 3 倍寬再掃一次
                self._log("[SAF2][FINE] 兩端幾乎沒降 → 以 3 倍峰寬再掃一次")
                return (yield from self._refine(pts[i][0], 3 * w, d, depth + 1))
            return "shallow"
        win = [q for q in pts[max(0, i - 3):i + 4] if q[1] >= lmax - 0.7]
        if len(win) < 3 and depth == 0:
            # 峰頂附近不到 3 點 → 峰比細掃步距還窄,用更小的寬度再掃一次
            self._log(f"[SAF2][FINE] 峰頂只掃到 {len(win)} 點 → 峰比猜的窄,以寬度 {0.6 * sf:.0f} 再細掃")
            return (yield from self._refine(pts[i][0], max(2 * MIN_MOVE_STEPS, 0.6 * sf), d, depth + 1))
        fit = _fit_peak(win)
        zh, lh = (fit[0], fit[1]) if fit else (pts[i][0], lmax)
        w_meas = math.sqrt(2) * fit[2] if fit else None
        if w_meas and w_meas < 0.5 * w and depth == 0:
            # 峰比猜的窄很多 → 用量到的寬度再細掃一次,取樣才夠密
            self._log(f"[SAF2][FINE] 量到峰寬 {w_meas:.0f} 遠小於猜測 {w:.0f} → 以新寬度再細掃")
            return (yield from self._refine(zh, w_meas, d, depth + 1))
        if w_meas:
            self._learn_width(w_meas)
        self._log(f"[SAF2][FIT] 頂點 z={zh:.0f} 預測 {math.exp(lh):.1f} 峰寬 "
                  f"{'%.0f' % w_meas if w_meas else 'NA'}")
        yield from self._land(zh, lh, lmax, d, w)
        return "ok"

    def _learn_width(self, w_meas):
        self._w = 0.5 * self._w + 0.5 * min(max(w_meas, 30.0), 3000.0)

    def _land(self, zh, lh, lmax, d, w):
        self._goto_approach(zh, d)
        l = max((yield from self._meas()), (yield from self._meas()))
        expect = min(lh, lmax)
        ok = l >= expect - self._sig
        self._log(f"[SAF2][LAND] z={self._z:.0f} S={math.exp(l):.1f} 預期≥{math.exp(expect - self._sig):.1f} "
                  f"→ {'OK' if ok else '偏低'}")
        if not ok and self._land_retries < MAX_LAND_RETRY:
            self._land_retries += 1
            res = yield from self._refine(zh, max(MIN_MOVE_STEPS * 3, 0.6 * w), d, depth=1)
            if res == "ok":
                return
        self._after_success()
        self._finish(l, "converged" if ok else "landing below expected")

    def _after_success(self):
        pass

    # ── 搜尋策略:slope2(停步爬坡) ───────────────────────────────────────────
    def _search(self, l_start, d, rnd):
        """回傳 (峰位置猜測 zc, 峰寬猜測 w, 細掃方向 d);找不到回 None(已收尾)。"""
        step = self.STEP0 if rnd == 0 else 4 * self.STEP0
        origin = self._z
        samples = [(self._z, l_start)]
        reversed_once = False
        max_step = step
        while True:
            self._zmove(d * step)
            l = yield from self._meas()
            prev = samples[-1][1]
            samples.append((self._z, l))
            i = max(range(len(samples)), key=lambda k: samples[k][1])
            lmax, lfirst = samples[i][1], samples[0][1]
            n_up = sum(1 for q in samples[1:] if q[1] - lfirst > self._sig)
            rose = n_up >= 2 or lmax - lfirst > 2 * self._sig
            n_dn = sum(1 for q in samples[i + 1:] if lmax - q[1] > self._sig)
            fell = lmax - l > self._sig and (n_dn >= 2 or lmax - l > 2 * self._sig)
            self._log(f"[SAF2][SWEEP] dir={d:+d} z={self._z:.0f} S={math.exp(l):.1f} Δ={l - prev:+.3f} step={step:.0f}")
            if rose and fell and i > 0:
                zl, zr = samples[i - 1][0], samples[i + 1][0]
                return samples[i][0], max(abs(zr - zl) / 3.0, MIN_MOVE_STEPS * 2), d
            if fell and not rose:
                if not reversed_once:
                    reversed_once = True
                    self._log("[SAF2] 起步即下降 → 反向")
                    self._zmove((origin - d * self.STEP0) - self._z)
                    d, step = -d, self.STEP0
                    samples = [(self._z, (yield from self._meas()))]
                    continue
                return origin, max(self._w, max_step), d
            dl = l - prev
            if dl > self._sig / 2:
                g = dl / max(step, 1.0)
                step = min(self.STEP_MAX, 4 * step, max(MIN_MOVE_STEPS, self.SLOPE_GAIN / g))
            elif abs(dl) <= self._sig / 2 and not rose:
                step = min(self.STEP_MAX, 2 * step)
            max_step = max(max_step, step)
            if abs(self._z - origin) > TRAVEL_LIMIT:
                if not reversed_once:
                    reversed_once = True
                    self._log(f"[SAF2] 單側 {TRAVEL_LIMIT} step 無峰 → 回出發點搜另一側")
                    self._zmove(origin - self._z)
                    d, step = -d, self.STEP0
                    samples = [(self._z, (yield from self._meas()))]
                    continue
                self._log("[SAF2] 兩側都找不到峰 → 回出發點")
                self._zmove(origin - self._z)
                self._finish(self._best_l, "FAIL no peak")
                return None


class TailFitAF(SmartAF2):
    """用峰形模型 S ∝ 1/(1+(d/w)^p) 從尾巴上的幾個點直接估出峰位置,跳過去。"""
    ALGO = "tailfit"
    MAX_JUMPS = 6
    PROBE = 400

    def _search(self, l_start, d, rnd):
        pts = [(self._z, l_start)]
        origin = self._z
        # 先探一步決定方向(持平就加大探距)
        probe = self.PROBE
        while True:
            self._zmove(d * probe)
            l = yield from self._meas()
            pts.append((self._z, l))
            if abs(l - pts[-2][1]) > self._sig or probe >= 3200:
                break
            probe *= 2
        if l < pts[-2][1]:
            d = -d
        for j in range(self.MAX_JUMPS):
            z0, lnA, res = _fit_z0(pts, self._w, self._p)
            here = pts[-1][1]
            pred_here = lnA + math.log(_peak_shape(self._z - z0, self._w, self._p))
            self._log(f"[SAF2][TAILFIT] {len(pts)} 點擬合 → 峰≈z {z0:.0f}(距 {z0 - self._z:+.0f}) "
                      f"峰高≈{math.exp(lnA):.0f} 殘差 {res:.4f}")
            dist = z0 - self._z
            if abs(dist) < 1.5 * self._w or here >= lnA - 1.0:
                # 已在峰附近(或已達預測峰高的 37%)→ 交給細掃
                return z0, self._w, (1 if dist >= 0 else -1) if abs(dist) > 1 else d
            if abs(self._z + dist - origin) > TRAVEL_LIMIT or res > 0.05:
                self._log("[SAF2][TAILFIT] 模型不可信或超出行程 → 改用停步爬坡")
                return (yield from SmartAF2._search(self, pts[-1][1], 1 if dist > 0 else -1, rnd))
            jump = dist * 0.85                       # 少跳一點,從同一側進入峰區
            jump = math.copysign(min(abs(jump), 12000.0), jump)
            self._zmove(jump)
            l = yield from self._meas()
            pts.append((self._z, l))
        return (yield from SmartAF2._search(self, pts[-1][1], d, rnd))

    def _after_success(self):
        # 學峰形:以本趟所有點、已知峰位置,格點搜尋 (w, p)
        pts = [q for q in self._run_pts]
        if len(pts) < 8:
            return
        z0 = self._z
        z = np.array([q[0] for q in pts], float)
        l = np.array([q[1] for q in pts], float)
        best = None
        for w in np.geomspace(40, 2500, 60):
            for p in np.linspace(1.0, 2.5, 16):
                lf = np.log(1.0 / (1.0 + (np.abs(z - z0) / w) ** p))
                lnA = (l - lf).mean()
                r = ((l - lf - lnA) ** 2).mean()
                if best is None or r < best[0]:
                    best = (r, w, p)
        if best:
            self._w, self._p = 0.5 * self._w + 0.5 * best[1], 0.5 * self._p + 0.5 * best[2]
            self._log(f"[SAF2][LEARN] 峰形 w={best[1]:.0f} p={best[2]:.2f}(殘差 {best[0]:.4f})"
                      f" → 下次用 w={self._w:.0f} p={self._p:.2f}")

    def _learn_width(self, w_meas):
        pass    # 由 _after_success 的整體擬合負責


class LiveSeekAF(SmartAF2):
    """連續邊走邊測:最快速一路掃,分數升後降到一半就煞車,依時間換算峰位置。"""
    ALGO = "liveseek"
    DROP_STOP = math.log(2)          # 從最高點降一半 → 已過峰
    WRONG_DIR_DROP = 0.15            # 一路往下降 0.15 ln(≈14%,沒升過)→ 方向錯,早點回頭
    LATENCY_S = 0.03                 # 影像延遲(約 1.5 幀)

    def _search(self, l_start, d, rnd):
        origin = self._z
        tried = 0
        while tried < 2:
            tried += 1
            # 此方向最遠可到 origin + d·TRAVEL_LIMIT
            r = yield from self._live_sweep(d, TRAVEL_LIMIT - d * (self._z - origin))
            kind, info = r
            if kind == "peak":
                zmax, w_est = info
                return zmax, max(w_est, 2 * MIN_MOVE_STEPS), d
            self._log(f"[SAF2][LIVE] {'方向錯' if kind == 'wrong' else '走到行程上限仍無峰'} → 反向")
            d = -d
        self._log("[SAF2][LIVE] 兩側都沒掃到峰 → 回出發點")
        self._zmove(origin - self._z)
        self._finish(self._best_l, "FAIL no peak")
        return None

    def _live_sweep(self, d, max_dist):
        v = 1e6 / LIVE_DELAY
        run_s = max(0.1, max_dist) / v
        lv = {"t": [], "l": [], "t0": None, "l0": None, "max": -1e9, "stop": None, "d": d}
        self._live = lv
        z_start = self._z
        self._move_count += 1
        self._log(f"[SAF2][LIVE] 連續掃描 dir={d:+d} 最多 {max_dist:.0f} step @{LIVE_DELAY}us")
        done = threading.Event()
        self._move_in_progress = True
        self._motor_abort.clear()
        self._last_dir = d

        def _run():
            t0 = time.time()
            lv["t0"] = t0
            try:
                self._raw_move(run_s, LIVE_DELAY, d > 0)
            finally:
                lv["t1"] = time.time()
                self._last_move_time = lv["t1"]
                self._move_in_progress = False
                done.set()
        self._move_thread = threading.Thread(target=_run, daemon=True)
        self._move_thread.start()
        l_end = yield from self._meas()              # 移動結束、穩定後的第一個評分
        self._live = None
        moved = v * (lv["t1"] - lv["t0"])
        self._z = z_start + d * moved
        self._log(f"[SAF2][LIVE] 停在 z={self._z:.0f}(走 {moved:.0f} step)原因={lv['stop'] or '行程上限'}")
        if lv["stop"] == "peak":
            ts, ls = np.array(lv["t"]), np.array(lv["l"])
            k = int(ls.argmax())
            zmax = z_start + d * v * (ts[k] - lv["t0"] - self.LATENCY_S)
            half = ls >= ls[k] - math.log(2)
            idx = np.where(half)[0]
            w_est = v * (ts[idx.max()] - ts[idx.min()]) / 2 if len(idx) >= 2 else self._w
            self._log(f"[SAF2][LIVE] 峰≈z {zmax:.0f} S≈{math.exp(ls[k]):.1f} 半高半寬≈{w_est:.0f}")
            return "peak", (zmax, w_est)
        return ("wrong" if lv["stop"] == "wrong" else "limit"), None

    def _update_during_move(self, raw_score):
        lv = self._live
        if lv is None or lv["t0"] is None:
            return
        l = _ln(raw_score)
        lv["t"].append(time.time())
        lv["l"].append(l)
        if len(lv["l"]) < 3:
            return
        lm = statistics.median(lv["l"][-3:])        # 3 幀中位數去單幀雜訊
        if lv["l0"] is None:
            lv["l0"] = lm
        lv["max"] = max(lv["max"], lm)
        rose = lv["max"] - lv["l0"] > 2 * self._sig
        if rose and lv["max"] - lm > self.DROP_STOP:
            lv["stop"] = "peak"
        elif not rose and lv["l0"] - lm > max(self.WRONG_DIR_DROP, 3 * self._sig):
            lv["stop"] = "wrong"
        if lv["stop"]:
            self._motor_abort.set()
