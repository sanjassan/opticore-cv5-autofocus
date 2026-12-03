"""0919 SmartAF — 用「斜率 + 雜訊顯著性 + 拋物線擬合」找峰,不靠絕對分數門檻。

舊版(controller.py)的判斷大量依賴 FOCUS_GOOD_MIN=120 這種「幾分以上算焦區」的常數,
但分數大小會隨樣品/晶粒/光源變化(0918 同一片:真峰 170~1100 都有),常數一換場景就失準。

這裡改成只看「相對變化」:
  1. 分數一律取 ln → 只剩比例,和樣品亮暗、紋理多寡無關。
  2. 開頭原地量 6 次 → 估出雜訊 σ;變化要大於 SIG_K·σ(下限 SIG_FLOOR)才算「真的變了」。
  3. 單向掃描爬坡,步距由斜率決定:斜率小(遠在尾巴)→ 大步;斜率大(靠近峰)→ 小步。
  4. 過峰(最高點在中間、兩側都顯著較低)→ 對 ln 分數做拋物線擬合 = 高斯峰頂點,
     拿到次步距精度的峰位置;取樣太疏就在峰附近單向細掃一次再擬合。
  5. 落點一律「先退過頭 TAKEUP 再同向逼近」,與取樣方向一致 → 吃掉齒隙。
  6. 細掃後檢查「峰形」:整段像一座山(二次擬合 R² ≥ SHAPE_R2_MIN)或最高點比中位數高出 2 倍雜訊,
     兩者皆否 → 判定只是雜訊,加大步距繼續找。
  7. 落點後再量一次,比預期峰值低超過雜訊就自動重來(最多 2 次)。

ModelAF(AF_ALGO=model)另外記住上一趟的峰位置/峰值/峰寬,下一趟先依模型判斷要不要搜、
往哪個方向、跳多遠。

位置單位 = 馬達 step(= 運轉秒數 ÷ delay_us);短距離用 SPEED_DELAY,長距離用 FAST_DELAY。
"""

import math
import statistics
import time

import numpy as np

from align.af import controller as _c
from align.af.controller import AutofocusController, AutofocusState

# ── 物理量(不是分數門檻) ─────────────────────────────────────────────────────
SPEED_DELAY = _c.COARSE_SPEED   # µs/step(2200 → 約 455 step/s);位置以 step 計,跨速度可加總
FAST_DELAY = 900                # 長距離(≥ FAST_MIN_STEPS)改用舊版 SEEK 的速度,約 1111 step/s
FAST_MIN_STEPS = 300
MIN_MOVE_STEPS = 18             # 0.04 s:再短馬達可能不動
TAKEUP_STEPS = 150              # 反向時多退的量,需 > 齒隙(舊版 BACKLASH_TAKEUP 6u@2600 ≈ 115 step)
STEP0 = 40                      # 起始步距(約峰寬 σ 的 2/3)
STEP_MAX = 600                  # 單步上限
TRAVEL_LIMIT = 8000             # 單一方向最遠搜尋距離
# ── 統計參數 ────────────────────────────────────────────────────────────────
NOISE_EVALS = 6                 # 開頭原地量幾次估雜訊(3 次在極模糊處會嚴重低估)
SIG_K = 4.0                     # 顯著 = 變化 > SIG_K × 雜訊標準差
SIG_FLOOR = 0.03                # 顯著性下限(ln 單位,約 3%)
SLOPE_GAIN = 1.0                # 下一步距 ≈ SLOPE_GAIN / 斜率(d lnS / dz)
MAX_LAND_RETRY = 2
SHAPE_R2_MIN = 0.5              # 細掃峰形判定(見 _shape_r2)
MAX_SEARCH_ROUNDS = 3           # 細掃判定為雜訊後,最多重新搜尋幾輪
PRIOR_MIN_PROM = 1.0            # ModelAF:上次峰需比最低點高 e^1≈2.7 倍才採信


def _ln(v):
    return math.log(max(float(v), 1e-3))


def _fit_peak(pts):
    """對 [(z, lnS)] 做二次擬合 → (頂點 z, 頂點 lnS, 峰寬 σ);凹向下且頂點在範圍內才回傳。"""
    if len(pts) < 3:
        return None
    z = np.array([p[0] for p in pts], dtype=float)
    l = np.array([p[1] for p in pts], dtype=float)
    zc = z.mean()
    try:
        a, b, c = np.polyfit(z - zc, l, 2)
    except Exception:
        return None
    if not a < 0:
        return None
    zv = -b / (2 * a)
    if zv < (z.min() - zc) or zv > (z.max() - zc):
        return None
    return zc + zv, c - b * b / (4 * a), math.sqrt(-1.0 / (2 * a))


def _shape_r2(pts):
    """整段細掃對 ln 分數做二次擬合的 R²(凹向下才算):像一座山 → 接近 1;純雜訊 → 接近 0。"""
    if len(pts) < 5:
        return 0.0
    z = np.array([p[0] for p in pts], dtype=float)
    l = np.array([p[1] for p in pts], dtype=float)
    z -= z.mean()
    coef = np.polyfit(z, l, 2)
    if coef[0] >= 0:
        return 0.0
    ss_tot = float(((l - l.mean()) ** 2).sum())
    if ss_tot <= 0:
        return 0.0
    return 1.0 - float(((l - np.polyval(coef, z)) ** 2).sum()) / ss_tot


def _top_window(samples):
    """取最高點與左右各 2 點中,分數不低於最高點 e^-1.2(≈30%)者,供擬合。"""
    i = max(range(len(samples)), key=lambda k: samples[k][1])
    lmax = samples[i][1]
    win = [p for p in samples[max(0, i - 2):i + 3] if p[1] >= lmax - 1.2]
    return i, win


class SmartAF(AutofocusController):
    ALGO = "slope"
    USE_PRIOR = False

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._z = 0.0          # 指令位置(step),跨趟累積
        self._last_dir = 0
        self._prior = None     # ModelAF 用:上一趟 {z, l, sigma}
        self._gen = None
        self._sig = SIG_FLOOR

    # ── 與 UI 的介面 ────────────────────────────────────────────────────────

    def start(self, passes: int = 1):
        super().start(passes)       # 重置狀態、開 log、寫標頭;passes 在此演算法中不使用
        self._log(f"[SAF] algo={self.ALGO} speed={SPEED_DELAY}us/step takeup={TAKEUP_STEPS} "
                  f"sig_k={SIG_K} sig_floor={SIG_FLOOR} z={self._z:.0f} prior={self._prior}")
        self._gen = self._run()
        next(self._gen)

    def _do_coarse(self, score: float):
        # 基底 update() 會在馬達停穩、取完 EVAL_FRAMES 中位數後呼叫這裡
        if self._gen is None:
            return
        try:
            self._gen.send(float(score))
        except StopIteration:
            self._gen = None
        except Exception as e:
            self._gen = None
            self._log(f"[SAF][ERR] {e!r}")
            self._finish(self._best_l if hasattr(self, "_best_l") else 0.0, f"error {e!r}")

    def manual_step(self, axis, steps, forward, speed=800):
        # UI 手動點動也走 _motor_step;這裡只把位移記進 _z(速度不同,僅為近似)
        super().manual_step(axis, steps, forward, speed)
        run_s = max(steps * _c.STEP_TIME, _c.MIN_RUN_SECONDS)
        self._z += (1 if forward else -1) * run_s * 1e6 / max(1, speed)

    # ── 馬達 ────────────────────────────────────────────────────────────────

    def _zmove(self, dz: float):
        n = max(MIN_MOVE_STEPS, int(round(abs(dz))))
        d = 1 if dz > 0 else -1
        if self._stopped or not self.enabled:
            return 0
        delay = FAST_DELAY if n >= FAST_MIN_STEPS else SPEED_DELAY
        run_s = n * delay / 1e6
        self._z += d * n
        flip = self._last_dir != 0 and d != self._last_dir
        self._last_dir = d
        self._move_count += 1
        self._log(f"[SAF][MOVE {self._move_count}] {'FWD' if d > 0 else 'REV'} {n} step "
                  f"({run_s:.3f}s) → z={self._z:.0f}{'  ↺反向' if flip else ''}")
        self._motor_abort.clear()
        if self.sync_move_fn is not None:
            self.sync_move_fn(run_s, delay, d > 0)
        elif self.mc is not None:
            self.mc.run_for(_c.COARSE_AXIS, run_s, delay_us=delay, forward=d > 0)
        else:
            time.sleep(run_s)
        self._last_move_time = time.time()
        self._eval_buf.clear()
        return d * n

    def _goto_approach(self, z_target: float, d: int):
        """到 z_target,且最後一段一定是朝 d 方向走(先退過頭 TAKEUP 再逼近)。"""
        pre = z_target - d * TAKEUP_STEPS
        if abs(pre - self._z) >= 1:
            self._zmove(pre - self._z)
        self._zmove(z_target - self._z)

    def _note(self, l):
        self._last_l = l
        self._min_l = min(self._min_l, l)
        if l > self._best_l:
            self._best_l = l
            self.best_score = math.exp(l)

    # ── 主流程(generator:每個 yield 等一次評分) ─────────────────────────────

    def _run(self):
        self._best_l = -1e9
        self._min_l = 1e9
        l0s = []
        for _ in range(NOISE_EVALS):
            l0s.append(_ln((yield)))
        l0 = statistics.median(l0s)
        rho = statistics.stdev(l0s)
        self._sig = sig = max(SIG_K * rho, SIG_FLOOR)
        self._note(l0)
        self._log(f"[SAF][NOISE] start={math.exp(l0):.1f} 雜訊 σ={rho:.4f}(ln) → 顯著門檻 {sig:.3f}"
                  f"(≈{(math.exp(sig) - 1) * 100:.1f}%)")

        d0, step0 = 1, STEP0
        if self.USE_PRIOR and self._prior:
            decided = yield from self._use_prior(l0)
            if decided is not None:
                d0, step0 = decided
            else:
                return

        l_cur = l0
        for rnd in range(MAX_SEARCH_ROUNDS):
            res = yield from self._bracket(l_cur, d0, step0)
            if res is None:
                return
            kind, d, info = res
            if kind == "swept":
                samples, step_used = info
                i, win = _top_window(samples)
                fit = _fit_peak(win)
                sigma = fit[2] if fit else None
                # 取樣疏時擬合會被長尾巴拉寬(σ 偏大)→ 另外要求步距本身就小(≤ 2×STEP0)
                # 捷徑也要先通過峰形檢查,否則一律細掃(細掃會再判斷是不是雜訊)
                dense = (fit is not None and step_used <= 2 * STEP0
                         and step_used <= max(1.5 * MIN_MOVE_STEPS, 0.8 * sigma)
                         and _shape_r2(samples) >= SHAPE_R2_MIN)
                self._log(f"[SAF][BRACKET] 過峰 dir={d:+d} 取樣 {len(samples)} 點 步距 {step_used:.0f} "
                          f"峰≈{math.exp(samples[i][1]):.1f}@{samples[i][0]:.0f} "
                          f"擬合={'z=%.0f σ=%.0f' % (fit[0], fit[2]) if fit else '失敗'} "
                          f"{'→ 取樣夠密,直接落點' if dense else '→ 峰附近細掃'}")
                if dense:
                    yield from self._land(fit[0], fit[1], samples[i][1], d, sigma, retry=0)
                    return
                zc = fit[0] if fit else samples[i][0]
                W = 1.5 * step_used
                sf = min(60.0, max(MIN_MOVE_STEPS, 0.6 * sigma if sigma else step_used / 4))
            else:  # "near": 兩個方向都往下 → 峰就在出發點附近
                zc, W = info
                sf = max(MIN_MOVE_STEPS, min(60.0, W / 4))
                self._log(f"[SAF][BRACKET] 兩側皆下降 → 峰在 z≈{zc:.0f} ±{W:.0f} 附近,細掃")
            if (yield from self._refine(zc, W, sf, d, retry=0)):
                return
            # 細掃看不出峰形 → 剛才只是雜訊,從這裡用較大步距繼續找
            l_cur, d0, step0 = self._last_l, d, 4 * STEP0
        self._finish(self._best_l, "FAIL no clear peak")

    def _bracket(self, l_start, d, step):
        """單向爬坡直到過峰。回傳 ("swept", d, (samples, step)) 或 ("near", d, (zc, W));失敗回 None。"""
        origin = self._z
        samples = [(self._z, l_start)]
        reversed_once = False
        max_step = step
        while True:
            self._zmove(d * step)
            l = _ln((yield))
            self._note(l)
            prev_l = samples[-1][1]
            samples.append((self._z, l))
            i = max(range(len(samples)), key=lambda k: samples[k][1])
            lmax, lfirst = samples[i][1], samples[0][1]
            # 真的上升:≥2 點顯著高於起點,或單點高出 2 倍門檻(避免單一雜訊尖峰被當成峰)
            n_up = sum(1 for p in samples[1:] if p[1] - lfirst > self._sig)
            rose = n_up >= 2 or lmax - lfirst > 2 * self._sig
            n_down = sum(1 for p in samples[i + 1:] if lmax - p[1] > self._sig)
            fell = lmax - l > self._sig and (n_down >= 2 or lmax - l > 2 * self._sig)
            self._log(f"[SAF][SWEEP] dir={d:+d} z={self._z:.0f} S={math.exp(l):.1f} "
                      f"Δ={l - prev_l:+.3f} step={step:.0f} max={math.exp(lmax):.1f}@{samples[i][0]:.0f}")

            if rose and fell and 0 < i:
                return "swept", d, (samples, step)

            if fell and not rose:
                if not reversed_once:
                    # 一開始就往下 → 方向錯;回到出發點另一側繼續
                    reversed_once = True
                    self._log("[SAF] 起步即下降 → 反向搜尋另一側")
                    self._zmove((origin - d * step) - self._z)
                    d = -d
                    step = STEP0
                    l = _ln((yield))
                    self._note(l)
                    samples = [(self._z, l)]
                    continue
                # 兩邊都下降:峰在 origin 附近
                return "near", d, (origin, max(2 * STEP0, 1.5 * max_step))

            # 步距:顯著上升 → 依斜率;持平 → 加倍
            dl = l - prev_l
            if dl > self._sig / 2:
                g = dl / max(step, 1.0)
                step = min(STEP_MAX, 2 * step, max(MIN_MOVE_STEPS, SLOPE_GAIN / g))
            elif abs(dl) <= self._sig / 2 and not rose:
                step = min(STEP_MAX, step * 2)
            max_step = max(max_step, step)

            if abs(self._z - origin) > TRAVEL_LIMIT:
                if not reversed_once:
                    reversed_once = True
                    self._log(f"[SAF] 單側已走 {TRAVEL_LIMIT} step 仍無峰 → 回出發點搜另一側")
                    self._zmove(origin - self._z)
                    d = -d
                    step = STEP0
                    l = _ln((yield))
                    samples = [(self._z, l)]
                    origin = self._z
                    continue
                self._log("[SAF] 兩側都找不到峰 → 回到出發點")
                self._zmove(origin - self._z)
                self._finish(self._best_l, "FAIL no peak")
                return None

    def _refine(self, zc, W, sf, d, retry):
        """從 zc - d·W 朝 d 單向細掃 → 擬合 → 落點。"""
        self._goto_approach(zc - d * W, d)
        ls = []
        for _ in range(NOISE_EVALS):
            ls.append(_ln((yield)))
        self._sig = max(SIG_K * statistics.stdev(ls), SIG_FLOOR)    # 雜訊隨亮度/清晰度變,就地重估
        samples = [(self._z, statistics.median(ls))]
        self._note(samples[0][1])
        span = 2 * W
        while True:
            self._zmove(d * sf)
            l = _ln((yield))
            self._note(l)
            samples.append((self._z, l))
            i = max(range(len(samples)), key=lambda k: samples[k][1])
            lmax = samples[i][1]
            after = len(samples) - 1 - i
            passed = after >= 2 and lmax - l > self._sig
            covered = d * (self._z - (zc - d * W)) >= span
            self._log(f"[SAF][FINE] z={self._z:.0f} S={math.exp(l):.1f} max={math.exp(lmax):.1f}"
                      f"@{samples[i][0]:.0f}")
            if passed or (covered and after >= 2) or len(samples) >= 30:
                break
        i, win = _top_window(samples)
        prom = samples[i][1] - statistics.median(p[1] for p in samples)
        r2 = _shape_r2(samples)
        edge = i in (0, len(samples) - 1)
        if edge or (r2 < SHAPE_R2_MIN and prom < 2 * self._sig):
            why = "最高點在掃描邊界,峰不在範圍內" if edge else \
                f"R²={r2:.2f} 且最高比中位數只高 {prom:.3f} < 2×雜訊 {self._sig:.3f}"
            self._log(f"[SAF][SHAPE] 細掃看不出峰形({why})→ 繼續搜尋")
            return False
        fit = _fit_peak(win)
        if fit:
            zh, lh, sigma = fit        # _fit_peak 已保證頂點落在取樣範圍內
        else:
            zh, lh, sigma = samples[i][0], samples[i][1], None
        self._log(f"[SAF][FIT] 峰形 R²={r2:.2f} 頂點 z={zh:.0f} 預測峰 {math.exp(lh):.1f} σ="
                  f"{'%.0f' % sigma if sigma else 'NA'}(細掃最高 {math.exp(samples[i][1]):.1f})")
        yield from self._land(zh, lh, samples[i][1], d, sigma, retry)
        return True

    def _land(self, zh, lh, lmax, d, sigma, retry):
        self._goto_approach(zh, d)
        l1 = _ln((yield))
        l2 = _ln((yield))
        l = max(l1, l2)
        self._note(l)
        expect = min(lh, lmax)
        ok = l >= expect - self._sig
        self._log(f"[SAF][LAND] z={self._z:.0f} S={math.exp(l):.1f} 預期≥{math.exp(expect - self._sig):.1f}"
                  f" → {'OK' if ok else '偏低'}")
        if not ok and retry < MAX_LAND_RETRY:
            W = max(3 * MIN_MOVE_STEPS, 1.5 * (sigma or STEP0))
            if (yield from self._refine(zh, W, max(MIN_MOVE_STEPS, min(60.0, W / 4)), d, retry + 1)):
                return
            self._goto_approach(zh, d)      # 重掃看不出峰形 → 回到原本擬合的位置收尾
        # 突出度:峰比整趟最低點高多少(ln)。太小代表可能只是在尾巴上的雜訊,不給 ModelAF 採信
        self._prior = {"z": self._z, "l": l, "sigma": sigma or STEP0, "prom": l - self._min_l}
        self._finish(l, "converged" if ok else "landing below expected")

    def _use_prior(self, l0):
        return (yield from ())  # SmartAF 不用;ModelAF 覆寫

    def _finish(self, l_best, reason):
        with self._lock:
            self.state = AutofocusState.DONE
            self.enabled = False
        self._stop_all_motors()
        self._notify()
        self._log_done_summary(math.exp(l_best), reason)


class ModelAF(SmartAF):
    """SmartAF + 記住上一趟的峰(位置/分數/峰寬),下一趟先依模型決定方向與跳躍距離。"""
    ALGO = "model"
    USE_PRIOR = True

    def _use_prior(self, l0):
        p = self._prior
        if p.get("prom", 0.0) < PRIOR_MIN_PROM:
            self._log(f"[SAF][PRIOR] 上次的峰不夠突出(僅高於最低點 {p.get('prom', 0):.2f} ln)→ 不採信,一般搜尋")
            return 1, STEP0
        sigma = p["sigma"]
        gap = p["l"] - l0
        dz = p["z"] - self._z
        if gap <= self._sig:
            # 跟上一趟峰值一樣清楚 → 只在原地細掃確認
            W = max(2 * MIN_MOVE_STEPS, 1.5 * sigma)
            self._log(f"[SAF][PRIOR] 分數已達上次峰值({math.exp(l0):.1f} vs {math.exp(p['l']):.1f})"
                      f" → 原地細掃 ±{W:.0f}")
            if (yield from self._refine(self._z, W, max(MIN_MOVE_STEPS, min(60.0, 0.6 * sigma)),
                                        1, retry=0)):
                return None
            self._log("[SAF][PRIOR] 原地細掃看不出峰形 → 改一般搜尋")
            return 1, 4 * STEP0
        if abs(dz) >= 2 * MIN_MOVE_STEPS:
            d = 1 if dz > 0 else -1
            step = min(abs(dz) * 0.8, 4 * STEP_MAX)
            self._log(f"[SAF][PRIOR] 上次峰在 z={p['z']:.0f}(差 {dz:+.0f})→ 朝該方向先跳 {step:.0f}")
            return d, step
        # 位置沒被追蹤到(外部點動)→ 用峰寬估距離,方向未知先 +
        dist = sigma * math.sqrt(2 * max(gap, 0.0))
        step = min(STEP_MAX, max(STEP0, 0.5 * dist))
        self._log(f"[SAF][PRIOR] 比上次峰低 {gap:.2f}(ln),依峰寬 σ={sigma:.0f} 估距 {dist:.0f} → 步距 {step:.0f}")
        return 1, step
