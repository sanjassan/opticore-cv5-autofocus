"""0924 HybridAF — 快速連續粗掃 + 靜止細掃;延遲/峰寬/方向自我學習;log 逐點全記錄。

依 0923 實機 40 筆 log 的發現設計:
  1. 對焦程式每秒只收到約 10 個銳利度分數,影像延遲約 0.3 秒(0922 liveseek 假設 0.03 秒,
     峰位置因此偏 ~500 step,細掃落空重來,單次 29~39 秒)。
     → 延遲初值 0.30 秒,每次成功後用「粗掃看到的峰 vs 靜止細掃找到的峰」反推實際延遲並更新。
  2. 移動中的分數會模糊、而且有延遲 → pingpong 用移動中分數決定停點,落點常只有峰值的 82~85%。
     → 粗掃只負責「找到峰大概在哪」;最後定位一律「停下來量」(靜止細掃 3~6 點 + 拋物線擬合)。
  3. 四個版本都在 15000 step 行程上限處「分數正急速上升」時掉頭回原點(一趟 13~15 秒),
     操作人員只好手動停止;還有一次停穩後已是 1674 分(就在峰上)仍判定失敗。
     → 分數還在上升就不受軟上限限制(直到硬上限 AF_HARD_LIMIT);失敗時停在看過最清楚的位置,不回原點。
  4. 每趟剛起步時(加速、齒隙、延遲)分數會先掉,被誤判成「方向錯」。
     → 起步後 0.45 秒內的分數不拿來當基準。
  5. 操作人員習慣往同一個方向轉糊 → 記住上次找到峰的方向,下次先往那邊找。
  6. 停下後舊版只等 0.05 秒就量,但影像延遲 0.3 秒、快速煞車後還會晃:0923 log 一次快停後連續 4 個分數
     873/763/737/804(±8%),靜止時只有 ±2%。→ 每次停下後等「延遲 + 快速移動後 0.2 秒」才量。
  7. 按下按鈕時第一個分數常是轉糊前的舊畫面 → 量雜訊時丟掉第一個,用 MAD 穩健估計。
所有判斷仍是相對百分比(ln 分數差),沒有銳利度門檻。

log(使用者要求更詳細):
  - 每個分數都記一行:時間、估計位置、原始分數、3 點中位數、相對最高點、用途(粗掃/靜止/略過)
  - 每一趟:停止原因與觸發的數字、實際取樣率、移動中最高 vs 停下後靜止分數(模糊/延遲指標)
  - 學習值更新前後、各階段耗時、最後一行「結果」摘要
  - 同名 .csv:所有分數逐點,方便畫圖分析
"""

import json
import math
import os
import statistics
import threading
import time

from align.af import controller as _c
from align.af.controller import AutofocusController, AutofocusState
from align.af.smart2 import SmartAF2, _ln, _fit_peak

COARSE_DELAY = int(os.environ.get("AF_COARSE_DELAY", "366"))    # µs/step;舊版 SEEK 實際用過 366
RETURN_DELAY = 550
FINE_DELAY = 900
LAND_DELAY = 2200
TAKEUP_STEPS = 150
SOFT_LIMIT = int(os.environ.get("AF_TRAVEL_LIMIT", "15000"))      # 分數沒在上升時,單側最遠
HARD_LIMIT = int(os.environ.get("AF_HARD_LIMIT", "40000"))        # 分數還在上升也不超過
LAT0 = float(os.environ.get("AF_LATENCY", "0.30"))                # 影像延遲初值(秒)
W0 = 470.0                                                        # 峰半高半寬初值(step,0921/0923 實測)
NOISE_EVALS = 4          # 第一個丟掉(可能是按鈕前的舊畫面)
SIG_CAP = 0.05           # 雜訊估計上限:實測靜止雜訊 0.3~2%,>5% 代表量到的不是雜訊而是畫面還在變
FAST_SETTLE = 0.2        # 快速移動(≤600 µs)停下後額外等待,讓機構停穩
SETTLE_MARGIN = 0.1      # 延遲估計的保險(延遲比學到的長時,靜止量測仍會讀到移動中的畫面)
UNDERSAMPLED = 0.5       # 最高點兩側都掉超過 40%(ln 0.5)→ 峰比細掃步距窄,縮步重掃
SKIP_S = 0.45            # 每趟起步後這段時間的分數不當基準
RISE, DROP, WRONG = 0.05, 0.10, 0.08
ACCEPT = 0.03            # 落點 ≥ 靜止最高的 97% 即接受
FINE_MAX_POINTS = 9


class HybridAF(SmartAF2):
    ALGO = "hybrid"
    COARSE = COARSE_DELAY

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._lat = LAT0
        self._w_est = W0
        self._dir_prior = 1
        self._csv = None
        self._sweeps = []
        # 學習值存檔(跨程式重開仍記得);AF_LEARN_PATH=none 關閉(模擬器用,不碰實機檔案)
        lp = os.environ.get("AF_LEARN_PATH") or os.path.join(getattr(_c, "AF_LOG_DIR", "."),
                                                             f"af_{self.ALGO}_learned.json")
        self._learn_path = None if lp == "none" else lp
        if self._learn_path:
            try:
                with open(self._learn_path, encoding="utf-8") as f:
                    j = json.load(f)
                self._lat = float(j.get("latency_s", self._lat))
                self._w_est = float(j.get("half_width", self._w_est))
                self._dir_prior = 1 if int(j.get("dir", 1)) >= 0 else -1
            except Exception:
                pass

    # ── log / csv ───────────────────────────────────────────────────────────
    def _L(self, tag, msg):
        self._log(f"[HY][{tag}] {msg}")

    def _csv_row(self, *cols):
        if self._csv is None:
            return
        try:
            self._csv.write(",".join(str(c) for c in cols) + "\n")
        except Exception:
            pass

    def _phase(self, name):
        now = time.time()
        if self._ph_name is not None:
            self._ph_t[self._ph_name] = self._ph_t.get(self._ph_name, 0.0) + now - self._ph_start
        self._ph_name, self._ph_start = name, now

    def start(self, passes: int = 1):
        AutofocusController.start(self, passes)
        self._run_pts, self._ph_t, self._ph_name, self._ph_start = [], {}, None, time.time()
        self._t_run0 = time.time()
        self._travel = 0.0
        self._static = []           # (z, l) 靜止量測
        self._csv = None
        lp = getattr(self, "_log_path", None)
        if lp:
            try:
                self._csv = open(os.path.splitext(lp)[0] + ".csv", "w", encoding="utf-8")
                self._csv_row("t_s", "phase", "sweep", "moving", "z_est", "raw", "med3", "note")
            except Exception:
                self._csv = None
        self._L("PARAM", f"algo={self.ALGO} 粗掃 {self.COARSE}us 回程 {RETURN_DELAY}us 細掃 {FINE_DELAY}us "
                         f"軟上限 {SOFT_LIMIT} 硬上限 {HARD_LIMIT} step")
        self._L("PARAM", f"學習值:延遲 {self._lat:.3f}s 峰半寬 {self._w_est:.0f} step 先找方向 {self._dir_prior:+d}"
                         f"(檔案 {os.path.basename(self._learn_path) if self._learn_path else '不存檔'})")
        self._L("PARAM", f"門檻(相對):上升 {RISE:.0%} 過峰降 {DROP:.0%} 方向錯降 {WRONG:.0%} "
                         f"起步略過 {SKIP_S}s 落點接受 ≥{1 - ACCEPT:.0%}")
        self._sweep_no = 0
        self._sweeps = []
        self._gen = self._run()
        next(self._gen)

    # ── 靜止量測 ────────────────────────────────────────────────────────────
    def _static_meas(self, why):
        l = yield from self._meas()
        self._static.append((self._z, l))
        self._csv_row(f"{time.time() - self._t_run0:.3f}", self._ph_name, self._sweep_no, 0,
                      f"{self._z:.0f}", f"{math.exp(l):.2f}", "", why)
        return l

    def _move(self, dz, delay):
        n = int(round(abs(dz)))
        if n < 1:
            return
        self._travel += n
        self._zmove(dz, delay=delay)
        self._settle_after(delay)

    def _settle_after(self, delay):
        """停下後等 延遲 +(快速移動再加 FAST_SETTLE)才量;基底 update() 只等 SETTLE_SECONDS。"""
        extra = max(0.0, self._lat + SETTLE_MARGIN - _c.SETTLE_SECONDS) + (FAST_SETTLE if delay <= 600 else 0.0)
        self._last_move_time = time.time() + extra

    # ── 主流程 ──────────────────────────────────────────────────────────────
    def _run(self):
        self._best_l, self._min_l = -1e9, 1e9
        self._phase("量雜訊")
        ls = []
        for _ in range(NOISE_EVALS):
            ls.append((yield from self._static_meas("noise")))
        use = ls[1:]
        l0 = statistics.median(use)
        mad = 1.4826 * statistics.median(abs(x - l0) for x in use)
        raw_sig = max(mad, 0.003)
        self._sig = min(raw_sig, SIG_CAP)
        self._L("NOISE", f"起點 {math.exp(l0):.2f}  {NOISE_EVALS} 次:{', '.join(f'{math.exp(x):.2f}' for x in ls)}"
                         f"(第 1 次不用)  雜訊 σ={self._sig:.4f} ln"
                         f"{f'(原估 {raw_sig:.3f} 超過上限,畫面可能還在變)' if raw_sig > SIG_CAP else ''}")
        origin = self._z
        self._phase("粗掃")
        d = self._dir_prior
        found = None
        for attempt in range(3):
            lv = yield from self._coarse_sweep(d, origin)
            if lv["stop"] == "peak":
                found = (lv, d)
                break
            d = -d
            self._L("COARSE", f"第 {attempt + 1} 趟停止={lv['stop']} → 反向 dir={d:+d}")
        if found is None:
            zb = self._best_moving_z()
            self._L("FAIL", f"三趟都沒掃到峰 → 停到看過最清楚的位置 z≈{zb:.0f}(不回原點)")
            self._phase("回程")
            self._move(zb - self._z, RETURN_DELAY)
            yield from self._static_meas("fail-park")
            self._finish(self._best_l, "FAIL no peak")
            return
        lv, d = found
        zc, w = self._peak_from_sweep(lv, d)
        self._phase("細掃")
        ok, l_final = yield from self._fine(zc, w, d, lv)
        if ok:
            self._dir_prior = d
            self._save_learned()
        self._finish(l_final, "converged" if ok else "landing below expected")   # 學習寫完才收尾(收尾會關 log)

    # ── 粗掃(連續邊走邊測) ────────────────────────────────────────────────
    def _coarse_sweep(self, d, origin):
        self._sweep_no += 1
        v = 1e6 / self.COARSE
        room = HARD_LIMIT - d * (self._z - origin)
        run_s = max(0.2, room / v)
        lv = {"d": d, "t": [], "l": [], "m": [], "z": [], "base": None, "max": -1e9, "kmax": None,
              "stop": None, "why": "", "t0": None, "t1": None, "z0": self._z, "origin": origin, "v": v}
        self._live = lv
        self._sweeps.append(lv)
        self._L("SWEEP", f"#{self._sweep_no} dir={d:+d} {self.COARSE}us({v:.0f} step/s) 從 z={self._z:.0f} "
                         f"最遠 {room:.0f} step(軟上限 {SOFT_LIMIT} 只在分數不再上升時生效)")
        self._move_in_progress = True
        self._motor_abort.clear()
        self._last_dir = d
        self._move_count += 1

        def _run():
            lv["t0"] = time.time()
            try:
                self._raw_move(run_s, self.COARSE, d > 0)
            finally:
                lv["t1"] = time.time()
                self._settle_after(self.COARSE)
                self._move_in_progress = False
        self._move_thread = threading.Thread(target=_run, daemon=True)
        self._move_thread.start()
        l_stop = yield from self._static_meas(f"sweep{self._sweep_no}-stop")     # 停下、穩定後
        self._live = None
        moved = v * (lv["t1"] - lv["t0"])
        self._travel += moved
        self._z = lv["z0"] + d * moved
        if lv["stop"] is None:
            lv["stop"], lv["why"] = "hard", f"到硬上限 {HARD_LIMIT}"
        n, dur = len(lv["l"]), max(1e-3, lv["t1"] - lv["t0"])
        mmax = math.exp(lv["max"]) if lv["max"] > -1e8 else float("nan")
        self._L("SWEEP", f"#{self._sweep_no} 停止={lv['stop']}({lv['why']}) 走 {moved:.0f} step {dur:.2f}s  "
                         f"取樣 {n} 個 = {n / dur:.1f} Hz  移動中最高(3 點中位){mmax:.1f}  "
                         f"停下後靜止 {math.exp(l_stop):.1f}(靜止/移動最高 = {math.exp(l_stop) / mmax:.2f})")
        return lv

    def _update_during_move(self, raw_score):
        lv = self._live
        if lv is None or lv["t0"] is None:
            return
        t = time.time() - lv["t0"]
        l = _ln(raw_score)
        zc = lv["z0"] + lv["d"] * lv["v"] * t                     # 馬達此刻位置
        zi = lv["z0"] + lv["d"] * lv["v"] * max(0.0, t - self._lat)   # 這張影像對應的位置(扣延遲)
        lv["t"].append(t)
        lv["l"].append(l)
        lv["z"].append(zi)
        m = statistics.median(lv["l"][-3:])
        lv["m"].append(m)
        note = ""
        if t < SKIP_S:
            note = "起步略過"
        else:
            if lv["base"] is None and len([x for x in lv["t"] if x >= SKIP_S]) >= 3:
                lv["base"] = m
                note = "基準"
            if lv["base"] is not None:
                if m > lv["max"]:
                    lv["max"], lv["kmax"] = m, len(lv["m"]) - 1
                sig = self._sig
                rose = lv["max"] - lv["base"] >= max(RISE, 4 * sig)
                k5 = max(0, len(lv["m"]) - 6)
                rising = lv["m"][-1] - lv["m"][k5] >= max(0.02, 2 * sig)
                beyond_soft = lv["d"] * (zc - lv["origin"]) >= SOFT_LIMIT
                if rose and lv["max"] - m >= max(DROP, 4 * sig):
                    lv["stop"], lv["why"] = "peak", f"從最高降 {1 - math.exp(m - lv['max']):.0%}"
                elif not rose and lv["base"] - m >= max(WRONG, 4 * sig):
                    lv["stop"], lv["why"] = "wrong", f"沒升過就降 {1 - math.exp(m - lv['base']):.0%}"
                elif beyond_soft and not rising and not rose:
                    lv["stop"], lv["why"] = "soft", f"過軟上限 {SOFT_LIMIT} 且分數沒在上升"
                if beyond_soft and (rising or rose) and not lv.get("soft_note"):
                    lv["soft_note"] = True
                    note = "過軟上限但分數仍上升→繼續"
        rel = m - lv["max"] if lv["max"] > -1e8 else 0.0
        self._log(f"[HY][S] #{self._sweep_no} t={t:6.3f}s z≈{zi:8.0f} raw={raw_score:9.2f} med3={math.exp(m):9.2f} "
                  f"相對最高 {rel:+.3f}{' ' + note if note else ''}", echo=False)
        self._csv_row(f"{time.time() - self._t_run0:.3f}", self._ph_name, self._sweep_no, 1,
                      f"{zi:.0f}", f"{raw_score:.2f}", f"{math.exp(m):.2f}", note)
        if lv["stop"]:
            self._motor_abort.set()

    def _peak_from_sweep(self, lv, d):
        k = lv["kmax"]
        zc = lv["z"][k]
        top = lv["m"][k]
        idx = [i for i, m in enumerate(lv["m"]) if m >= top - math.log(2) and lv["t"][i] >= SKIP_S]
        w = self._w_est
        if len(idx) >= 2:
            w_obs = abs(lv["z"][max(idx)] - lv["z"][min(idx)]) / 2
            if 40 <= w_obs <= 3000:
                w = w_obs
        lv["z_unc"] = lv["z0"] + d * lv["v"] * lv["t"][k]
        self._L("PEAK", f"粗掃峰:t={lv['t'][k]:.2f}s 分數 {math.exp(top):.1f} 位置 z≈{zc:.0f}(已扣延遲 {self._lat:.2f}s;"
                        f"未扣 {lv['z_unc']:.0f})半高半寬≈{w:.0f} step")
        return zc, w

    def _best_moving_z(self):
        """所有粗掃中分數最高(3 點中位、略過起步)的影像位置;都沒有就原地。"""
        best = None
        for lv in self._sweeps:
            for i, m in enumerate(lv["m"]):
                if lv["t"][i] >= SKIP_S and (best is None or m > best[0]):
                    best = (m, lv["z"][i])
        return self._z if best is None else best[1]

    # ── 靜止細掃 ────────────────────────────────────────────────────────────
    def _fine(self, zc, w, d_coarse, lv):
        a = -d_coarse                      # 往回掃(粗掃已過峰)
        s = min(400.0, max(40.0, 0.5 * w))
        landed_low = refined = 0
        for restart in range(5):
            z_first = zc - a * s           # 從峰的「後方」開始,往 a 方向每步 s
            self._L("FINE", f"靜止細掃:從 z={z_first:.0f} 往 {a:+d} 每步 {s:.0f} step(延遲 {self._lat:.2f}s,峰寬 {w:.0f})")
            self._phase("回程")
            pre = z_first - a * TAKEUP_STEPS
            self._move(pre - self._z, RETURN_DELAY)
            self._move(z_first - self._z, FINE_DELAY)
            self._phase("細掃")
            pts = [(self._z, (yield from self._static_meas("fine")))]
            self._L("P", f"z={self._z:.0f} S={math.exp(pts[-1][1]):.1f}")
            while len(pts) < FINE_MAX_POINTS:
                self._move(a * s, FINE_DELAY)
                l = yield from self._static_meas("fine")
                pts.append((self._z, l))
                i = max(range(len(pts)), key=lambda k: pts[k][1])
                self._L("P", f"z={self._z:.0f} S={math.exp(l):.1f}  目前最高 {math.exp(pts[i][1]):.1f}@{pts[i][0]:.0f}")
                if 0 < i < len(pts) - 1 and pts[i][1] - l >= max(0.02, 2 * self._sig):
                    break
                if i == 0 and len(pts) >= 3 and pts[0][1] - l >= max(0.1, 4 * self._sig):
                    break                  # 第一點就是最高、之後一路下降 → 峰在起點後方,不用再往前掃
            i = max(range(len(pts)), key=lambda k: pts[k][1])
            if i == 0:
                self._L("FINE", "最高點在細掃起點 → 峰在更後面,往後挪再掃")
                zc = pts[0][0] - a * s
                continue
            if i == len(pts) - 1:
                self._L("FINE", "最高點在細掃終點 → 峰在更前面,往前挪再掃")
                zc = pts[-1][0] + a * s
                continue
            drop_l, drop_r = pts[i][1] - pts[i - 1][1], pts[i][1] - pts[i + 1][1]
            if min(drop_l, drop_r) > UNDERSAMPLED and refined < 2 and s > 20:
                refined += 1
                zc, s = pts[i][0], max(15.0, s / 3)
                self._L("FINE", f"最高點兩側都掉 {1 - math.exp(-drop_l):.0%}/{1 - math.exp(-drop_r):.0%} → 峰比步距窄,"
                                f"以最高點為中心、步距縮為 {s:.0f} 再掃")
                continue
            win = [p for p in pts[max(0, i - 2):i + 3] if p[1] >= pts[i][1] - 0.5]
            fit = _fit_peak(win)
            if fit:
                zh, lh, sg = fit
                w_meas = math.sqrt(2) * sg
            else:
                zh, lh, w_meas = pts[i][0], pts[i][1], None
            self._L("FIT", f"{len(win)} 點擬合 → 頂點 z={zh:.0f} 預測 {math.exp(lh):.1f}"
                           f"{f' 峰半寬≈{w_meas:.0f}' if w_meas else '(擬合失敗,用最高點)'}")
            ok, l_land = yield from self._land(zh, lh, pts[i][1], a)
            if ok:
                self._learn(lv, d_coarse, zh, w_meas)
                return True, l_land
            if landed_low >= 1:
                return False, l_land
            landed_low += 1
            zc, s = zh, max(40.0, s / 2)
            self._L("FINE", f"落點偏低 → 以擬合頂點為中心、步距減半({s:.0f})再細掃一次")
        self._L("FAIL", "細掃多次都沒把峰夾在中間 → 停在細掃最高點")
        i = max(range(len(pts)), key=lambda k: pts[k][1])
        ok, l_land = yield from self._land(pts[i][0], pts[i][1], pts[i][1], a)
        return False, l_land

    def _land(self, zh, lh, lmax, a):
        self._phase("落點")
        self._move((zh - a * TAKEUP_STEPS) - self._z, RETURN_DELAY)
        self._move(zh - self._z, LAND_DELAY)
        l = yield from self._static_meas("land")
        best_static = max(p[1] for p in self._static)
        ok = l >= best_static - max(ACCEPT, 3 * self._sig)
        self._L("LAND", f"z={self._z:.0f} S={math.exp(l):.1f}  本次靜止最高 {math.exp(best_static):.1f}  "
                        f"比例 {math.exp(l - best_static):.1%} → {'OK' if ok else '偏低'}")
        return ok, l

    # ── 學習 ────────────────────────────────────────────────────────────────
    def _learn(self, lv, d, z_true, w_meas):
        z_unc = lv.get("z_unc")
        if z_unc is not None:
            lat_obs = d * (z_unc - z_true) / lv["v"]
            old = self._lat
            if 0.0 <= lat_obs <= 1.2:
                self._lat = 0.5 * self._lat + 0.5 * lat_obs
            self._L("LEARN", f"延遲:粗掃峰(未扣延遲){z_unc:.0f} vs 靜止峰 {z_true:.0f} → 實測 {lat_obs:.3f}s;"
                             f"{old:.3f} → {self._lat:.3f}s" + ("" if 0.0 <= lat_obs <= 1.2 else "(超出合理範圍,不採用)"))
        if w_meas and 40 <= w_meas <= 3000:
            old = self._w_est
            self._w_est = 0.5 * self._w_est + 0.5 * w_meas
            self._L("LEARN", f"峰半寬:{old:.0f} → {self._w_est:.0f} step(本次 {w_meas:.0f})")

    def _save_learned(self):
        if not self._learn_path:
            return
        try:
            with open(self._learn_path, "w", encoding="utf-8") as f:
                json.dump({"latency_s": round(self._lat, 4), "half_width": round(self._w_est, 1),
                           "dir": self._dir_prior, "updated": time.strftime("%F %T")}, f, ensure_ascii=False)
        except Exception as e:
            self._L("LEARN", f"學習值存檔失敗:{e!r}")

    # ── 收尾摘要 ────────────────────────────────────────────────────────────
    def _finish(self, l, reason):
        self._phase(None)
        tot = time.time() - self._t_run0
        best = max((p[1] for p in self._static), default=l)
        self._L("SUMMARY", "各階段耗時 " + "  ".join(f"{k} {v:.1f}s" for k, v in self._ph_t.items() if k))
        self._L("SUMMARY", f"總移動 {self._travel:.0f} step  靜止量測 {len(self._static)} 次  粗掃 {self._sweep_no} 趟")
        self._L("RESULT", f"{reason}|起點 {math.exp(self._static[0][1]) if self._static else float('nan'):.1f} → "
                          f"終點 {math.exp(l):.1f}(本次靜止最高 {math.exp(best):.1f},{math.exp(l - best):.0%})|{tot:.1f} 秒")
        if self._csv is not None:
            try:
                self._csv.close()
            except Exception:
                pass
            self._csv = None
        super()._finish(l, reason)


class Hybrid550AF(HybridAF):
    """同 hybrid,粗掃用 550 µs(0922 版的速度)。366 µs 若模糊太重或馬達掉步,改測這版。"""
    ALGO = "hybrid550"
    COARSE = 550
