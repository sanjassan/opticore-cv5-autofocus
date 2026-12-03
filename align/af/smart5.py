"""0925 — 參考商用對焦做法的多個版本 + 全自動測試模式 + 每幀直送銳利度。

共用基底 AF5Base(以 0924 HybridAF 為底,smart4.py 不改):
  1. 全自動測試:AF_AUTOTEST=N 時,按一次「Start autofocus」會自己「轉糊 → 對焦」連續做 N 次。
     轉糊方向 = 上次找到峰方向的反方向(= 操作人員平常轉糊的方向),距離在
     AF_AUTOTEST_MIN~AF_AUTOTEST_DIST(預設 4000~12000 step)之間隨機。每次結果寫 [AT] 行,最後一張總表。
  2. 每幀直送銳利度(WANT_DIRECT_FOCUS=True 的版本):0923 log 顯示對焦程式只收到 ~10 個分數/秒、
     延遲 ~0.3 秒,原因是分數跟著「預覽畫面」回呼走,被 PREVIEW_UI_HZ=12 限速。
     改成相機每算一次銳利度就直接送給對焦程式,並附上拍攝時間戳(每幀都算只要 1.1 ms,約 6% 一顆核心)。
     → 取樣約 54 次/秒,延遲只剩相機本身的幾十毫秒。
  3. 速度保護:Sync Z 時 V3 速度 = V2 × 5.714,Arduino 以 16 位元 int 讀取,超過 32767 會回
     「ERR SPD TOO LOW」並拒絕 → V3 沿用舊速度、V2/V3 不同步(0923 截圖左下角就是這個錯誤;
     pingpong 最後一趟 6000 µs、原版 FINE_SPEED 9000 µs 都會觸發)。→ V2 一律 ≤ 5000 µs。

版本(ALGO):
  hybrid12    0924 hybrid 原樣(10 Hz 路徑,相機端不改)+ 自動測試 + 速度保護
  hybridhz    hybrid + 每幀直送(54 Hz)+ 拍攝時間戳
  hybridhz550 同上,粗掃 550 µs(366 µs 若畫面糊或馬達掉步時的備案)
  peakstop    每幀直送下「邊跑邊找最高點就停」:快掃找峰 → 中速反向,從最高點降 3% 就停,
              用拍攝時間回推最高點位置、退回去,停下量一次確認(不夠好才改靜止細掃)
  golden      粗掃夾住峰後,黃金分割法靜止搜尋(顯微鏡軟體常用,μManager OughtaFocus 用 Brent 法)
  segment     全程分段取樣「走一段、停下量」:大步 1500 → 中步 300 → 靜止細掃;不靠移動中的分數
"""

import math
import os
import random
import statistics
import threading
import time

from align.af import controller as _c
from align.af.smart2 import SmartAF2, _ln, _fit_peak
from align.af.smart4 import HybridAF
from align.af import smart4 as _h

V2_MAX_DELAY = 5000                        # V3 = V2×5.714 ≤ 32767 → V2 ≤ 5250,留一點餘裕
AUTOTEST_N = int(os.environ.get("AF_AUTOTEST", "0"))
AUTOTEST_MAX = int(os.environ.get("AF_AUTOTEST_DIST", "12000"))
AUTOTEST_MIN = int(os.environ.get("AF_AUTOTEST_MIN", "4000"))
LAT_DIRECT0 = float(os.environ.get("AF_LATENCY_DIRECT", "0.05"))   # 每幀直送時的延遲初值(秒)
GOLD = (math.sqrt(5) - 1) / 2


class AF5Base(HybridAF):
    ALGO = "hybrid12"
    COARSE = 366
    WANT_DIRECT_FOCUS = False
    SKIP = _h.SKIP_S                       # 起步略過(10 Hz:0.45 s;每幀直送:0.25 s)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._last_t_cap = None
        if self.WANT_DIRECT_FOCUS and not (self._learn_path and os.path.exists(self._learn_path)):
            self._lat = LAT_DIRECT0
        self._at = []
        self._cycle = 0
        self._cycle_end_hook = None       # 模擬器用:每次循環結束時呼叫
        self.autotest_n = AUTOTEST_N      # 0925 UI:介面的「全自動測試」按鈕可在執行前設定
        self.last_result = None           # 0925 UI:最後一次結果(給介面顯示)
        self.last_peak_z = None

    # ── 每幀直送 ────────────────────────────────────────────────────────────
    def tick_focus_direct(self, score, t_cap):
        """相機執行緒每算一次銳利度就呼叫(ui/app.py 在 WANT_DIRECT_FOCUS 時接上)。"""
        self._last_raw_focus = float(score)
        self._last_t_cap = float(t_cap)
        self._frame_seq += 1

    def _now_sample(self):
        """這個分數的時間:有拍攝時間戳就用它(延遲只剩相機本身),否則用收到的時間。"""
        return self._last_t_cap if (self.WANT_DIRECT_FOCUS and self._last_t_cap) else time.time()

    # ── 速度保護 ────────────────────────────────────────────────────────────
    def _move(self, dz, delay):
        if delay > V2_MAX_DELAY:
            self._L("SPEED", f"{delay}us 會讓 V3 速度溢位(ERR SPD TOO LOW)→ 改用 {V2_MAX_DELAY}us")
            delay = V2_MAX_DELAY
        super()._move(dz, delay)

    # ── 粗掃取樣(改用拍攝時間戳;其餘同 0924) ────────────────────────────────
    def _update_during_move(self, raw_score):
        lv = self._live
        if lv is None or lv["t0"] is None:
            return
        t = self._now_sample() - lv["t0"]
        l = _ln(raw_score)
        lat = self._lat
        zc = lv["z0"] + lv["d"] * lv["v"] * max(0.0, t)
        zi = lv["z0"] + lv["d"] * lv["v"] * max(0.0, t - lat)
        lv["t"].append(t)
        lv["l"].append(l)
        lv["z"].append(zi)
        m = statistics.median(lv["l"][-3:])
        lv["m"].append(m)
        note = ""
        rule = lv.get("rule", "coarse")
        # 0925:基準 = 出發前靜止量到的分數;最高點從起步 0.05 s 就開始記。
        # (0924 起步 0.45 s 內不看;起點離峰很近時,峰在這段時間就已經過去 → 誤判「方向錯」)
        if lv["base"] is None:
            lv["base"] = lv.get("l_start", m)
        if t >= 0.05 and m > lv["max"]:
            lv["max"], lv["kmax"] = m, len(lv["m"]) - 1
        if t < self.SKIP:
            note = "起步(方向判斷略過)"
        if lv["max"] > -1e8:
            sig = max(self._sig, self._live_noise(lv["l"]))
            rose = lv["max"] - lv["base"] >= max(_h.RISE, 4 * sig)
            k5 = max(0, len(lv["m"]) - 6)
            rising = lv["m"][-1] - lv["m"][k5] >= max(0.02, 2 * sig)
            beyond_soft = lv["d"] * (zc - lv["origin"]) >= _h.SOFT_LIMIT
            drop = lv.get("drop", _h.DROP)
            if rose and lv["max"] - m >= max(drop, 4 * sig):
                lv["stop"], lv["why"] = "peak", f"從最高降 {1 - math.exp(m - lv['max']):.0%}"
            elif t >= self.SKIP and not rose and lv["base"] - m >= max(_h.WRONG, 4 * sig):
                lv["stop"], lv["why"] = "wrong", f"沒升過就降 {1 - math.exp(m - lv['base']):.0%}"
            elif rule == "coarse" and t >= self.SKIP and beyond_soft and not rising and not rose:
                lv["stop"], lv["why"] = "soft", f"過軟上限 {_h.SOFT_LIMIT} 且分數沒在上升"
            if rule == "coarse" and beyond_soft and (rising or rose) and not lv.get("soft_note"):
                lv["soft_note"] = True
                note = "過軟上限但分數仍上升→繼續"
        rel = m - lv["max"] if lv["max"] > -1e8 else 0.0
        self._log(f"[HY][S] #{self._sweep_no} t={t:6.3f}s z≈{zi:8.0f} raw={raw_score:9.2f} med3={math.exp(m):9.2f} "
                  f"相對最高 {rel:+.3f}{' ' + note if note else ''}", echo=False)
        self._csv_row(f"{time.time() - self._t_run0:.3f}", self._ph_name, self._sweep_no, 1,
                      f"{zi:.0f}", f"{raw_score:.2f}", f"{math.exp(m):.2f}", note)
        if lv["stop"]:
            self._motor_abort.set()

    @staticmethod
    def _live_noise(ls):
        """掃描中即時估雜訊:最近 20 個分數的二次差分 MAD(升降趨勢不影響);×0.7 ≈ 3 點中位數後的雜訊。
        開頭只靜止量 3 次常會低估(例如在很糊、只剩底噪的地方),這裡用整趟的取樣補強。"""
        if len(ls) < 12:
            return 0.0
        x = ls[-20:]
        d2 = [x[i + 1] - 2 * x[i] + x[i - 1] for i in range(1, len(x) - 1)]
        med = statistics.median(d2)
        return 0.7 * 1.4826 * statistics.median(abs(v - med) for v in d2) / math.sqrt(6)

    def _coarse_sweep(self, d, origin, delay=None, rule="coarse", drop=None, max_dist=None):
        """同 0924 的連續掃描,多了:速度可指定、規則(coarse/peak)、最長距離、以拍攝時間計時。"""
        delay = delay or self.COARSE
        self._sweep_no += 1
        v = 1e6 / delay
        room = max_dist if max_dist is not None else _h.HARD_LIMIT - d * (self._z - origin)
        run_s = max(0.2, room / v)
        lv = {"d": d, "t": [], "l": [], "m": [], "z": [], "base": None, "max": -1e9, "kmax": None,
              "stop": None, "why": "", "t0": None, "t1": None, "z0": self._z, "origin": origin, "v": v,
              "rule": rule, "l_start": getattr(self, "_last_l", None)}
        if lv["l_start"] is None:
            lv.pop("l_start")
        if drop is not None:
            lv["drop"] = drop
        self._live = lv
        self._sweeps.append(lv)
        self._L("SWEEP", f"#{self._sweep_no} dir={d:+d} {delay}us({v:.0f} step/s) 從 z={self._z:.0f} 最遠 {room:.0f} step"
                         f" 規則={rule}{f' 降 {drop:.0%} 停' if drop else ''} 取樣={'每幀直送' if self.WANT_DIRECT_FOCUS else '預覽回呼'}")
        self._move_in_progress = True
        self._motor_abort.clear()
        self._last_dir = d
        self._move_count += 1

        def _run():
            lv["t0"] = lv["t0_wall"] = time.time()     # 馬達啟動的時鐘時間;拍攝時間戳用同一個時鐘
            try:
                self._raw_move(run_s, delay, d > 0)
            finally:
                lv["t1"] = time.time()
                self._settle_after(delay)
                self._move_in_progress = False
        self._move_thread = threading.Thread(target=_run, daemon=True)
        self._move_thread.start()
        l_stop = yield from self._static_meas(f"sweep{self._sweep_no}-stop")
        self._live = None
        moved = v * (lv["t1"] - lv["t0_wall"])
        self._travel += moved
        self._z = lv["z0"] + d * moved
        if lv["stop"] is None:
            lv["stop"], lv["why"] = "limit", "走完指定距離"
        n, dur = len(lv["l"]), max(1e-3, lv["t1"] - lv["t0_wall"])
        mmax = math.exp(lv["max"]) if lv["max"] > -1e8 else float("nan")
        self._L("SWEEP", f"#{self._sweep_no} 停止={lv['stop']}({lv['why']}) 走 {moved:.0f} step {dur:.2f}s  "
                         f"取樣 {n} 個 = {n / dur:.1f} Hz  移動中最高 {mmax:.1f}  停下後靜止 {math.exp(l_stop):.1f}")
        return lv

    # ── 靜止細掃(0925 覆寫) ─────────────────────────────────────────────────
    def _fine(self, zc, w, d_coarse, lv):
        """同 0924 HybridAF._fine,只改擬合取點(見下方 0925 註解)。"""
        a = -d_coarse                      # 往回掃(粗掃已過峰)
        s = min(400.0, max(40.0, 0.5 * w))
        landed_low = refined = 0
        for restart in range(5):
            z_first = zc - a * s           # 從峰的「後方」開始,往 a 方向每步 s
            self._L("FINE", f"靜止細掃:從 z={z_first:.0f} 往 {a:+d} 每步 {s:.0f} step(延遲 {self._lat:.2f}s,峰寬 {w:.0f})")
            self._phase("回程")
            pre = z_first - a * _h.TAKEUP_STEPS
            self._move(pre - self._z, _h.RETURN_DELAY)
            self._move(z_first - self._z, _h.FINE_DELAY)
            self._phase("細掃")
            pts = [(self._z, (yield from self._static_meas("fine")))]
            self._L("P", f"z={self._z:.0f} S={math.exp(pts[-1][1]):.1f}")
            while len(pts) < _h.FINE_MAX_POINTS:
                self._move(a * s, _h.FINE_DELAY)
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
            if min(drop_l, drop_r) > _h.UNDERSAMPLED and refined < 2 and s > 20:
                refined += 1
                zc, s = pts[i][0], max(15.0, s / 3)
                self._L("FINE", f"最高點兩側都掉 {1 - math.exp(-drop_l):.0%}/{1 - math.exp(-drop_r):.0%} → 峰比步距窄,"
                                f"以最高點為中心、步距縮為 {s:.0f} 再掃")
                continue
            # 0925:一定包含最高點左右各一點(0924 只收差 40% 以內的點,寬峰取樣疏時常只剩 2 點 → 擬合失敗)
            win = pts[i - 1:i + 2] + [p for p in pts[max(0, i - 2):i - 1] + pts[i + 2:i + 3] if p[1] >= pts[i][1] - 0.5]
            win.sort(key=lambda p: p[0])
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


    # ── 全自動測試 ──────────────────────────────────────────────────────────
    def _run(self):
        n_at = int(self.autotest_n or 0)
        if n_at <= 0:
            yield from self._run_one()
            return
        self._at = []
        for k in range(n_at):
            self._cycle = k
            if k > 0:
                self._cycle_reset()
                dist = random.uniform(AUTOTEST_MIN, AUTOTEST_MAX)
                d = -self._dir_prior
                self._L("AT", f"第 {k + 1}/{n_at} 次:先往 {d:+d} 轉糊 {dist:.0f} step")
                self._phase("自動轉糊")
                self._move(d * dist, 550)
                self._phase(None)
                self._cycle_reset()
            else:
                self._L("AT", f"全自動測試 {n_at} 次:第 1 次從目前位置開始")
            yield from self._run_one()

    def _run_one(self):
        yield from HybridAF._run(self)

    def _cycle_reset(self):
        self._run_pts, self._ph_t, self._ph_name, self._ph_start = [], {}, None, time.time()
        self._t_run0 = time.time()
        self._start_time = time.time()          # 基底 60 秒逾時以每次循環計
        self._travel, self._static, self._sweep_no, self._sweeps = 0.0, [], 0, []
        self._land_retries = 0
        self._csv_row(f"{0:.3f}", f"cycle{self._cycle + 1}", "", "", "", "", "", "循環開始")

    def _finish(self, l, reason):
        self._phase(None)
        tot = time.time() - self._t_run0
        best = max((p[1] for p in self._static), default=l)
        self._L("SUMMARY", "各階段耗時 " + "  ".join(f"{k} {v:.1f}s" for k, v in self._ph_t.items() if k))
        self._L("SUMMARY", f"總移動 {self._travel:.0f} step  靜止量測 {len(self._static)} 次  粗掃 {self._sweep_no} 趟")
        start = math.exp(self._static[0][1]) if self._static else float("nan")
        self._L("RESULT", f"{reason}|起點 {start:.1f} → 終點 {math.exp(l):.1f}(本次靜止最高 {math.exp(best):.1f},"
                          f"{math.exp(l - best):.0%})|{tot:.1f} 秒")
        if self._cycle_end_hook:
            try:
                self._cycle_end_hook(self._cycle, tot, reason)
            except Exception:
                pass
        n_at = int(self.autotest_n or 0)
        self.last_result = {"reason": reason, "start": start, "final": math.exp(l), "best": math.exp(best),
                            "sec": tot, "cycle": self._cycle + 1, "n": max(1, n_at)}
        if reason == "converged":
            self.last_peak_z = self._z
        if n_at > 0:
            self._at.append((self._cycle + 1, reason, start, math.exp(l), tot))
            if self._cycle < n_at - 1:
                return                            # 還有下一次:不收尾、不關 log
            top = max(r[3] for r in self._at)
            self._L("AT", f"==== 全自動測試 {n_at} 次總表(同一個擺放位置,最清楚 = 各次終點最高 {top:.1f})====")
            for c, rs, st, en, sec in self._at:
                self._L("AT", f"#{c} {rs:<22} 起點 {st:7.1f} → 終點 {en:7.1f}({en / top:5.1%})  {sec:5.1f} 秒")
            secs = [r[4] for r in self._at]
            self._L("AT", f"耗時 中位 {statistics.median(secs):.1f} 秒 / 最長 {max(secs):.1f} 秒;"
                          f"終點 ≥95% 最清楚:{sum(r[3] >= 0.95 * top for r in self._at)}/{len(self._at)}")
        if self._csv is not None:
            try:
                self._csv.close()
            except Exception:
                pass
            self._csv = None
        self.autotest_n = AUTOTEST_N          # 按鈕觸發的全自動測試只算這一次
        SmartAF2._finish(self, l, reason)


class HybridHzAF(AF5Base):
    ALGO = "hybridhz"
    WANT_DIRECT_FOCUS = True
    SKIP = 0.25


class HybridHz550AF(HybridHzAF):
    ALGO = "hybridhz550"
    COARSE = 550


class PeakStopAF(AF5Base):
    """邊跑邊找最高點就停:快掃過峰 → 中速反向,從最高點降 3% 就停 → 用拍攝時間回推最高點,退回去。"""
    ALGO = "peakstop"
    WANT_DIRECT_FOCUS = True
    SKIP = 0.25
    MID = 1100
    STOP_DROP = 0.03

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        yield from self._noise()
        origin = self._z
        self._phase("粗掃")
        found = yield from self._coarse_find(origin)
        if found is None:
            return
        lv, d = found
        # 中速反向:過峰 3% 就停
        self._phase("邊跑邊停")
        d2 = -d
        lv2 = yield from self._coarse_sweep(d2, origin, delay=self.MID, rule="peak",
                                            drop=self.STOP_DROP, max_dist=6 * self._w_est + 3000)
        if lv2["stop"] != "peak":
            self._L("PEAKSTOP", f"中速反向沒有過峰({lv2['stop']})→ 改靜止細掃")
            zc, w = self._peak_from_sweep(lv, d)
            yield from self._fine_and_finish(zc, w, d, lv)
            return
        k = lv2["kmax"]
        z_peak = lv2["z"][k]
        top = lv2["m"][k]
        self._L("PEAKSTOP", f"中速趟最高 {math.exp(top):.1f}(t={lv2['t'][k]:.2f}s)→ 最高點位置 z≈{z_peak:.0f}"
                            f"(扣延遲 {self._lat:.3f}s);目前停在 z={self._z:.0f}")
        # 同方向逼近(與中速趟取樣方向一致):先退過頭再回來
        self._phase("落點")
        self._move((z_peak - d2 * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
        self._move(z_peak - self._z, _h.LAND_DELAY)
        l = yield from self._static_meas("land")
        ok = l >= top - max(_h.ACCEPT, 3 * self._sig)
        self._L("LAND", f"z={self._z:.0f} 靜止 {math.exp(l):.1f} vs 中速趟最高 {math.exp(top):.1f}"
                        f"({math.exp(l - top):.1%})→ {'OK' if ok else '不夠,改靜止細掃'}")
        if ok:
            self._learn_peakstop(lv2, d2, z_peak)
            self._dir_prior = d
            self._save_learned()
            self._finish(l, "converged")
            return
        zc, w = z_peak, self._w_est
        yield from self._fine_and_finish(zc, w, d2 * -1, lv2)

    def _learn_peakstop(self, lv2, d2, z_peak):
        pass    # 延遲只在靜止細掃確認峰位置時學(見 HybridAF._learn)

    # ── 共用小段(也給 golden / segment 用) ──────────────────────────────────
    def _noise(self):
        self._phase("量雜訊")
        ls = []
        for _ in range(_h.NOISE_EVALS):
            ls.append((yield from self._static_meas("noise")))
        use = ls[1:]
        l0 = statistics.median(use)
        mad = 1.4826 * statistics.median(abs(x - l0) for x in use)
        self._sig = min(max(mad, 0.003), _h.SIG_CAP)
        self._L("NOISE", f"起點 {math.exp(l0):.2f}  {len(ls)} 次:{', '.join(f'{math.exp(x):.2f}' for x in ls)}"
                         f"(第 1 次不用)  雜訊 σ={self._sig:.4f} ln")
        return l0

    def _coarse_find(self, origin):
        d = self._dir_prior
        for attempt in range(3):
            lv = yield from self._coarse_sweep(d, origin)
            if lv["stop"] == "peak":
                return lv, d
            d = -d
            self._L("COARSE", f"第 {attempt + 1} 趟停止={lv['stop']} → 反向 dir={d:+d}")
        zb = self._best_moving_z()
        self._L("FAIL", f"三趟都沒掃到峰 → 停到看過最清楚的位置 z≈{zb:.0f}(不回原點)")
        self._move(zb - self._z, _h.RETURN_DELAY)
        yield from self._static_meas("fail-park")
        self._finish(self._best_l, "FAIL no peak")
        return None

    def _fine_and_finish(self, zc, w, d, lv):
        self._phase("細掃")
        ok, l_final = yield from self._fine(zc, w, d, lv)
        if ok:
            self._dir_prior = d
            self._save_learned()
        self._finish(l_final, "converged" if ok else "landing below expected")


class GoldenAF(PeakStopAF):
    """粗掃夾住峰後,黃金分割法靜止搜尋;每一點都從同一方向逼近(吃齒隙)。"""
    ALGO = "golden"
    TOL_FRAC = 0.15          # 夾住的區間縮到 < 峰半寬 × 此比例就停

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        yield from self._noise()
        origin = self._z
        self._phase("粗掃")
        found = yield from self._coarse_find(origin)
        if found is None:
            return
        lv, d = found
        zc, w = self._peak_from_sweep(lv, d)
        a_dir = -d
        lo, hi = zc - 1.5 * w, zc + 1.5 * w
        self._phase("黃金分割")
        cache = {}

        def f(z):
            key = round(z)
            if key in cache:
                return cache[key]
            self._move((z - a_dir * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
            self._move(z - self._z, _h.FINE_DELAY)
            l = yield from self._static_meas("golden")
            cache[key] = l
            self._L("GOLD", f"z={z:.0f} S={math.exp(l):.1f}  區間 [{lo:.0f}, {hi:.0f}] 寬 {hi - lo:.0f}")
            return l

        # 先確認兩端比中間低(單峰);不是就往高的那端擴
        for _ in range(3):
            fl = yield from f(lo)
            fh = yield from f(hi)
            fm = yield from f((lo + hi) / 2)
            if fm >= max(fl, fh):
                break
            shift = (hi - lo) / 2
            lo, hi = (lo - shift, hi - shift) if fl > fh else (lo + shift, hi + shift)
            self._L("GOLD", f"中間不是最高 → 區間往 {'低' if fl > fh else '高'} 端挪 {shift:.0f}")
        x1, x2 = hi - GOLD * (hi - lo), lo + GOLD * (hi - lo)
        f1, f2 = (yield from f(x1)), (yield from f(x2))
        while hi - lo > max(30.0, self.TOL_FRAC * w):
            if f1 >= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - GOLD * (hi - lo)
                f1 = yield from f(x1)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + GOLD * (hi - lo)
                f2 = yield from f(x2)
        zb = max(cache, key=cache.get)
        self._phase("落點")
        self._move((zb - a_dir * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
        self._move(zb - self._z, _h.LAND_DELAY)
        l = yield from self._static_meas("land")
        best = max(cache.values())
        ok = l >= best - max(_h.ACCEPT, 3 * self._sig)
        self._L("LAND", f"z={self._z:.0f} S={math.exp(l):.1f} 黃金分割最高 {math.exp(best):.1f}"
                        f"({math.exp(l - best):.1%}){len(cache)} 點 → {'OK' if ok else '偏低'}")
        if ok:
            self._learn(lv, d, zb, None)
            self._dir_prior = d
            self._save_learned()
        self._finish(l, "converged" if ok else "landing below expected")


class SegmentAF(PeakStopAF):
    """分段取樣:走一段、停下量(不靠移動中的分數)。大步 1500 → 中步 300 → 靜止細掃。"""
    ALGO = "segment"
    BIG, MID_STEP = 1500, 300

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        l0 = yield from self._noise()
        origin = self._z
        self._phase("分段大步")
        d = self._dir_prior
        pts = [(self._z, l0)]
        reversed_once = False
        while True:
            self._move(d * self.BIG, 366)
            l = yield from self._static_meas("seg-big")
            pts.append((self._z, l))
            i = max(range(len(pts)), key=lambda k: pts[k][1])
            self._L("SEG", f"大步 z={self._z:.0f} S={math.exp(l):.1f} 目前最高 {math.exp(pts[i][1]):.1f}@{pts[i][0]:.0f}")
            rose = pts[i][1] - pts[0][1] > max(_h.RISE, 4 * self._sig)
            fell = pts[i][1] - l > max(_h.DROP, 4 * self._sig)
            if rose and fell and 0 < i:
                break
            if not rose and pts[0][1] - l > max(_h.WRONG, 4 * self._sig):
                if reversed_once:
                    # 兩個方向走一大步都變低 → 峰就在出發點附近,直接進中步搜尋
                    self._L("SEG", "兩個方向走一大步都變低 → 峰在出發點附近,改中步搜尋")
                    i = 0
                    pts = [(origin, pts[0][1])]
                    break
                reversed_once = True
                d = -d
                self._L("SEG", "起步即下降 → 回出發點往另一邊")
                self._move(origin - self._z, 366)
                pts = [(self._z, (yield from self._static_meas("seg-big")))]
                continue
            beyond = d * (self._z - origin) >= _h.SOFT_LIMIT
            if beyond and not rose and not (l - pts[-2][1] > 2 * self._sig):
                d = -d
                if reversed_once:
                    self._finish(self._best_l, "FAIL no peak")
                    return
                reversed_once = True
                self._move(origin - self._z, 366)
                pts = [(self._z, (yield from self._static_meas("seg-big")))]
                continue
            if d * (self._z - origin) >= _h.HARD_LIMIT:
                self._finish(self._best_l, "FAIL hard limit")
                return
        # 中步:在最高點前後各一大步內,往回走
        zc = pts[i][0]
        self._phase("分段中步")
        a = -d
        z_start = zc + d * self.BIG
        self._move((z_start + d * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
        self._move(z_start - self._z, _h.FINE_DELAY)
        mid = [(self._z, (yield from self._static_meas("seg-mid")))]
        while len(mid) < 2 * self.BIG / self.MID_STEP + 2:
            self._move(a * self.MID_STEP, _h.FINE_DELAY)
            l = yield from self._static_meas("seg-mid")
            mid.append((self._z, l))
            j = max(range(len(mid)), key=lambda k: mid[k][1])
            self._L("SEG", f"中步 z={self._z:.0f} S={math.exp(l):.1f} 目前最高 {math.exp(mid[j][1]):.1f}@{mid[j][0]:.0f}")
            if 0 < j < len(mid) - 1 and mid[j][1] - l > max(0.05, 3 * self._sig):
                break
        j = max(range(len(mid)), key=lambda k: mid[k][1])
        half = [p for p in mid if p[1] >= mid[j][1] - math.log(2)]
        w = max(2 * self.MID_STEP / 3, abs(half[-1][0] - half[0][0]) / 2) if len(half) >= 2 else self.MID_STEP
        yield from self._fine_and_finish(mid[j][0], w, -a, {"z_unc": None, "v": 1.0})
