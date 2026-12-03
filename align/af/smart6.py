"""1005 — 防假峰版第二版(hybridhz3 / peakstop3 / hybridhz3f / peakstop3f / golden3;smart4 / smart5 不改)。

10/05 實測(1001 版,新介面 146 次)發現三個要改的地方:
  1. 記憶真峰被往下蓋:只要落點 ≥ 記憶的 25% 就把記憶改成落點 → 1372 → 485 → 391 → 209 → 2.3 一路掉,
     掉到 209 之後,停在次峰(~210)就全部變成「converged 100%」(peakstop2 10:59~11:08 連續 9 次)。
     → 記憶只往上更新(同一個擺放位置 2 小時內取最高);往下只靠「重設學習值」、2 小時逾時,
       或「兩個方向都掃到硬上限仍找不到 ≥25% 的峰」連續兩次。
  2. 延伸搜尋太早停:從起點很糊(1.5~2.0,記憶的 0.15%)的位置出發,分數在底噪 1.5~2.5 之間飄,
     「沒升過就降 22%」「過軟上限沒在上升」「降過 10% 又走 8000 step」都會在底噪誤判;
     找到次峰(~200)後的延伸搜尋又被「像尾巴一路陡降」提前停掉(真峰在次峰另一邊 3~4 萬 step 外)。
     → 記憶模式:有記憶真峰時,整趟粗掃「低於記憶 25% 的任何起伏都不算峰、也不算走錯方向」,
       一路掃到硬上限;只有分數達到記憶的 25% 以上再降一半,才算找到峰。
       小峰之後分數掉到小峰的 1/5 以下(= 過了小峰只剩底噪)→ 真峰在另一邊,反向。
  3. peakstop 落點驗證只跟「中速趟移動中的最高」比:移動中的分數比靜止低很多(粗掃停下來靜止 745,
     中速趟移動中最高只有 470),落點 485 被當成 103% OK,其實只有靜止最高的 65%。
     → 落點還要 ≥ 本次所有靜止量測最高的 97%,否則改靜止細掃。
  另:單次對焦上限 60 秒 → 120 秒(記憶模式掃到硬上限再反向最長約 60 秒);golden 不改(10/05 20 次有 7 次落點偏低,
  原因是黃金分割收斂到最後幾點分數突然掉到 1/4,像是機構在來回小移動後飄掉,不是搜尋邏輯的問題,先不推薦)。

1001 的修正仍保留:過峰要降到一半、寬山丘反向、方向錯 22%、硬上限 55000、重複影像略過、
可疑的峰不學習、總表以記憶真峰為基準、遠近階梯測試。
"""

import json
import math
import os
import statistics
import time

from align.af import controller as _c
from align.af import smart4 as _h
from align.af import smart5 as _s5
from align.af.smart2 import SmartAF2, _ln
from align.af.smart5 import PeakStopAF, GoldenAF

COARSE_DROP = math.log(2)          # 過峰要降到一半以下(ln)
WRONG6 = math.log(1 / 0.78)        # 方向錯:從起點降 22%
WRONG_SLOPE = 0.12                 #   而且最近 2000 step 降 ≥ 12%(= 每千步 6%;10/05 底噪慢漂移只有每千步 2~3%,
                                   #   真峰的尾巴在 29000 step 內都 ≥ 每千步 6%)→ 底噪的漂移不再被當成走錯方向
HARD_LIMIT6 = int(os.environ.get("AF_HARD_LIMIT6", "55000"))
MEM_FRAC = 0.25                    # < 記憶真峰 25% → 不是峰
MEM_TTL_S = float(os.environ.get("AF_PEAK_MEM_TTL", str(2 * 3600)))
MEM_MISS_MAX = 2                   # 連續兩次「兩邊都掃到硬上限仍找不到」→ 忘掉記憶
LOBE_FLOOR = math.log(8)           # 記憶模式:小峰之後分數掉到小峰的 1/8 且 3000 step 沒再升 → 過了小峰只剩底噪 → 反向
                                   #   (只對「還沒掃過的方向」有效,不然會在同一個小峰兩邊來回)
CONFIRM_MIN, CONFIRM_W = 6000, 12  # 低對比樣品(沒有記憶時):降過 10% 後再走 max(6000, 12×峰半寬) 都沒再升高 → 當作峰
CONFIRM_PROM = math.log(1.5)       #     且目前分數 ≤ 候選峰的 2/3
HUMP_MIN, HUMP_W = 3000, 10        # 從最高點降到 2/3 花了 > max(3000, 10×峰半寬) → 寬山丘,不是對焦峰
MAX_AF_S6 = float(os.environ.get("AF_MAX_SECONDS6", "120"))   # 單次對焦上限(基底 60 秒)
LADDER = [3000, 8000, 15000, 22000, 26500, 28500, 32000, 36000]
LADDER_DIR = -1 if int(os.environ.get("AF_LADDER_DIR", "-1")) < 0 else 1
LADDER_MAX = int(os.environ.get("AF_LADDER_MAX", "38000"))
LADDER_DELAY = 550
AUTOTEST_MODE = os.environ.get("AF_AUTOTEST_MODE", "repeat")   # 舊介面用:run_ladder.sh 設 ladder


class RobustMixin:
    LADDER_OK = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for name, val in (("autotest_n", _s5.AUTOTEST_N), ("last_result", None), ("last_peak_z", None)):
            if not hasattr(self, name):
                setattr(self, name, val)
        lp = self._learn_path
        self._mem_path = os.path.join(os.path.dirname(lp) or ".", "af_peak_memory.json") if lp else None
        self._mem_peak, self._mem_t, self._mem_miss, self._mem_stale = None, 0.0, 0, False
        self._explored = {}
        self._suspect = False
        self._snap = None
        self._focus_z = None
        self._limit_dirs = set()
        self._timeout_noted = False
        self.autotest_mode = AUTOTEST_MODE
        self._ladder_rows, self._ladder_abort, self._ladder_dist = [], False, None

    # ── 記憶真峰 ────────────────────────────────────────────────────────────
    def _mem_load(self):
        """超過 2 小時的記憶不丟掉,改標成「舊的」繼續用(10/05:沒有記憶時從很糊的地方出發,
        底噪的起伏會被當成峰、還會寫進記憶;舊記憶至少給一個尺度)。換了樣品:兩邊掃到底都找不到連續兩次就清掉。"""
        if not self._mem_path:                # 模擬器:只存在記憶體
            self._mem_stale = bool(self._mem_peak) and time.time() - self._mem_t > MEM_TTL_S
            return
        self._mem_peak, self._mem_stale = None, False
        try:
            with open(self._mem_path, encoding="utf-8") as f:
                j = json.load(f)
            t = float(j.get("time") or 0)
            if j.get("peak"):
                self._mem_peak, self._mem_t = float(j["peak"]), t
                self._mem_stale = time.time() - t > MEM_TTL_S
        except Exception:
            pass

    def _mem_save(self, peak):
        self._mem_peak, self._mem_t = peak, time.time()
        if not self._mem_path:
            return
        try:
            with open(self._mem_path, "w", encoding="utf-8") as f:
                json.dump({"peak": None if peak is None else round(peak, 1), "time": self._mem_t,
                           "algo": self.ALGO, "updated": time.strftime("%F %T")}, f, ensure_ascii=False)
        except Exception as e:
            self._L("ROBUST", f"記憶真峰存檔失敗:{e!r}")

    def _trusted(self):
        """以最後一次靜止量測(= 落點)判斷。"""
        land = math.exp(self._last_l) if getattr(self, "_last_l", None) is not None else 0.0
        return (not self._mem_peak) or land >= MEM_FRAC * self._mem_peak, land

    def _take_snapshot(self):
        self._snap = (self._lat, self._w_est, self._dir_prior)
        self._suspect = False
        self._limit_dirs = set()
        self._explored = {}
        self._timeout_noted = False

    def start(self, passes: int = 1):
        self._mem_load()
        self._take_snapshot()
        self._ladder_rows, self._ladder_abort, self._ladder_dist = [], False, None
        super().start(passes)
        mem = (f"{self._mem_peak:.1f}" + ("(超過 2 小時的舊記憶,僅當尺度用)" if self._mem_stale else "")
               if self._mem_peak else "無(第一次)")
        self._L("ROBUST", f"1005 防假峰(上面 PARAM 行的 硬上限/過峰降/方向錯降 是 0924 的值,以這行為準):"
                          f"過峰要降到一半以下(降到 2/3 走超過 {self._hump_dist():.0f} step 算寬山丘);"
                          f"方向錯要降 {1 - math.exp(-WRONG6):.0%};單側硬上限 {HARD_LIMIT6} step;單次上限 {MAX_AF_S6:.0f} 秒;"
                          f"記憶真峰 {mem}" + (f"(記憶模式:低於 {MEM_FRAC * self._mem_peak:.0f} 的起伏一律不停、不反向,"
                                              f"掃到硬上限為止)" if self._mem_peak else ""))

    def _cycle_reset(self):
        super()._cycle_reset()
        self._take_snapshot()

    def stop(self, *a, **k):
        r = super().stop(*a, **k)
        self.autotest_n = _s5.AUTOTEST_N
        self.autotest_mode = AUTOTEST_MODE
        return r

    # ── 單次上限 120 秒(基底 update() 以 _start_time 算 60 秒逾時) ─────────────────
    def update(self, score):
        st = self._start_time
        t0 = getattr(self, "_t_run0", None)
        if st is not None and t0 is not None:
            now = time.time()
            if now - st > _c.MAX_AF_SECONDS - 5 and now - t0 < MAX_AF_S6:
                if not self._timeout_noted:
                    self._timeout_noted = True
                    self._L("ROBUST", f"已超過基底 {_c.MAX_AF_SECONDS:.0f} 秒 → 1005 版單次上限 {MAX_AF_S6:.0f} 秒,繼續")
                self._start_time = now - (_c.MAX_AF_SECONDS - 10)
        return super().update(score)

    def elapsed_s(self):
        t0 = getattr(self, "_t_run0", None)
        if t0 is not None and self._start_time is not None:
            return time.time() - t0
        return super().elapsed_s()

    # ── 粗掃 ───────────────────────────────────────────────────────────────
    def _coarse_sweep(self, d, origin, delay=None, rule="coarse", drop=None, max_dist=None):
        if rule == "coarse" and max_dist is None:
            max_dist = HARD_LIMIT6 - d * (self._z - origin)
        lv = yield from super()._coarse_sweep(d, origin, delay, rule, drop, max_dist)
        if lv.get("dup"):
            self._L("SWEEP", f"#{self._sweep_no} 同一張影像重送 {lv['dup']} 次已略過(新影像 {len(lv['l'])} 張)")
        if rule == "coarse":
            if lv["stop"] == "limit":
                self._limit_dirs.add(d)
            self._explored[d] = max(self._explored.get(d, 0.0), d * (self._z - origin))
        return lv

    def _update_during_move(self, raw_score):
        """同 0925 AF5Base 版,改:重複影像略過、過峰降一半、寬山丘反向、方向錯 22%、
        記憶模式(低於記憶 25% 不停不反向;小峰後掉到底噪 → 反向)、低對比確認(沒有記憶時)。"""
        lv = self._live
        if lv is None or lv["t0"] is None:
            return
        if raw_score == lv.get("last_raw"):
            lv["dup"] = lv.get("dup", 0) + 1
            return
        lv["last_raw"] = raw_score
        t = self._now_sample() - lv["t0"]
        l = _ln(raw_score)
        zc = lv["z0"] + lv["d"] * lv["v"] * max(0.0, t)
        zi = lv["z0"] + lv["d"] * lv["v"] * max(0.0, t - self._lat)
        lv["t"].append(t)
        lv["l"].append(l)
        lv["z"].append(zi)
        m = statistics.median(lv["l"][-3:])
        lv["m"].append(m)
        note = ""
        rule = lv.get("rule", "coarse")
        if lv["base"] is None:
            lv["base"] = lv.get("l_start", m)
        if t >= 0.05 and m > lv["max"]:
            lv["max"], lv["kmax"] = m, len(lv["m"]) - 1
        if t < self.SKIP:
            note = "起步(方向判斷略過)"
        mem = self._mem_peak if rule == "coarse" else None
        memmode = bool(mem)
        if lv["max"] > -1e8:
            sig = max(self._sig, self._live_noise(lv["l"]))
            rose = lv["max"] - lv["base"] >= max(_h.RISE, 4 * sig)
            k5 = max(0, len(lv["m"]) - 6)
            rising = lv["m"][-1] - lv["m"][k5] >= max(0.02, 2 * sig)
            beyond_soft = lv["d"] * (zc - lv["origin"]) >= _h.SOFT_LIMIT
            drop = lv.get("drop", COARSE_DROP if rule == "coarse" else _h.DROP)
            wrong = WRONG6 if rule == "coarse" else _h.WRONG
            below = memmode and lv["max"] < math.log(MEM_FRAC * mem)
            if memmode and not lv.get("memnote"):
                lv["memnote"] = True
                note = f"記憶模式:低於 {MEM_FRAC * mem:.0f}(記憶真峰的 {MEM_FRAC:.0%})的起伏不算峰、不算走錯"
            if below:
                # 只記小峰(升過又降一半)、小峰之後掉到底噪就反向
                if rose and lv["max"] - m >= max(COARSE_DROP, 4 * sig) and lv.get("cand_k") != lv["kmax"]:
                    lv["cand_k"] = lv["kmax"]
                    lv.setdefault("cands", []).append((lv["kmax"], lv["max"]))
                    note = f"小峰 {math.exp(lv['max']):.1f} 只有記憶真峰的 {math.exp(lv['max']) / mem:.0%} → 不停,繼續找"
                ck = lv.get("cand_k")
                if (t >= self.SKIP and not rose and lv["base"] - m >= max(wrong, 4 * sig)
                        and self._fall_win(lv, m, zi, 2000) >= WRONG_SLOPE
                        and -lv["d"] not in self._limit_dirs):          # 另一邊已經掃到底就不回頭
                    lv["stop"], lv["why"] = "wrong", (f"沒升過就降 {1 - math.exp(m - lv['base']):.0%},"
                                                      f"最近 2000 step 降 {1 - math.exp(-self._fall_win(lv, m, zi, 2000)):.0%}(像尾巴)")
                elif (ck is not None and lv["m"][ck] - m >= LOBE_FLOOR and t >= self.SKIP
                        and lv["d"] * (lv["z"][ck] - lv["origin"]) > self._explored.get(lv["d"], 0.0)
                        and -lv["d"] not in self._limit_dirs
                        and not self._rising_win(lv, m, zi, sig, 3000)):
                    lv["stop"], lv["why"] = "lobe", (f"過了小峰 {math.exp(lv['m'][ck]):.1f} 後分數只剩 {math.exp(m):.1f}"
                                                     f"(< 1/8,3000 step 沒再升)→ 這邊只剩底噪,真峰在另一邊")
            else:
                if (rule == "coarse" and rose and lv["max"] - m >= CONFIRM_PROM
                        and lv.get("prom_k") != lv["kmax"]):
                    # 第一次降到最高點的 2/3:對焦峰幾百 step 內就會降到;走了好幾千 step 才降到 → 寬山丘 → 反向
                    lv["prom_k"] = lv["kmax"]
                    past = lv["d"] * (zi - lv["z"][lv["kmax"]])
                    if past > self._hump_dist():
                        lv["stop"], lv["why"] = "hump", (f"從最高 {math.exp(lv['max']):.2f} 降到 2/3 走了 {past:.0f} step"
                                                         f"(> {self._hump_dist():.0f})→ 是寬山丘不是對焦峰")
                if lv["stop"]:
                    pass
                elif rose and lv["max"] - m >= max(drop, 4 * sig):
                    lv["stop"], lv["why"] = "peak", f"從最高降 {1 - math.exp(m - lv['max']):.0%}"
                elif (t >= self.SKIP and not rose and lv["base"] - m >= max(wrong, 4 * sig)
                      and self._fall_win(lv, m, zi, 2000) >= WRONG_SLOPE):
                    lv["stop"], lv["why"] = "wrong", (f"沒升過就降 {1 - math.exp(m - lv['base']):.0%},"
                                                      f"最近 2000 step 降 {1 - math.exp(-self._fall_win(lv, m, zi, 2000)):.0%}")
                elif (not memmode and rule == "coarse" and t >= self.SKIP and beyond_soft
                      and not rising and not rose):
                    lv["stop"], lv["why"] = "soft", f"過軟上限 {_h.SOFT_LIMIT} 且分數沒在上升"
                if (not memmode and rule == "coarse" and not lv["stop"] and rose
                        and lv["max"] - m >= max(_h.DROP, 4 * sig) and lv.get("cand_k") != lv["kmax"]):
                    lv["cand_k"] = lv["kmax"]
                    lv.setdefault("cands", []).append((lv["kmax"], lv["max"]))
                    note = (f"候選峰 {math.exp(lv['max']):.2f} 已降 {1 - math.exp(m - lv['max']):.0%}"
                            f"(0925 會在此停;要降到一半以下,或再走 {self._confirm_dist():.0f} step 都沒再升高)")
                if not memmode and rule == "coarse" and not lv["stop"] and lv.get("cand_k") == lv["kmax"]:
                    past = lv["d"] * (zi - lv["z"][lv["kmax"]])
                    if (past >= self._confirm_dist() and lv["max"] - m >= CONFIRM_PROM
                            and not self._rising_win(lv, m, zi, sig, 2000)):
                        lv["stop"], lv["why"] = "peak", (f"降過 10% 後又走 {past:.0f} step 都沒有再升高"
                                                         f"(低對比樣品;目前比最高低 {1 - math.exp(m - lv['max']):.0%})")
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

    def _confirm_dist(self):
        return max(CONFIRM_MIN, CONFIRM_W * self._w_est)

    def _hump_dist(self):
        return max(HUMP_MIN, HUMP_W * self._w_est)

    @staticmethod
    def _fall_win(lv, m, zi, win):
        """最近 win step 的 ln 下降量(正值 = 下降);取樣不足 win 時回 0。"""
        zs, ms = lv["z"], lv["m"]
        j = len(zs) - 1
        while j > 0 and lv["d"] * (zi - zs[j]) < win:
            j -= 1
        if lv["d"] * (zi - zs[j]) < win * 0.8:
            return 0.0
        return ms[j] - m

    @staticmethod
    def _rising_win(lv, m, zi, sig, win):
        zs, ms = lv["z"], lv["m"]
        j = len(zs) - 1
        while j > 0 and lv["d"] * (zi - zs[j]) < win:
            j -= 1
        return m - ms[j] >= max(0.02, 2 * sig)

    # ── 找峰:三趟粗掃 → 退路 ──────────────────────────────────────────────────
    def _coarse_find(self, origin):
        d = self._dir_prior
        found = None
        for attempt in range(6 if self._mem_peak else 3):
            lv = yield from self._coarse_sweep(d, origin)
            if lv["stop"] == "peak":
                found = (lv, d)
                break
            if self._mem_peak and {1, -1} <= self._limit_dirs:
                self._L("COARSE", f"第 {attempt + 1} 趟停止={lv['stop']};兩個方向都已掃到硬上限 → 不再找")
                break
            d = -d
            self._L("COARSE", f"第 {attempt + 1} 趟停止={lv['stop']} → 反向 dir={d:+d}")
        if found is None:
            found = self._fallback_candidate()
        if found is None:
            zb = self._best_moving_z()
            self._L("FAIL", f"三趟都沒掃到峰 → 停到看過最清楚的位置 z≈{zb:.0f}(不回原點)")
            self._move(zb - self._z, _h.RETURN_DELAY)
            yield from self._static_meas("fail-park")
            self._finish(self._best_l, "FAIL no peak")
            return None
        return found

    def _fallback_candidate(self):
        best_all = max((m for lv in self._sweeps for i, m in enumerate(lv["m"]) if lv["t"][i] >= 0.05),
                       default=None)
        cands = [(mk, k, lv) for lv in self._sweeps for (k, mk) in lv.get("cands", [])]
        if best_all is None or not cands:
            return None
        mk, k, lv = max(cands, key=lambda c: c[0])
        if mk < best_all - 0.02:              # 看過更高的地方(例如到上限時還在上升)→ 不用候選峰
            return None
        lv["kmax"], lv["max"] = k, mk
        if self._mem_peak:
            self._L("COARSE", f"兩個方向都沒找到 ≥ 記憶真峰 {MEM_FRAC:.0%} 的峰 → 退回看過最高的小峰 {math.exp(mk):.1f}"
                              f"(會標成 suspect peak;掃到硬上限的方向:{sorted(self._limit_dirs)})")
        else:
            self._L("COARSE", f"沒有降到一半以下的峰 → 改用降過 10% 的最高點 {math.exp(mk):.1f}(低對比樣品)")
        return lv, lv["d"]

    # ── 學習 / 記憶 ──────────────────────────────────────────────────────────
    def _learn(self, lv, d, z_true, w_meas):
        ok, best = self._trusted()
        if not ok:
            self._L("LEARN", f"峰 {best:.1f} 疑似假峰 → 這次不學延遲/峰寬")
            return
        super()._learn(lv, d, z_true, w_meas)

    def _save_learned(self):
        ok, best = self._trusted()
        if not ok:
            self._suspect = True
            full = {1, -1} <= self._limit_dirs
            self._mem_miss = self._mem_miss + 1 if full else 0
            self._L("ROBUST", f"這次的峰 {best:.1f} 只有記憶真峰 {self._mem_peak:.1f} 的 {best / self._mem_peak:.0%}"
                              f"→ 疑似假峰:不更新學習值、不更新記憶"
                              + (f"(兩個方向都掃到硬上限仍找不到,連續第 {self._mem_miss} 次)" if full else ""))
            if self._mem_miss >= MEM_MISS_MAX:
                self._L("ROBUST", f"連續 {MEM_MISS_MAX} 次兩邊掃到底都找不到 → 判斷換了樣品,忘掉記憶真峰 {self._mem_peak:.1f}")
                self._mem_save(None)
                self._mem_miss = 0
            if self._snap:
                self._lat, self._w_est, self._dir_prior = self._snap
            return
        self._mem_miss = 0
        old = self._mem_peak
        new = max(best, old or 0.0)           # 只往上更新(10/05:往下蓋會一路掉到次峰的高度)
        self._mem_save(new)
        self._focus_z = self._z
        self._L("ROBUST", f"記憶真峰 {f'{old:.1f}' if old else '無'} → {new:.1f}"
                          + (f"(這次落點 {best:.1f} 較低,記憶不往下改)" if old and best < old else ""))
        super()._save_learned()

    # ── 遠近階梯測試 ───────────────────────────────────────────────────────────
    def _run(self):
        if self.autotest_mode != "ladder":
            yield from super()._run()
            return
        dists = [x for x in LADDER if x <= LADDER_MAX]
        n = len(dists) + 1
        self.autotest_n = n
        self._at, self._ladder_rows = [], []
        for k in range(n):
            self._cycle = k
            if k == 0:
                self._ladder_dist = None
                self._L("LADDER", f"遠近階梯測試 {n} 次:第 1 次從目前位置對焦;之後每次回到焦點,往 {LADDER_DIR:+d} 轉糊 "
                                  f"{', '.join(str(x) for x in dists)} step 再對焦(上限 AF_LADDER_MAX={LADDER_MAX})")
            else:
                if self._ladder_abort or self._focus_z is None:
                    return
                self._cycle_reset()
                dist = dists[k - 1]
                self._ladder_dist = dist
                target = self._focus_z + LADDER_DIR * dist
                self._L("LADDER", f"第 {k + 1}/{n} 次:回到焦點 z={self._focus_z:.0f} 再往 {LADDER_DIR:+d} 轉糊 {dist} step"
                                  f" → z={target:.0f}(目前 z={self._z:.0f})")
                self._phase("自動轉糊")
                self._move(target - self._z, LADDER_DELAY)
                self._phase(None)
                self._cycle_reset()
            yield from self._run_one()
            if self._ladder_abort:
                return

    # ── 收尾 ────────────────────────────────────────────────────────────────
    def _finish(self, l, reason):
        if reason == "converged" and self._suspect:
            reason = "suspect peak"
        self._phase(None)
        tot = time.time() - self._t_run0
        best = max((p[1] for p in self._static), default=l)
        mem = self._mem_peak
        self._L("SUMMARY", "各階段耗時 " + "  ".join(f"{k} {v:.1f}s" for k, v in self._ph_t.items() if k))
        self._L("SUMMARY", f"總移動 {self._travel:.0f} step  靜止量測 {len(self._static)} 次  粗掃 {self._sweep_no} 趟")
        start = math.exp(self._static[0][1]) if self._static else float("nan")
        final = math.exp(l)
        ref = f";記憶真峰 {mem:.1f},終點為其 {final / mem:.0%}" if mem else ""
        self._L("RESULT", f"{reason}|起點 {start:.1f} → 終點 {final:.1f}(本次靜止最高 {math.exp(best):.1f},"
                          f"{math.exp(l - best):.0%}{ref})|{tot:.1f} 秒")
        if self._cycle_end_hook:
            try:
                self._cycle_end_hook(self._cycle, tot, reason)
            except Exception:
                pass
        n_at = int(self.autotest_n or 0)
        self.last_result = {"reason": reason, "start": start, "final": final, "best": math.exp(best), "sec": tot,
                            "cycle": self._cycle + 1, "n": max(1, n_at), "mem": mem,
                            "suspect": reason == "suspect peak"}
        if reason == "converged":
            self.last_peak_z = self._z
        if n_at > 0:
            ladder = self.autotest_mode == "ladder"
            self._at.append((self._cycle + 1, reason, start, final, tot))
            if ladder:
                self._ladder_rows.append((self._cycle + 1, self._ladder_dist, start, final, tot, reason))
                if self._cycle == 0 and (reason != "converged" or self._focus_z is None):
                    self._ladder_abort = True
                    self._L("LADDER", "第 1 次沒有對到可信的焦點 → 不做後面的階梯(請先確認畫面上有圖案再試)")
            if self._cycle < n_at - 1 and not self._ladder_abort:
                return
            if ladder:
                self._ladder_table()
            else:
                self._at_table()
        if self._csv is not None:
            try:
                self._csv.close()
            except Exception:
                pass
            self._csv = None
        self.autotest_n = _s5.AUTOTEST_N
        self.autotest_mode = AUTOTEST_MODE
        SmartAF2._finish(self, l, reason)

    def _at_table(self):
        top = max(r[3] for r in self._at)
        ref = max(top, self._mem_peak or 0.0)
        self._L("AT", f"==== 全自動測試 {len(self._at)} 次總表(基準 = 記憶真峰 {self._mem_peak or 0:.1f} 與各次終點最高 "
                      f"{top:.1f} 取大 = {ref:.1f})====")
        for c, rs, st, en, sec in self._at:
            self._L("AT", f"#{c} {rs:<22} 起點 {st:7.1f} → 終點 {en:7.1f}({en / ref:5.1%})  {sec:5.1f} 秒")
        secs = [r[4] for r in self._at]
        self._L("AT", f"耗時 中位 {statistics.median(secs):.1f} 秒 / 最長 {max(secs):.1f} 秒;"
                      f"終點 ≥95% 真峰:{sum(r[3] >= 0.95 * ref for r in self._at)}/{len(self._at)}")

    def _ladder_table(self):
        rows = self._ladder_rows
        ref = max([r[3] for r in rows if r[5] == "converged"] + [self._mem_peak or 0.0, 1e-9])
        self._L("LADDER", f"==== 遠近階梯測試總表(真峰基準 {ref:.1f};轉糊方向 {LADDER_DIR:+d})====")
        self._L("LADDER", "  #  轉糊step   起點分數   終點分數  佔真峰    秒  結果")
        ok_rows = []
        for c, dist, st, en, sec, rs in rows:
            good = rs == "converged" and en >= 0.95 * ref
            if good and dist:
                ok_rows.append((st, dist))
            dtxt = "-" if dist is None else str(dist)
            self._L("LADDER", f"{c:3d}  {dtxt:>7}  {st:9.2f}  {en:9.1f}  {en / ref:6.1%}  {sec:5.1f}  {rs}"
                              f"{'' if good else '  <-- 失敗'}")
        secs = [r[4] for r in rows]
        n_ok = sum(1 for r in rows if r[5] == "converged" and r[3] >= 0.95 * ref)
        if ok_rows:
            st, dist = min(ok_rows)
            self._L("LADDER", f"最糊仍成功的起點:{st:.2f}(轉糊 {dist} step);成功 {n_ok}/{len(rows)};"
                              f"耗時中位 {statistics.median(secs):.1f} 秒 / 最長 {max(secs):.1f} 秒")
        else:
            self._L("LADDER", f"轉糊後沒有一次成功;成功 {n_ok}/{len(rows)}")


class HybridHz3AF(RobustMixin, PeakStopAF):
    """0925 hybridhz 的流程(每幀直送、快掃找峰 → 靜止細掃)+ 1005 防假峰。"""
    ALGO = "hybridhz3"
    COARSE = 366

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
        yield from self._fine_and_finish(zc, w, d, lv)


class HybridHz3FastAF(HybridHz3AF):
    """粗掃 280 µs(10/05 實測馬達跟得上,8 圈 14~16 秒 vs 366 µs 的 19.5 秒)。"""
    ALGO = "hybridhz3f"
    COARSE = 280


class PeakStop3AF(RobustMixin, PeakStopAF):
    """0925 peakstop(快掃過峰 → 中速反向降 3% 就停 → 退回最高點)+ 1005 防假峰;落點還要 ≥ 靜止最高的 97%。"""
    ALGO = "peakstop3"

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        yield from self._noise()
        origin = self._z
        self._phase("粗掃")
        found = yield from self._coarse_find(origin)
        if found is None:
            return
        lv, d = found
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
        self._phase("落點")
        self._move((z_peak - d2 * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
        self._move(z_peak - self._z, _h.LAND_DELAY)
        l = yield from self._static_meas("land")
        best_static = max(p[1] for p in self._static)
        acc = max(_h.ACCEPT, 3 * self._sig)
        ok = l >= top - acc and l >= best_static - acc
        self._L("LAND", f"z={self._z:.0f} 靜止 {math.exp(l):.1f} vs 中速趟最高 {math.exp(top):.1f}({math.exp(l - top):.1%})"
                        f"、本次靜止最高 {math.exp(best_static):.1f}({math.exp(l - best_static):.1%})"
                        f"→ {'OK' if ok else '不夠,改靜止細掃'}")
        if ok:
            self._dir_prior = d
            self._save_learned()
            self._finish(l, "converged")
            return
        yield from self._fine_and_finish(z_peak, self._w_est, d, lv2)


class PeakStop3FastAF(PeakStop3AF):
    """peakstop3 的快掃改 280 µs。"""
    ALGO = "peakstop3f"
    COARSE = 280


class Golden3AF(RobustMixin, GoldenAF):
    """0925 golden + 1005 防假峰(10/05 落點偏低 7/20,不推薦;留著對照)。"""
    ALGO = "golden3"
