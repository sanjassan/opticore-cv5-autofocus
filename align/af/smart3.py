"""0922 第二批 PingPong AF — 來回掃、逐次減速,最後「看銳利度停」而不是「看位置停」。

使用者提出的三個要求:
  1. 不用固定的峰值或 step:目標物每次擺的位置不同,銳利度上下限會變。
     → 所有判斷都是「相對本次掃描最高點的百分比」(ln 分數的差 = 百分比變化),
       沒有任何銳利度門檻,也沒有預設峰寬(step)。5→5.5 與 50→55 一樣都是 +10%。
  2. 馬達轉 100 step 但最高點出現在 0.1 ms,換算 step 不準。
     → 最後落點完全不換算位置:上一趟記下「最高銳利度 S*」,反向慢速掃回來,
       分數一達到 S* 的 98% 就立刻停(找到最高區間就停)。
  3. 要快。0921 成功的幾次有 45% 時間花在「停下 → 等穩定 → 量分數」(每次 ~0.23 s,一次對焦 40 次)。
     → 全程連續邊走邊測,不停步。

PingPongAF(pingpong,3 趟):
  第 1 趟 快速 550 µs:一路掃,分數先升後從最高點降 10% → 煞車(已過峰);一開始就降 8% → 方向錯,回頭
  第 2 趟 中速 2200 µs 反向:再次過峰,降 4% 煞車,記下最高銳利度 S*(取樣比第 1 趟密 4 倍,S* 更準)
  第 3 趟 慢速 6000 µs 反向:分數 ≥ S* 的 98% 立刻停 → 就在峰上
  落點驗證:停穩後若低於 S* 的 97%(或 3×雜訊)→ 再反向慢掃一次(最多 1 次)
PingPongFastAF(ppfast):同 pingpong,中速/慢速各快一倍(1100 / 3000 µs),換速度、看準度掉多少。
PingPong2AF(pingpong2,2 趟,少一次反向;模擬中準度較差也沒比較快,保留作對照):
  第 1 趟 同上,記下最高銳利度 S*;第 2 趟直接慢速反向:達 S* 的 98% 後繼續走,一過最高點降 1.5% 就停
  (快速趟取樣疏,S* 常只有真峰的 ~93%,直接達標就停會停太早 —— 模擬中只有 38~62% 達 95% 峰)
S* 取該趟第 3 高的讀數(最高那一兩個常是雜訊尖峰,會讓 98% 目標永遠達不到)。
雜訊:每一趟用當趟的單幀讀數即時估(二次差分,不受分數本身升降影響);
門檻 = max(固定百分比, 4×單幀雜訊)。
"""

import math
import os
import statistics
import threading
import time

from align.af import controller as _c
from align.af.smart2 import SmartAF2, _ln

FAST_DELAY = 550      # µs/step,舊版 COARSE_SPEED_ULTRA
MID_DELAY = 2200      # 舊版 COARSE_SPEED
SLOW_DELAY = 6000     # 介於舊版 COARSE 與 FINE(9000)之間
TRAVEL_LIMIT = int(os.environ.get("AF_TRAVEL_LIMIT", "15000"))   # 單側最遠 step(只用來限制時間)
NOISE_EVALS = 4

# 相對門檻(ln ≈ 百分比)
P1_RISE, P1_DROP, P1_WRONG = 0.05, 0.10, 0.08      # 第 1 趟:升 5% 才算在爬;過峰降 10% 煞車;沒升就降 8% = 方向錯
P2_RISE, P2_DROP = 0.03, 0.04                       # 第 2 趟
TARGET_FRAC = 0.02                                  # 最後一趟:達 S* 的 98% 就停
PASS_DROP = 0.03                                    # 最後一趟:已過最高點又降 3%(目標沒達到)→ 停,重來
ACCEPT_FRAC = 0.03                                  # 停穩後 ≥ S* 的 97% 即接受
OVER_DROP = 0.015                                   # pingpong2:達標後過峰降 1.5% 就停
MAX_FINAL_RETRY = 1


class PingPongAF(SmartAF2):
    ALGO = "pingpong"
    TWO_PASS = False
    MID, SLOW = MID_DELAY, SLOW_DELAY

    def _run(self):
        self._best_l, self._min_l = -1e9, 1e9
        if hasattr(self, "_fnoise"):
            del self._fnoise                          # 每次對焦重新估(目標物/畫面可能換了)
        ls = []
        for _ in range(NOISE_EVALS):
            ls.append(_ln((yield)))
        l0 = statistics.median(ls)
        self._set_noise(ls)
        self._note(l0)
        origin = self._z
        self._log(f"[PP] algo={self.ALGO} start={math.exp(l0):.1f} 雜訊 {self._noise:.4f} ln "
                  f"行程±{TRAVEL_LIMIT}")

        # ── 第 1 趟:快速找峰 ──
        d, lv = 1, None
        for attempt in range(3):
            room = TRAVEL_LIMIT - d * (self._z - origin)
            if room < 200:
                d = -d
                continue
            lv = yield from self._sweep(d, FAST_DELAY, room / (1e6 / FAST_DELAY), "peak",
                                        rise=max(P1_RISE, 4 * self._fnoise), drop=max(P1_DROP, 4 * self._fnoise),
                                        wrong=max(P1_WRONG, 4 * self._fnoise))
            if lv["stop"] == "peak":
                break
            self._log(f"[PP] 第 1 趟 {'方向錯' if lv['stop'] == 'wrong' else '到行程上限'} → 反向")
            d = -d
        else:
            lv = None
        if lv is None or lv["stop"] != "peak":
            self._log("[PP] 兩側都沒掃到峰 → 回出發點")
            self._goto_time(origin)
            self._finish(self._best_l, "FAIL no peak")
            return

        best = self._robust_max(lv)
        if not self.TWO_PASS:
            # ── 第 2 趟:中速反向,取得精確的最高銳利度 S* ──
            for attempt in range(2):
                d = -d
                lv = yield from self._sweep(d, self.MID, 4.0, "peak",
                                            rise=max(P2_RISE, 3 * self._fnoise), drop=max(P2_DROP, 4 * self._fnoise),
                                            wrong=max(P2_DROP, 4 * self._fnoise))
                if lv["stop"] == "peak":
                    best = self._robust_max(lv)
                    break
                self._log(f"[PP] 第 2 趟沒過峰({lv['stop']})→ 再反向")
        # ── 最後一趟:慢速反向,達 S* 的 98% 立刻停(pingpong 第 3 趟 / pingpong2 第 2 趟) ──
        l_rest = self._last_l
        for k in range(MAX_FINAL_RETRY + 1):
            d = -d
            sig = self._fnoise
            tgt = best - max(TARGET_FRAC, 2 * sig)
            if self.TWO_PASS:
                lv = yield from self._sweep(d, self.SLOW, 8.0, "targetpeak", target=tgt,
                                            drop=max(PASS_DROP, 4 * sig), drop2=max(OVER_DROP, 2 * sig))
                best = max(best, self._robust_max(lv))
            else:
                lv = yield from self._sweep(d, self.SLOW, 8.0, "target", target=tgt,
                                            drop=max(PASS_DROP, 4 * sig))
            l_rest = max((yield from self._meas()), self._last_l)
            ok = l_rest >= best - max(ACCEPT_FRAC, 3 * sig)
            self._log(f"[PP] 最後一趟停止={lv['stop']} 停穩後 {math.exp(l_rest):.1f} "
                      f"(S*={math.exp(best):.1f},接受 ≥{math.exp(best - max(ACCEPT_FRAC, 3 * sig)):.1f})"
                      f" → {'OK' if ok else '偏低,再慢掃一次'}")
            if ok:
                self._finish(l_rest, "converged")
                return
            if lv["stop"] == "passed":
                best = self._robust_max(lv)      # 這一趟真正看到的最高值較可信
        self._finish(l_rest, "landing below expected")

    # ── 雜訊 ──
    def _set_noise(self, ls):
        self._noise = max(statistics.stdev(ls), 0.003) if len(ls) > 1 else 0.01
        if not hasattr(self, "_fnoise"):
            self._fnoise = max(self._noise * 1.5, 0.005)

    @staticmethod
    def _frame_noise(l):
        """單幀雜訊(ln):二次差分的 MAD,線性升降不影響。"""
        if len(l) < 8:
            return None
        d2 = [l[i + 1] - 2 * l[i] + l[i - 1] for i in range(1, len(l) - 1)]
        med = statistics.median(d2)
        return 1.4826 * statistics.median(abs(x - med) for x in d2) / math.sqrt(6)

    @staticmethod
    def _robust_max(lv):
        v = sorted(lv["lm"], reverse=True)
        return v[2] if len(v) >= 5 else (v[0] if v else lv["max"])

    # ── 連續掃描(邊走邊測);規則在 _update_during_move 每幀判斷 ──
    def _sweep(self, d, delay, max_s, rule, **th):
        v = 1e6 / delay
        lv = {"l": [], "lm": [], "l0": None, "max": -1e9, "stop": None, "rule": rule, "t0": None, "t1": None, "win": 3}
        lv.update(th)
        self._live = lv
        z_start = self._z
        self._move_count += 1
        self._last_dir = d
        self._log(f"[PP][SWEEP {self._move_count}] dir={d:+d} {delay}us 最多 {max_s:.1f}s 規則={rule} "
                  + " ".join(f"{k}={v:.3f}" for k, v in th.items()))
        self._move_in_progress = True
        self._motor_abort.clear()

        def _run():
            lv["t0"] = time.time()
            try:
                self._raw_move(max_s, delay, d > 0)
            finally:
                lv["t1"] = time.time()
                self._last_move_time = lv["t1"]
                self._move_in_progress = False
        self._move_thread = threading.Thread(target=_run, daemon=True)
        self._move_thread.start()
        l_end = yield from self._meas()          # 停止、穩定後的第一個評分
        self._live = None
        self._z = z_start + d * v * (lv["t1"] - lv["t0"])     # 只用於行程限制與回出發點
        l2 = yield from self._meas()
        fn = self._frame_noise(lv["l"])
        if fn is not None:
            self._fnoise = max(fn, 0.003)
        self._log(f"[PP][SWEEP {self._move_count}] 停止={lv['stop'] or '時間到'} 幀數 {len(lv['l'])} "
                  f"最高 {math.exp(lv['max']):.1f} 停穩後 {math.exp(max(l_end, l2)):.1f} 單幀雜訊 {self._fnoise:.4f}")
        if lv["stop"] is None:
            lv["stop"] = "limit"
        return lv

    def _update_during_move(self, raw_score):
        lv = self._live
        if lv is None or lv["t0"] is None:
            return
        lv["l"].append(_ln(raw_score))
        n = lv["win"]
        if len(lv["l"]) < n:
            return
        lm = statistics.median(lv["l"][-n:])         # n 幀中位數去單幀雜訊
        lv["lm"].append(lm)
        if lv["l0"] is None:
            lv["l0"] = lm
        lv["max"] = max(lv["max"], lm)
        if lv["rule"] == "peak":
            rose = lv["max"] - lv["l0"] >= lv["rise"]
            if rose and lv["max"] - lm >= lv["drop"]:
                lv["stop"] = "peak"
            elif not rose and lv["l0"] - lm >= lv["wrong"]:
                lv["stop"] = "wrong"
        elif lv["rule"] == "targetpeak":             # 達標後改成「過峰小降就停」
            if not lv.get("armed") and lm >= lv["target"]:
                lv["armed"] = True
            if lv.get("armed") and lv["max"] - lm >= lv["drop2"]:
                lv["stop"] = "peak"
            elif not lv.get("armed") and lv["max"] - lm >= lv["drop"] and lv["max"] > lv["l0"]:
                lv["stop"] = "passed"
        else:  # target
            if lm >= lv["target"]:
                lv["stop"] = "target"
            elif lv["max"] - lm >= lv["drop"] and lv["max"] > lv["l0"]:
                lv["stop"] = "passed"
        if lv["stop"]:
            self._motor_abort.set()

    def _goto_time(self, z_target):
        dz = z_target - self._z
        if abs(dz) >= 1:
            self._zmove(dz)


class PingPongFastAF(PingPongAF):
    """pingpong 加速版:中速 1100 µs、慢速 3000 µs(各快一倍),其餘相同。"""
    ALGO = "ppfast"
    MID, SLOW = 1100, 3000


class PingPong2AF(PingPongAF):
    ALGO = "pingpong2"
    TWO_PASS = True
