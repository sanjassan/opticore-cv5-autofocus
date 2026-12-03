"""1011 — 以 1005(smart6.py,不改)為底,依 10/08 實測 95 次加三件事。

10/08 實測(1005 新介面,hybridhz3f / peakstop3f,位置 A):
  - 起點到 1.8~2.5(離焦點約 36000~39000 step)全部對到真峰(約 2290),5 次階梯測試 9/9 全過;
    只有 1 次 FAIL(12:50,起點 1.76,兩邊各掃 55000 step 都沒找到)。
  1. Z 軸到底沒動:13:11、13:43 兩次,第一趟往 +1 走了 55000 step,畫面分數 15.6 秒內完全沒變(2.42~2.47),
     之後反向 39000 step 就找到峰。代表鏡頭已在 +1 那一端的盡頭(大旋鈕轉到底),馬達再轉也不動;
     白白多花 15 秒。所有正常移動的粗掃,前 12000 step 分數至少變 2.9%;這兩次只有 0.8%。
     → 粗掃前 12000 step 分數變化 < 1.5% → 判斷「Z 軸沒在動(到底)」→ 立刻反向;兩邊都這樣就停下報告。
  2. 已經在焦點附近還做完整粗掃:起點就有真峰 97~100%(再按一次)也要先走錯邊再回來,5.4~6.2 秒。
     → 起點 ≥ 記憶真峰 30% → 不粗掃,直接在原地靜止細掃(模擬 ~3 秒)。
  3. peakstop 落點只有記憶真峰的 93~97%(hybridhz3f 96~100%):落點只跟「中速趟移動中最高」和本次靜止量測比,
     而本次靜止量測裡就只有落點本身最接近峰。
     → peakstop4:落點還要 ≥ 記憶真峰 95%,否則改靜止細掃。
  另:每次結果算出「起點在焦點的哪一側、離多遠」寫進 log([HY][OP2]),給介面的測試進度格用
     (10/08 操作人員按的「習慣側 / 另一側」鈕和實際方向對不上:兩個鈕各按 25 次,實際兩邊都有)。

版本:hybridhz4f(280 µs,主力)/ hybridhz4x(220 µs,實驗:更快)/ hybridhz4(366 µs,馬達保守)/ peakstop4f(280 µs)。
"""

import math
import statistics

from align.af import smart4 as _h
from align.af import smart6 as _s6

STALL_N = 12000          # 粗掃前 12000 step
STALL_TOL = 0.015        # 分數變化(趨勢與最大偏離)都 < 1.5% → 沒在動
NEAR_FRAC = 0.30         # 起點 ≥ 記憶真峰 30% → 直接細掃
PEAK_LAND_FRAC = 0.95    # peakstop4:落點要 ≥ 記憶真峰 95%
DIST_CLASSES = ((5000, "near"), (15000, "mid"), (30000, "far"), (10 ** 9, "vfar"))


def dist_class(d):
    for lim, name in DIST_CLASSES:
        if d < lim:
            return name
    return "vfar"


class Fast4Mixin:
    LADDER_OK = True

    def _take_snapshot(self):
        super()._take_snapshot()
        self._z_run0 = self._z
        self._stalls = []

    # ── 1. Z 軸沒在動 ───────────────────────────────────────────────────────
    def _update_during_move(self, raw_score):
        super()._update_during_move(raw_score)
        lv = self._live
        if (lv is None or lv["stop"] or lv.get("rule", "coarse") != "coarse" or lv.get("stall_checked")
                or len(lv["z"]) < 20):
            return
        z0 = lv["z"][0]
        if abs(lv["z"][-1] - z0) < STALL_N:
            return
        lv["stall_checked"] = True
        w = lv["l"]
        q = max(3, len(w) // 6)
        trend = statistics.median(w[-q:]) - statistics.median(w[:q])
        med = statistics.median(w)
        dev = max(abs(x - med) for x in w)
        # 趨勢 < 1.5%,且抖動不超過靜止雜訊的 5 倍(移動時畫面紋理會變,抖動比靜止大 10 倍左右)
        if abs(trend) < STALL_TOL and dev < max(STALL_TOL, 5 * self._sig):
            lv["stop"], lv["why"] = "stall", (f"走了 {STALL_N} step 分數只變 {abs(trend):.1%}、抖動 {dev:.1%}"
                                              f"(正常移動抖動至少 2.9%)→ Z 軸可能已到底或馬達沒在轉")
            self._motor_abort.set()

    def _coarse_sweep(self, d, origin, delay=None, rule="coarse", drop=None, max_dist=None):
        lv = yield from super()._coarse_sweep(d, origin, delay, rule, drop, max_dist)
        if rule == "coarse" and lv["stop"] == "stall":
            self._limit_dirs.add(d)
            self._stalls.append(d)
            self._L("STALL", f"往 {d:+d} 走 {STALL_N} step 畫面幾乎沒變 → 當作這邊到底了,反向"
                             f"(若每次都在同一邊發生,代表轉糊時已經轉到 Z 軸盡頭)")
        return lv

    def _coarse_find(self, origin):
        found = yield from super()._coarse_find(origin)
        if found is None and len(set(self._stalls)) == 2:
            self._L("STALL", "兩個方向畫面都沒變 → Z 軸可能沒在動:請檢查馬達電源/連線,或轉糊時是否已轉到底")
        return found

    # ── 2. 已在焦點附近:直接細掃 ───────────────────────────────────────────────
    def _near_fast(self, l0):
        mem = self._mem_peak
        if not mem or l0 < math.log(NEAR_FRAC * mem):
            return False
        self._L("FAST", f"起點 {math.exp(l0):.0f} 已是記憶真峰 {mem:.0f} 的 {math.exp(l0) / mem:.0%}"
                        f"(≥ {NEAR_FRAC:.0%})→ 不粗掃,直接在原地靜止細掃")
        return True

    # ── 每次結果:起點在焦點哪一側、多遠 ─────────────────────────────────────────
    def _finish(self, l, reason):
        z0 = getattr(self, "_z_run0", None)
        info = {}
        if z0 is not None and not str(reason).startswith("FAIL") and self._static:
            dz = z0 - self._z                      # 起點相對焦點(焦點 = 這次的落點)
            info = {"dz": dz, "side": "Z-" if dz < 0 else "Z+", "dclass": dist_class(abs(dz))}
            self._L("OP2", f"起點在焦點的 {info['side']} 側 {abs(dz):.0f} step(分級 {info['dclass']})")
        if getattr(self, "_stalls", None):
            self._L("OP2", f"這次有 {len(self._stalls)} 趟判斷 Z 軸沒在動(方向 {self._stalls})")
        super()._finish(l, reason)
        if isinstance(self.last_result, dict):
            self.last_result.update(info)
            self.last_result["stall"] = list(getattr(self, "_stalls", []))
            self.last_result["algo"] = self.ALGO


class HybridHz4FastAF(Fast4Mixin, _s6.HybridHz3FastAF):
    """hybridhz3f + Z 軸沒動偵測 + 焦點附近直接細掃。主力版本。"""
    ALGO = "hybridhz4f"
    COARSE = 280

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        l0 = yield from self._noise()
        if self._near_fast(l0):
            self._phase("細掃")
            yield from self._fine_and_finish(self._z, self._w_est, self._dir_prior, {"z_unc": None, "v": 1.0})
            return
        origin = self._z
        self._phase("粗掃")
        found = yield from self._coarse_find(origin)
        if found is None:
            return
        lv, d = found
        zc, w = self._peak_from_sweep(lv, d)
        yield from self._fine_and_finish(zc, w, d, lv)


class HybridHz4XAF(HybridHz4FastAF):
    """實驗:粗掃 220 µs(比 280 快約 27%)。馬達異音或掉步 → 改用 hybridhz4f。"""
    ALGO = "hybridhz4x"
    COARSE = 220


class HybridHz4AF(HybridHz4FastAF):
    """粗掃 366 µs(馬達最保守)。"""
    ALGO = "hybridhz4"
    COARSE = 366


class PeakStop4FastAF(Fast4Mixin, _s6.PeakStop3FastAF):
    """peakstop3f + Z 軸沒動偵測 + 焦點附近直接細掃 + 落點要 ≥ 記憶真峰 95%。"""
    ALGO = "peakstop4f"
    COARSE = 280

    def _run_one(self):
        self._best_l, self._min_l = -1e9, 1e9
        l0 = yield from self._noise()
        if self._near_fast(l0):
            self._phase("細掃")
            yield from self._fine_and_finish(self._z, self._w_est, self._dir_prior, {"z_unc": None, "v": 1.0})
            return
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
        self._phase("落點")
        self._move((z_peak - d2 * _h.TAKEUP_STEPS) - self._z, _h.RETURN_DELAY)
        self._move(z_peak - self._z, _h.LAND_DELAY)
        l = yield from self._static_meas("land")
        best_static = max(p[1] for p in self._static)
        acc = max(_h.ACCEPT, 3 * self._sig)
        mem = self._mem_peak
        ok_mem = (not mem) or l >= math.log(PEAK_LAND_FRAC * mem)
        ok = l >= top - acc and l >= best_static - acc and ok_mem
        self._L("LAND", f"z={self._z:.0f} 靜止 {math.exp(l):.1f}:中速趟最高的 {math.exp(l - top):.1%}、"
                        f"本次靜止最高的 {math.exp(l - best_static):.1%}"
                        + (f"、記憶真峰的 {math.exp(l) / mem:.1%}" if mem else "")
                        + f" → {'OK' if ok else '不夠,改靜止細掃'}")
        if ok:
            self._dir_prior = d
            self._save_learned()
            self._finish(l, "converged")
            return
        yield from self._fine_and_finish(z_peak, self._w_est, d, lv2)
