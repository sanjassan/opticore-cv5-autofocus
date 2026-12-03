#!/usr/bin/env python3
"""自動對焦離線模擬器 v7(1011):v6 + --endstop(10/08:轉糊轉到 Z 軸盡頭,馬達再往那邊轉鏡頭不動)
  + 1011 版(hybridhz4f / hybridhz4x / hybridhz4 / peakstop4f)。
以下為 v6 說明:
自動對焦離線模擬器 v6(1001):加入 10/01 實測的曲線與兩種假峰(--multipeak)。
  - 曲線(習慣側 = 操作人員轉糊的那一側)直接用 10/01 八次長距離粗掃的實測值(每 1000 step 中位數,
    真峰 1690):1500→300、5500→41、10500→10.5、20500→4.15、26500→3.17(谷)、28500→2.90、34500→2.53、
    38000→2.1;每次情境隨機 真峰 ×0.85~1.15、距離 ×0.9~1.1
  - 小山丘:習慣側 26800~28300 step,高出當地 0.40~0.65 分(實測 3.4~3.7),寬 σ 350~600
    (10/01:起點在小山丘外側時 0925 各版停在 3.1~3.7 並回報 converged)
  - 次峰:另一側 6000~20000 step,高度為真峰的 9~15%、形狀同真峰(寬 ×0.8~1.6)(10/01:停在 207)
  - 每幀直送:送 60 次/秒但只有 30 張新影像(實測 59.6 / 29),--unique-hz 60 可關掉重複
  起點五種:near / mid(真峰與小山丘之間)/ lobe(小山丘附近)/ beyond(小山丘外側到 42000)/ second(次峰外側)
  --ladder:1001 版的「遠近階梯測試」(先對焦 → 回焦點往習慣側轉糊 3000~36000 step 再對焦)
以下為 v5 說明:
自動對焦離線模擬器 v5(0925):依版本切換相機取樣路徑 + 全自動測試模式。
  - WANT_DIRECT_FOCUS 的版本:每幀直送 54 Hz、延遲 --lat-direct(預設 0.04 s)、附拍攝時間戳
    (時間戳比實際曝光晚 0.03 s,模擬 cap.read() 回傳時間);其他版本維持 v4 的 10 Hz / 0.3 s
  - --autotest N:設 AF_AUTOTEST=N,每個情境只按一次,程式自己轉糊→對焦 N 次;逐次記錄結果
以下為 v4 說明:
自動對焦離線模擬器 v4(0924):依 0923 實機 40 筆 log 校正硬體參數。

v4 與 v3 的差別(全部來自 0923 實測):
  - 對焦程式每秒只收到約 10 個銳利度分數(v3 假設 50):8.25 秒的掃描只收到 84 個
  - 影像延遲約 0.3 秒(v3 假設 0.02):liveseek 用 0.03 秒補償,峰位置因此偏了約 500 step
  - 移動中的曝光模糊(30 ms 曝光內的位置平均)
  - 起點:操作人員會把焦距轉開 3000~18000 step,方向多半與上一次相同(習慣)
  - 峰形固定為 0923 那片:靜止峰值約 1740、半高半寬約 470 step
v3 以前的說明:
自動對焦離線模擬器 v3(0922 第二批):同 v2(0921 實測峰形),加入 pingpong 兩版與 --latency(相機延遲幀數)。

以下為 v2 說明:
自動對焦離線模擬器 v2(0922):曲線改用 0921 實測 log 重建的形狀。

與 af_sim.py(0919)的差別:
  - 峰形 S = base + A / (1 + (d/w)^p):寬峰 + 冪次長尾巴。0921 實測 w≈470、p≈1.5;
    這裡 w 在 60~600 之間隨機(涵蓋 06-30 的窄峰 ~80 與 0921 的寬峰),p 在 1.3~1.8
  - 起點與重按情境改成實際用法:檢測物不動、每次按之前手動把焦距轉開 300~30000 step
  - 雜訊:0921 實測原地 5 次量測 σ 約 0.2~1.7%,取 1.5% + 加性 0.05
  - --realistic:只用 0921 那片的峰形(w≈470、A≈2700)來對照實機結果
(以下為 0919 版說明,驅動方式不變)

假相機 + 假 Z 軸(含齒隙),對焦曲線參數取自實測 log:
  - 06-30 af_20260630_195422:峰 1555,離峰 ±58 step 掉到 ~80%,尾巴很長(±400 step 仍有 ~20%)
  - 09-18 cv55/CV5 共 33 筆:同一片真峰 150~1100 皆有(依晶粒/位置),模糊處單幀雜訊約 5%
  - 舊版 BACKLASH_TAKEUP_UNITS=6(@2600 ≈ 115 step)「需略大於實際齒隙」→ 齒隙取 40~110 step
控制器本身完全不改,照 UI 的方式驅動:相機執行緒每幀 tick_focus,AF 執行緒輪詢 update(),
Z 軸經 sync_move_fn 每 15 ms 一片(同 ui/app.py 的 _af_sync_move,可被中斷)。
時間以 SPEEDUP 倍速執行(控制器的 time 模組被換成縮放時鐘,所有計時一致)。

用法:
  python align/tests/af_sim.py                 # 全部演算法,預設 48 組情境
  python align/tests/af_sim.py --trials 96 --algos legacy,slope
  python align/tests/af_sim.py --dump-worst 2  # 另存各演算法最差幾次的完整 log
"""

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import threading
import time as _rt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["AF_LEARN_PATH"] = "none"      # 模擬時不讀寫實機的學習值檔案
sys.path.insert(0, ROOT)
LEGACY_PATH = os.path.expanduser("~/下載/CV5/align/af/controller.py")  # 0918 實際在跑的版本
REALISTIC = False
MULTIPEAK = False     # --multipeak:加入小山丘與次峰
LATENCY_FRAMES = 3   # = LATENCY_S × FPS
SPEEDUP = 5.0
FPS = 10.0            # 對焦程式實際收到分數的頻率(0923 實測 ~10 Hz)
LATENCY_S = 0.3       # 影像延遲(0923 實測推估)
DIRECT_HZ = 60.0      # 每幀直送:每秒送幾次(實測 59.6)
UNIQUE_HZ = 30.0      # 其中新影像幾張(實測 29;其餘是同一張重送)
LADDER = False        # --ladder
REALNOISE = False     # --realnoise:10/08 實測雜訊(靜止 0.4%,移動中畫面紋理變化另加 1.5%)
ENDSTOP = False       # --endstop:遠的起點剛好在 Z 軸盡頭(往外再轉鏡頭不動)
HINT = False          # --hint:模擬「前一天留下的舊記憶真峰」(超過 2 小時,只當尺度)
LOW_CONTRAST = False  # --low-contrast:真峰只有底的 1.5~2.5 倍(測「沒有降一半的峰」的退路)
LAT_DIRECT = 0.04     # --lat-direct
TCAP_LAG = 0.03       # 拍攝時間戳比實際曝光晚多少
AUTOTEST = 0
DEFOCUS_REL = False   # --defocus-rel:起點依「銳利度剩峰值的比例」設定(窄峰轉一點點就很糊)
EXPOSURE_S = 0.03     # 移動模糊:曝光時間內位置平均
PRESS_TIMEOUT = 130.0
NOISE_MULT = 1.0     # --noise:雜訊倍率(壓力測試)
BL_MAX = 110.0       # --backlash-max:齒隙上限(step)

ALGOS = {
    "legacy": "CV5 原版(0918 測試用的)",
    "warm":   "0919 warmstart:相對門檻",
    "slope":  "0919 slope:斜率+雜訊顯著性+拋物線擬合",
    "model":  "0919 model:slope + 記住上次峰(位置/峰寬)",
    "slope2":   "0922 slope2:slope 校正版(步距/行程/細掃依峰寬)",
    "tailfit":  "0922 tailfit:峰形模型從尾巴估峰位置直接跳",
    "liveseek": "0922 liveseek:連續邊走邊測,升後降一半即煞車",
    "pingpong":  "0922b pingpong:快→中→慢來回掃,最後達最高值 98% 即停",
    "pingpong2": "0922b pingpong2:快→慢兩趟,達標後過峰降 1.5% 即停",
    "ppfast":    "0922b ppfast:pingpong 中速/慢速各快一倍",
    "hybrid":    "0924 hybrid:快速連續粗掃(366µs)+ 靜止細掃,延遲自我學習",
    "hybrid550": "0924 hybrid550:同 hybrid,粗掃 550µs",
    "hybrid12":    "0925 hybrid12:0924 hybrid + 自動測試 + 速度保護(10 Hz 路徑)",
    "hybridhz":    "0925 hybridhz:hybrid + 每幀直送 54 Hz + 拍攝時間戳",
    "hybridhz550": "0925 hybridhz550:同上,粗掃 550µs",
    "peakstop":    "0925 peakstop:每幀直送,邊跑邊找最高點就停",
    "golden":      "0925 golden:粗掃 + 黃金分割靜止搜尋",
    "segment":     "0925 segment:全程分段取樣(走一段停下量)",
    "hybridhz3":   "1005 hybridhz3:記憶模式(低於記憶 25% 不停不反向)、記憶只往上",
    "peakstop3":   "1005 peakstop3:同上 + 落點要 ≥ 靜止最高 97%",
    "golden3":     "1005 golden3(不推薦)",
    "hybridhz3f":  "1005 hybridhz3f:粗掃 280µs",
    "peakstop3f":  "1005 peakstop3f:粗掃 280µs",
}

# 10/01 實測(新介面 100% ROI)習慣側曲線:離真峰距離(step)→ 分數(真峰 1690;8 次長距離粗掃每 1000 step 中位數)
HABIT_TABLE = [(1500, 300), (2500, 150), (3500, 85), (4500, 57), (5500, 41), (6500, 29), (7500, 22), (8500, 16.5),
               (9500, 12.8), (10500, 10.5), (11500, 9.0), (12500, 8.0), (13500, 7.3), (14500, 6.8), (15500, 6.3),
               (16500, 5.9), (17500, 5.4), (18500, 4.95), (19500, 4.55), (20500, 4.15), (21500, 3.8), (22500, 3.58),
               (23500, 3.42), (24500, 3.33), (25500, 3.22), (26500, 3.17), (27500, 3.05), (28500, 2.90),
               (29500, 2.78), (30500, 2.74), (31500, 2.66), (32500, 2.58), (33500, 2.56), (34500, 2.53),
               (38000, 2.10), (45000, 1.50), (60000, 1.00), (100000, 0.80)]


def table_shape(d):
    """習慣側曲線(不含小山丘),真峰 = 1。d ≥ 0。1500 step 內用 1/(1+(d/470)^1.32)(470→0.5、1500→0.178 接上表)。"""
    if d < 1500:
        return 1.0 / (1.0 + (d / 470.0) ** 1.32)
    for (d0, s0), (d1, s1) in zip(HABIT_TABLE, HABIT_TABLE[1:]):
        if d <= d1:
            f = (d - d0) / (d1 - d0)
            return math.exp(math.log(s0) + f * (math.log(s1) - math.log(s0))) / 1690.0
    return HABIT_TABLE[-1][1] / 1690.0


class ScaledTime:
    def __init__(self, k):
        self.k = k
        self.t0 = _rt.time()

    def time(self):
        return self.t0 + (_rt.time() - self.t0) * self.k

    def sleep(self, s):
        _rt.sleep(max(0.0, s) / self.k)


class World:
    def __init__(self, rng):
        if REALISTIC:                             # 0923 那片:靜止峰值 ~1740、w≈470
            self.A = rng.uniform(1650, 1800)
            self.w = 470 * rng.uniform(0.85, 1.15)
        else:
            self.A = math.exp(rng.uniform(math.log(150), math.log(3000)))
            self.w = math.exp(rng.uniform(math.log(60), math.log(600)))
        self.p = rng.uniform(1.3, 1.8)
        self.base = rng.uniform(0.5, 2.0)
        if LOW_CONTRAST:
            self.base = rng.uniform(20, 200)
            self.A = self.base * rng.uniform(0.5, 1.5)
        self.B = rng.uniform(40, BL_MAX)          # 齒隙
        self.noise = 0.015 * NOISE_MULT
        self.z0 = 0.0                             # 峰的鏡頭位置
        self.mp = False                           # --multipeak:用 10/01 實測曲線
        self.end = None                           # (下限, 上限) 鏡頭行程盡頭(--endstop)
        self.motor = 0.0
        self.lens = 0.0
        self.hist = []                            # (t, lens) 供曝光模糊
        self.lock = threading.Lock()

    def setup_multipeak(self, rng, habit):
        self.mp = True
        self.habit = habit
        self.A = 1690.0 * rng.uniform(0.85, 1.15)
        self.ws = rng.uniform(0.9, 1.1)
        self.w = 470.0 * self.ws
        self.lobe = (rng.uniform(26800, 28300) * self.ws, rng.uniform(0.40, 0.65) * self.A / 1690.0,
                     rng.uniform(350, 600) * self.ws)
        self.second = (rng.uniform(8000, 40000) * self.ws, rng.uniform(0.09, 0.16), rng.uniform(0.8, 1.6) * self.ws)
        self.drift = (rng.uniform(0.05, 0.20), rng.uniform(20000, 40000), rng.uniform(0, 2 * math.pi))   # 實測約每千步 2~3%

    def S(self, z):
        d = z - self.z0
        if not self.mp:
            return self.base + self.A / (1.0 + (abs(d) / self.w) ** self.p)
        s = self.habit * d                        # > 0:習慣側
        v = self.A * table_shape(abs(d) / self.ws)
        amp, lam, ph = self.drift                 # 底噪慢漂移(離焦很遠時分數與距離無關地起伏 ±15~40%)
        v *= 1.0 + amp * math.sin(2 * math.pi * d / lam + ph) * min(1.0, abs(d) / 15000.0)
        if s > 0:
            c, amp, sg = self.lobe
            v += amp * math.exp(-((s - c) ** 2) / (2 * sg * sg))
        else:
            c, h, ws2 = self.second
            v += h * self.A * table_shape(abs(-s - c) / ws2)
        return v

    def peak_value(self):
        return self.S(self.z0)

    def ratio(self):
        return self.S(self.lens) / self.peak_value()

    def blurred(self, now):
        """曝光期間(EXPOSURE_S)的位置平均 → 移動中分數較低。"""
        with self.lock:
            pts = [z for t, z in self.hist if t >= now - EXPOSURE_S] + [self.lens]
        return sum(self.S(z) for z in pts) / len(pts)

    def move_motor(self, dz, now=None):
        with self.lock:
            if now is not None:
                self.hist.append((now, self.lens))
                if len(self.hist) > 50:
                    del self.hist[:25]
            self.motor += dz
            h = self.B / 2
            if self.motor - self.lens > h:
                self.lens = self.motor - h
            elif self.motor - self.lens < -h:
                self.lens = self.motor + h
            if self.end is not None:              # 到盡頭:鏡頭不動、馬達掉步(馬達計數跟著鏡頭)
                lo, hi = self.end
                if self.lens < lo or self.lens > hi:
                    self.lens = min(hi, max(lo, self.lens))
                    self.motor = self.lens

    def shift_lens(self, dz):
        with self.lock:
            self.motor += dz
            self.lens += dz


class FakeMC:
    def __getattr__(self, name):          # set_speed/forward/reverse/stop/run_for... 全部 no-op
        return lambda *a, **k: None


def load_algo(name, clock):
    import align.af.controller as ctrl
    ctrl.time = clock
    if name == "legacy":
        spec = importlib.util.spec_from_file_location("legacy_af_controller", LEGACY_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.time = clock
        return mod.AutofocusController
    if name == "warm":
        return ctrl.AutofocusController
    if name in ("hybridhz2", "peakstop2", "golden2", "hybridhz2f", "peakstop2f"):     # 對照:放進 1001 資料夾跑
        import align.af.smart2 as smart2
        import align.af.smart4 as smart4
        import align.af.smart5 as smart5
        import align.af.smart6 as smart6
        for m in (smart2, smart4, smart5, smart6):
            m.time = clock
        return {"hybridhz2": smart6.HybridHz2AF, "peakstop2": smart6.PeakStop2AF,
                "golden2": smart6.Golden2AF, "hybridhz2f": smart6.HybridHz2FastAF,
                "peakstop2f": smart6.PeakStop2FastAF}[name]
    if name in ("hybridhz4f", "hybridhz4x", "hybridhz4", "peakstop4f"):
        import align.af.smart2 as smart2
        import align.af.smart4 as smart4
        import align.af.smart5 as smart5
        import align.af.smart6 as smart6
        import align.af.smart7 as smart7
        for m in (smart2, smart4, smart5, smart6, smart7):
            m.time = clock
        return {"hybridhz4f": smart7.HybridHz4FastAF, "hybridhz4x": smart7.HybridHz4XAF,
                "hybridhz4": smart7.HybridHz4AF, "peakstop4f": smart7.PeakStop4FastAF}[name]
    if name in ("hybridhz3", "peakstop3", "golden3", "hybridhz3f", "peakstop3f"):
        import align.af.smart2 as smart2
        import align.af.smart4 as smart4
        import align.af.smart5 as smart5
        import align.af.smart6 as smart6
        for m in (smart2, smart4, smart5, smart6):
            m.time = clock
        return {"hybridhz3": smart6.HybridHz3AF, "peakstop3": smart6.PeakStop3AF,
                "golden3": smart6.Golden3AF, "hybridhz3f": smart6.HybridHz3FastAF,
                "peakstop3f": smart6.PeakStop3FastAF}[name]
    if name in ("hybrid12", "hybridhz", "hybridhz550", "peakstop", "golden", "segment"):
        import align.af.smart2 as smart2
        import align.af.smart4 as smart4
        import align.af.smart5 as smart5
        for m in (smart2, smart4, smart5):
            m.time = clock
        return {"hybrid12": smart5.AF5Base, "hybridhz": smart5.HybridHzAF, "hybridhz550": smart5.HybridHz550AF,
                "peakstop": smart5.PeakStopAF, "golden": smart5.GoldenAF, "segment": smart5.SegmentAF}[name]
    if name in ("hybrid", "hybrid550"):
        import align.af.smart2 as smart2
        import align.af.smart4 as smart4
        smart2.time = clock
        smart4.time = clock
        return {"hybrid": smart4.HybridAF, "hybrid550": smart4.Hybrid550AF}[name]
    if name in ("pingpong", "pingpong2", "ppfast"):
        import align.af.smart2 as smart2
        import align.af.smart3 as smart3
        smart2.time = clock
        smart3.time = clock
        return {"pingpong": smart3.PingPongAF, "pingpong2": smart3.PingPong2AF, "ppfast": smart3.PingPongFastAF}[name]
    if name in ("slope2", "tailfit", "liveseek"):
        import align.af.smart2 as smart2
        smart2.time = clock
        return {"slope2": smart2.SmartAF2, "tailfit": smart2.TailFitAF, "liveseek": smart2.LiveSeekAF}[name]
    import align.af.smart as smart
    smart.time = clock
    return {"slope": smart.SmartAF, "model": smart.ModelAF}[name]


def _mp_offset(rng, w, habit, kind):
    """多峰情境的起點(相對真峰)。"""
    ws = w.ws
    if kind == "near":
        return habit * rng.uniform(300, 3000) * ws
    if kind == "mid":
        return habit * rng.uniform(8000, 24000) * ws
    if kind == "lobe":
        return habit * rng.uniform(25500, 29500) * ws
    if kind == "beyond":
        return habit * rng.uniform(30000, 50000) * ws
    if kind == "other":                                               # 另一側、真峰與次峰之間
        return -habit * rng.uniform(3000, max(3500, w.second[0] - 2000))
    return -habit * (w.second[0] + rng.uniform(1500, 10000) * ws)     # second:次峰外側


def run_trial(args):
    algo, seed, capture = args
    sys.stdout = open(os.devnull, "w")       # 控制器會 print,模擬時關掉
    rng = random.Random(seed)
    nrng = random.Random(seed * 7919 + 1)
    clock = ScaledTime(SPEEDUP)
    cls = load_algo(algo, clock)
    w = World(rng)
    # 0923 實測:操作人員轉開 3000~18000 step,方向多半相同(習慣)
    start_kind = ["near", "mid", "far", "vfar"][seed % 4]
    mag = {"near": (0, 800), "mid": (800, 6000), "far": (6000, 12000), "vfar": (12000, 18000)}[start_kind]
    habit = rng.choice([-1, 1])
    if LADDER:
        habit = -1                                # 階梯測試往 -1 轉糊(= 10/01 實機的習慣側)
    if MULTIPEAK:
        w.setup_multipeak(rng, habit)
        start_kind = "near" if LADDER else ["near", "mid", "lobe", "beyond", "second", "other"][seed % 6]
        w.shift_lens(_mp_offset(rng, w, habit, start_kind))
        if ENDSTOP and start_kind in ("beyond", "second"):
            e = w.lens                            # 起點就在盡頭:往外(遠離焦點)再轉鏡頭不動
            w.end = (e, 1e9) if e < w.z0 else (-1e9, e)
    elif DEFOCUS_REL:
        # 操作人員是「轉到很糊」為止:起點銳利度 = 峰值的 r(near 30%~ … vfar 0.2%)
        rmin, rmax = {"near": (0.3, 0.8), "mid": (0.05, 0.3), "far": (0.01, 0.05), "vfar": (0.002, 0.01)}[start_kind]
        r = math.exp(rng.uniform(math.log(rmin), math.log(rmax)))
        w.shift_lens(habit * w.w * ((1 / r) - 1) ** (1 / w.p))
    else:
        w.shift_lens(habit * rng.uniform(*mag))
    # 檢測物不動;重按前:沒動 / 手動轉糊(300~30000 step,方向隨機,控制器不知道)
    disturb = [rng.choice(["same", "defocus", "defocus"]) for _ in range(2)]
    if MULTIPEAK:
        disturb = [rng.choice(["same", "mid", "lobe", "beyond", "beyond", "second", "other"]) for _ in range(2)]
    dist_params = [(rng.uniform(-1, 1), rng.uniform(0, 1), habit if rng.random() < 0.8 else -habit)
                   for _ in range(2)]

    af = cls(motor_ctrl=None)
    af.mc = FakeMC()
    if HINT and hasattr(af, "_mem_peak"):
        af._mem_peak = w.peak_value() * rng.uniform(0.7, 1.3)
        af._mem_t = clock.time() - 3 * 3600
    logbuf = []
    af._open_log = lambda: None
    af._close_log = lambda: None
    af._log = lambda msg, echo=True: logbuf.append(f"{clock.time() - clock.t0:8.3f} {msg}")

    def sync_move(run_s, speed, forward):
        rate = 1e6 / max(1, speed) * (1 if forward else -1)
        remain = run_s
        while remain > 0:
            if af._motor_abort.is_set():
                break
            sl = min(0.015, remain)
            clock.sleep(sl)
            w.move_motor(rate * sl, clock.time())
            remain -= sl
    af.sync_move_fn = sync_move

    alive = [True]

    direct = bool(getattr(cls, "WANT_DIRECT_FOCUS", False))

    def camera():
        if direct:                                   # 每幀直送:60 次/秒、30 張新影像、短延遲、附拍攝時間戳
            per = max(1, round(DIRECT_HZ / UNIQUE_HZ))
            n_lat = max(1, round(LAT_DIRECT * UNIQUE_HZ))
            q = [(w.S(w.lens), clock.time())] * n_lat
            last_lens = [w.lens]
            while alive[0]:
                now = clock.time()
                if REALNOISE:
                    moving = abs(w.lens - last_lens[0]) > 1.0
                    last_lens[0] = w.lens
                    sd = 0.004 + (0.015 if moving else 0.0)
                    q.append((w.blurred(now) * (1 + nrng.gauss(0, sd)), now))
                else:
                    q.append((w.blurred(now) * (1 + nrng.gauss(0, w.noise)) + nrng.gauss(0, 0.05 * NOISE_MULT), now))
                sc, t_exp = q.pop(0)
                for r in range(per):              # 同一張影像重送(實機 cap.read() 讀到舊畫面)
                    af.tick_focus_direct(max(0.1, sc), t_exp + TCAP_LAG + r / DIRECT_HZ)
                    clock.sleep(1 / DIRECT_HZ)
            return
        q = [w.S(w.lens)] * LATENCY_FRAMES
        while alive[0]:
            q.append(w.blurred(clock.time()) * (1 + nrng.gauss(0, w.noise)) + nrng.gauss(0, 0.05 * NOISE_MULT))
            af.tick_focus(max(0.1, q.pop(0)))      # LATENCY_FRAMES 幀延遲
            clock.sleep(1 / FPS)
    cam = threading.Thread(target=camera, daemon=True)
    cam.start()
    clock.sleep(0.2)

    presses = []
    if AUTOTEST > 0:
        cyc = []
        t_prev = [clock.time()]

        def hook(c, sec, reason):
            dist = getattr(af, "_ladder_dist", None)
            st = math.exp(af._static[0][1]) if af._static else float("nan")
            cyc.append({"press": c + 1, "kind": (f"ladder{dist}" if LADDER and dist else
                                                 ("ladder-start" if LADDER else "autotest")),
                        "ratio0": round(st / w.peak_value(), 4), "start": round(st, 2), "ratio": round(w.ratio(), 3),
                        "sec": round(sec, 2), "moves": af._move_count, "peakA": round(w.A, 1), "reason": reason})
        af._cycle_end_hook = hook
        if LADDER:
            af.autotest_mode = "ladder"
        af.start(passes=1)

        def worker_at():
            last = -1
            while af.enabled:
                seq = af._frame_seq
                if seq != last:
                    last = seq
                    try:
                        af.update(af._last_raw_focus)
                    except Exception as e:
                        logbuf.append(f"[SIM] update failed: {e!r}")
                else:
                    clock.sleep(0.005)
        th = threading.Thread(target=worker_at, daemon=True)
        th.start()
        t_start = clock.time()
        while af.enabled and clock.time() - t_start < PRESS_TIMEOUT * max(AUTOTEST, 10 if LADDER else 1):
            clock.sleep(0.05)
        if af.enabled:
            af.stop()
        th.join(timeout=2)
        alive[0] = False
        out = {"algo": algo, "seed": seed, "presses": cyc}
        if capture:
            out["log"] = logbuf
        return out
    for p in range(3):
        if p > 0:
            kind = disturb[p - 1]
            a, b, sgn = dist_params[p - 1]
            if MULTIPEAK and kind != "same":
                off = _mp_offset(rng, w, habit, kind)
                w.end = None
                w.shift_lens((w.z0 + off) - w.lens)       # 手動轉到該情境的位置(控制器不知道)
                if ENDSTOP and kind in ("beyond", "second"):
                    e = w.lens
                    w.end = (e, 1e9) if e < w.z0 else (-1e9, e)
            elif kind == "defocus":
                if DEFOCUS_REL:
                    r = math.exp(math.log(0.002) + b * math.log(0.05 / 0.002))
                    w.shift_lens(sgn * w.w * ((1 / r) - 1) ** (1 / w.p))
                else:
                    w.shift_lens(sgn * (3000 + b * 15000))
            clock.sleep(0.2)
        r0 = w.ratio()
        logbuf.append(f"==== press {p + 1} start ratio={r0:.3f} kind={'start-' + start_kind if p == 0 else disturb[p - 1]}")
        af.start(passes=2 if p == 0 else 1)

        def worker():
            last = -1
            while af.enabled:
                seq = af._frame_seq
                if seq != last:
                    last = seq
                    try:
                        af.update(af._last_raw_focus)
                    except Exception as e:
                        logbuf.append(f"[SIM] update failed: {e!r}")
                else:
                    clock.sleep(0.005)
        th = threading.Thread(target=worker, daemon=True)
        th.start()
        t_start = clock.time()
        while af.enabled and clock.time() - t_start < PRESS_TIMEOUT:
            clock.sleep(0.05)
        if af.enabled:
            af.stop()
        th.join(timeout=2)
        clock.sleep(0.15)
        presses.append({
            "press": p + 1,
            "kind": "start-" + start_kind if p == 0 else disturb[p - 1],
            "ratio0": round(r0, 3),
            "ratio": round(w.ratio(), 3),
            "sec": round(af.elapsed_s(), 2),
            "moves": af._move_count,
            "peakA": round(w.A, 1),
            "reason": (getattr(af, "last_result", None) or {}).get("reason", ""),
        })
    alive[0] = False
    out = {"algo": algo, "seed": seed, "presses": presses}
    if capture:
        out["log"] = logbuf
    return out


def _unexpected_fail(presses):
    """near/mid/lobe/beyond/階梯 失敗,或已經對到過真峰(有記憶)之後的 second/same 失敗。"""
    had_true = False
    for p in presses:
        k = p["kind"].replace("start-", "")
        if p["ratio"] < 0.95 and (k in ("near", "mid", "lobe", "beyond", "far", "vfar", "defocus")
                                  or k.startswith("ladder") or (k in ("second", "other", "same") and had_true)):
            return True
        had_true |= p["ratio"] >= 0.95
    return False


def summarize(results, algos):
    rows = []
    for a in algos:
        ps = [p for r in results if r["algo"] == a for p in r["presses"]]
        if not ps:
            continue
        rs = [p["ratio"] for p in ps]
        ts = [p["sec"] for p in ps]
        rows.append((a, len(ps),
                     100 * sum(r >= 0.95 for r in rs) / len(rs),
                     100 * sum(r >= 0.80 for r in rs) / len(rs),
                     100 * sum(r < 0.5 for r in rs) / len(rs),
                     statistics.median(ts), sorted(ts)[int(0.9 * (len(ts) - 1))]))
    print(f"\n{'演算法':<8}{'次數':>5}{'≥95%峰':>9}{'≥80%峰':>9}{'<50%(失敗)':>12}{'耗時中位':>9}{'耗時P90':>9}")
    for a, n, s95, s80, s50, tm, t90 in rows:
        print(f"{a:<10}{n:>5}{s95:>9.1f}{s80:>9.1f}{s50:>12.1f}{tm:>9.1f}{t90:>9.1f}")
    kinds = sorted({p["kind"] for r in results for p in r["presses"]})
    print("\n依情境(≥95% 峰的比例 / 耗時中位 s):")
    print(f"{'情境':<14}" + "".join(f"{a:>16}" for a in algos))
    for k in kinds:
        line = f"{k:<14}"
        for a in algos:
            ps = [p for r in results if r["algo"] == a for p in r["presses"] if p["kind"] == k]
            if ps:
                line += f"{100 * sum(p['ratio'] >= 0.95 for p in ps) / len(ps):>9.0f}% {statistics.median(p['sec'] for p in ps):>5.1f}s"
            else:
                line += f"{'-':>16}"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", default=",".join(ALGOS))
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "_af_sim7_results"))
    ap.add_argument("--dump-worst", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--backlash-max", type=float, default=110.0)
    ap.add_argument("--realistic", action="store_true")
    ap.add_argument("--latency", type=float, default=0.3, help="影像延遲(秒)")
    ap.add_argument("--lat-direct", type=float, default=0.04, help="每幀直送時的延遲(秒)")
    ap.add_argument("--autotest", type=int, default=0, help="全自動測試:每個情境按一次,自動做 N 次")
    ap.add_argument("--defocus-rel", action="store_true", help="起點依銳利度比例設定(窄峰轉一點就很糊)")
    ap.add_argument("--multipeak", action="store_true", help="用 10/01 實測曲線(小山丘與次峰)")
    ap.add_argument("--unique-hz", type=float, default=30.0, help="每幀直送時每秒新影像張數(實測 29;60 = 不重複)")
    ap.add_argument("--ladder", action="store_true", help="1001 版遠近階梯測試(自動 --multipeak)")
    ap.add_argument("--low-contrast", action="store_true", help="真峰只有底的 1.5~2.5 倍")
    ap.add_argument("--hint", action="store_true", help="模擬前一天留下的舊記憶真峰(±30%)")
    ap.add_argument("--endstop", action="store_true", help="遠的起點剛好在 Z 軸盡頭(10/08 實測)")
    ap.add_argument("--realnoise", action="store_true", help="10/08 實測雜訊(靜止 0.4%、移動中 +1.5%)")
    ap.add_argument("--dump-fail", action="store_true", help="另存「不該失敗卻失敗」的情境完整 log")
    a = ap.parse_args()
    global NOISE_MULT, BL_MAX, REALISTIC, LATENCY_FRAMES, LAT_DIRECT, AUTOTEST, DEFOCUS_REL, MULTIPEAK
    global UNIQUE_HZ, LADDER, LOW_CONTRAST, HINT, ENDSTOP, REALNOISE
    LAT_DIRECT, AUTOTEST, DEFOCUS_REL, MULTIPEAK = a.lat_direct, a.autotest, a.defocus_rel, a.multipeak
    UNIQUE_HZ, LADDER, LOW_CONTRAST, HINT, ENDSTOP = a.unique_hz, a.ladder, a.low_contrast, a.hint, a.endstop
    REALNOISE = a.realnoise
    if LADDER:
        MULTIPEAK = True
        AUTOTEST = max(AUTOTEST, 1)
    if AUTOTEST > 0:
        os.environ["AF_AUTOTEST"] = str(AUTOTEST)
    NOISE_MULT, BL_MAX, REALISTIC = a.noise, a.backlash_max, a.realistic
    LATENCY_FRAMES = max(1, round(a.latency * FPS))
    print(f"雜訊倍率 {NOISE_MULT}  齒隙 40~{BL_MAX:.0f} step  延遲 {LATENCY_FRAMES / FPS:.1f}s  分數 {FPS:.0f}Hz  "
          f"{'0921 峰形' if REALISTIC else '峰寬 60~600'}  seed {a.seed0}~{a.seed0 + a.trials - 1}")
    algos = a.algos.split(",")
    jobs = [(al, a.seed0 + i, a.dump_worst > 0 or a.dump_fail) for al in algos for i in range(a.trials)]
    t0 = _rt.time()
    with mp.get_context("fork").Pool(a.procs) as pool:
        results = pool.map(run_trial, jobs, chunksize=1)
    os.makedirs(a.out, exist_ok=True)
    stamp = _rt.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(a.out, f"sim_{stamp}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({k: v for k, v in r.items() if k != "log"}, ensure_ascii=False) + "\n")
    for al in algos:
        print(f"  {al:<7} = {ALGOS.get(al, al)}")
    summarize(results, algos)
    if a.dump_worst:
        for al in algos:
            rs = sorted((r for r in results if r["algo"] == al),
                        key=lambda r: min(p["ratio"] for p in r["presses"]))[:a.dump_worst]
            for r in rs:
                lp = os.path.join(a.out, f"worst_{stamp}_{al}_seed{r['seed']}.log")
                with open(lp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(r["presses"], ensure_ascii=False) + "\n" + "\n".join(r["log"]))
    if a.dump_fail:
        n_bad = 0
        for r in results:
            if _unexpected_fail(r["presses"]):
                n_bad += 1
                lp = os.path.join(a.out, f"fail_{stamp}_{r['algo']}_seed{r['seed']}.log")
                with open(lp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(r["presses"], ensure_ascii=False) + "\n" + "\n".join(r["log"]))
        print(f"不該失敗卻失敗:{n_bad} 組(log 存在 {a.out}/fail_{stamp}_*)")
    print(f"\n{len(jobs)} 組 × 3 次對焦,實際耗時 {_rt.time() - t0:.0f}s;明細 {path}")


if __name__ == "__main__":
    main()
