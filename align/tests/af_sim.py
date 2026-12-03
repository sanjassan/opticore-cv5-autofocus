#!/usr/bin/env python3
"""自動對焦離線模擬器:不接硬體,比較各版對焦演算法。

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
sys.path.insert(0, ROOT)
LEGACY_PATH = os.path.expanduser("~/下載/CV5/align/af/controller.py")  # 0918 實際在跑的版本
SPEEDUP = 5.0
FPS = 50.0
PRESS_TIMEOUT = 75.0
NOISE_MULT = 1.0     # --noise:雜訊倍率(壓力測試)
BL_MAX = 110.0       # --backlash-max:齒隙上限(step)

ALGOS = {
    "legacy": "CV5 原版(0918 測試用的)",
    "warm":   "0919 warmstart:相對門檻",
    "slope":  "0919 slope:斜率+雜訊顯著性+拋物線擬合",
    "model":  "0919 model:slope + 記住上次峰(位置/峰寬)",
}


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
        self.A = math.exp(rng.uniform(math.log(150), math.log(2000)))
        self.s1 = 60 * rng.uniform(0.7, 1.4)      # 核心峰寬
        self.s2 = 300 * rng.uniform(0.7, 1.4)     # 長尾巴
        self.s3 = 1500.0                          # 極遠處仍有微弱梯度
        self.base = rng.uniform(2, 6)
        self.B = rng.uniform(40, BL_MAX)          # 齒隙
        self.noise = 0.03 * NOISE_MULT
        self.z0 = 0.0                             # 峰的鏡頭位置
        self.motor = 0.0
        self.lens = 0.0
        self.lock = threading.Lock()

    def S(self, z):
        d = z - self.z0
        core = 0.5 * math.exp(-d * d / (2 * self.s1 ** 2)) + 0.5 * math.exp(-d * d / (2 * self.s2 ** 2))
        return self.base + self.A * (core + 0.004 * math.exp(-d * d / (2 * self.s3 ** 2)))

    def ratio(self):
        return self.S(self.lens) / self.S(self.z0)

    def move_motor(self, dz):
        with self.lock:
            self.motor += dz
            h = self.B / 2
            if self.motor - self.lens > h:
                self.lens = self.motor - h
            elif self.motor - self.lens < -h:
                self.lens = self.motor + h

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
    import align.af.smart as smart
    smart.time = clock
    return {"slope": smart.SmartAF, "model": smart.ModelAF}[name]


def run_trial(args):
    algo, seed, capture = args
    sys.stdout = open(os.devnull, "w")       # 控制器會 print,模擬時關掉
    rng = random.Random(seed)
    nrng = random.Random(seed * 7919 + 1)
    clock = ScaledTime(SPEEDUP)
    cls = load_algo(algo, clock)
    w = World(rng)
    start_kind = ["near", "flank", "far"][seed % 3]
    mag = {"near": (0, 50), "flank": (100, 400), "far": (600, 2500)}[start_kind]
    w.shift_lens(rng.choice([-1, 1]) * rng.uniform(*mag))
    disturb = [rng.choice(["same", "newdie", "defocus"]) for _ in range(2)]
    dist_params = [(rng.uniform(-1, 1), rng.uniform(0, 1), rng.choice([-1, 1])) for _ in range(2)]

    af = cls(motor_ctrl=None)
    af.mc = FakeMC()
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
            w.move_motor(rate * sl)
            remain -= sl
    af.sync_move_fn = sync_move

    alive = [True]

    def camera():
        prev = w.S(w.lens)
        while alive[0]:
            cur = w.S(w.lens) * (1 + nrng.gauss(0, w.noise)) + nrng.gauss(0, 1.0 * NOISE_MULT)
            af.tick_focus(max(0.1, prev))      # 1 幀延遲
            prev = cur
            clock.sleep(1 / FPS)
    cam = threading.Thread(target=camera, daemon=True)
    cam.start()
    clock.sleep(0.2)

    presses = []
    for p in range(3):
        if p > 0:
            kind = disturb[p - 1]
            a, b, sgn = dist_params[p - 1]
            if kind == "same":
                w.z0 += 15 * a
            elif kind == "newdie":
                w.z0 += sgn * (30 + 170 * b)
                w.A *= math.exp(a * math.log(2))
            else:
                w.shift_lens(sgn * (150 + 1050 * b))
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
        })
    alive[0] = False
    out = {"algo": algo, "seed": seed, "presses": presses}
    if capture:
        out["log"] = logbuf
    return out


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
    ap.add_argument("--trials", type=int, default=48)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "_af_sim_results"))
    ap.add_argument("--dump-worst", type=int, default=0)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--backlash-max", type=float, default=110.0)
    a = ap.parse_args()
    global NOISE_MULT, BL_MAX
    NOISE_MULT, BL_MAX = a.noise, a.backlash_max
    print(f"雜訊倍率 {NOISE_MULT}  齒隙 40~{BL_MAX:.0f} step  seed {a.seed0}~{a.seed0 + a.trials - 1}")
    algos = a.algos.split(",")
    jobs = [(al, a.seed0 + i, a.dump_worst > 0) for al in algos for i in range(a.trials)]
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
    print(f"\n{len(jobs)} 組 × 3 次對焦,實際耗時 {_rt.time() - t0:.0f}s;明細 {path}")


if __name__ == "__main__":
    main()
