#!/usr/bin/env python3
"""0919 SmartAF/ModelAF 迴歸測試:用 af_sim 的假相機+假 Z 軸跑固定情境,每次對焦都要 ≥ 95% 峰。

涵蓋起點近/中/遠三種、以及重按時的「沒動 / 換晶粒 / 手動轉糊」。約 10 秒。
"""

import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_sim  # noqa: E402


def _check(algo, seeds):
    with mp.get_context("fork").Pool(min(12, len(seeds))) as pool:
        res = pool.map(af_sim.run_trial, [(algo, s, False) for s in seeds])
    bad = [(r["seed"], p) for r in res for p in r["presses"] if p["ratio"] < 0.95]
    assert not bad, f"{algo} 未達 95% 峰: {bad}"
    return sum(len(r["presses"]) for r in res)


def test_slope():
    n = _check("slope", range(2000, 2012))
    print(f"  ok  slope {n} 次對焦皆 ≥95% 峰")


def test_model():
    n = _check("model", range(2000, 2012))
    print(f"  ok  model {n} 次對焦皆 ≥95% 峰")


if __name__ == "__main__":
    test_slope()
    test_model()
    print("test_af_smart: OK")
