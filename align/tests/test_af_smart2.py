#!/usr/bin/env python3
"""0922 SmartAF2 迴歸測試:用 af_sim2(0921 實測峰形)跑固定情境,每次對焦都要 ≥ 95% 峰。約 1 分鐘。"""

import multiprocessing as mp
import os
import sys

os.environ.setdefault("AF_TRAVEL_LIMIT", "35000")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_sim2  # noqa: E402

af_sim2.REALISTIC = True


def _check(algo, seeds):
    with mp.get_context("fork").Pool(min(15, len(seeds))) as pool:
        res = pool.map(af_sim2.run_trial, [(algo, s, False) for s in seeds])
    bad = [(r["seed"], p) for r in res for p in r["presses"] if p["ratio"] < 0.95]
    assert not bad, f"{algo} 未達 95% 峰: {bad}"
    print(f"  ok  {algo} {sum(len(r['presses']) for r in res)} 次對焦皆 ≥95% 峰")


if __name__ == "__main__":
    for algo in ("slope2", "tailfit", "liveseek"):
        _check(algo, range(3000, 3015))
    print("test_af_smart2: OK")
