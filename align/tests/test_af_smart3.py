#!/usr/bin/env python3
"""0922 第二批 PingPong 迴歸測試:用 af_sim3(0921 實測峰形)跑固定情境:≥90% 的對焦達 95% 峰、且沒有任何一次低於 80%。約 1 分鐘。"""

import multiprocessing as mp
import os
import sys

os.environ.setdefault("AF_TRAVEL_LIMIT", "35000")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_sim3 as af_sim2  # noqa: E402

af_sim2.REALISTIC = True


def _check(algo, seeds):
    with mp.get_context("fork").Pool(min(15, len(seeds))) as pool:
        res = pool.map(af_sim2.run_trial, [(algo, s, False) for s in seeds])
    ps = [p for r in res for p in r["presses"]]
    ok95 = sum(p["ratio"] >= 0.95 for p in ps) / len(ps)
    worst = min(p["ratio"] for p in ps)
    # 模擬含多執行緒計時,每次跑有 1~2% 浮動 → 以比例判定
    assert ok95 >= 0.90 and worst >= 0.80, f"{algo} ≥95% 峰僅 {ok95:.0%},最差 {worst:.2f}"
    print(f"  ok  {algo} {len(ps)} 次對焦:{ok95:.0%} ≥95% 峰,最差 {worst:.2f}")


if __name__ == "__main__":
    for algo in ("pingpong", "ppfast"):
        _check(algo, range(3000, 3015))
    print("test_af_smart3: OK")
