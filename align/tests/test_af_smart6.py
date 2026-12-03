#!/usr/bin/env python3
"""1005 迴歸測試:af_sim6 --multipeak --hint(10/01、10/05 實測地形:小山丘、另一側次峰、底噪漂移;有舊記憶真峰)。

通過條件(每個 1005 版本,固定 20 組情境 × 3 次對焦):
  - 起點在 near / mid / lobe / beyond(與重按 same)的對焦 ≥90% 達 95% 峰;
  - 次峰那一側(second / other)只算第 2、3 次(已經有記憶真峰;第 1 次沒有記憶,停在次峰是預期的)≥70%。
另外印出 0925 hybridhz 在小山丘/外側起點的結果作對照(應該重現 10/01 的失敗)。約 3 分鐘。
"""

import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_sim6  # noqa: E402

af_sim6.MULTIPEAK = True
af_sim6.HINT = True          # 實機平常都有前幾次留下的記憶真峰
SEEDS = range(5000, 5020)
MAIN = {"near", "mid", "lobe", "beyond", "same"}


def _run(algo):
    with mp.get_context("fork").Pool(8) as pool:      # 行程太多時 5 倍速時鐘會被排程延遲放大,偶發假失敗
        res = pool.map(af_sim6.run_trial, [(algo, s, False) for s in SEEDS])
    return [p for r in res for p in r["presses"]]


def _rate(ps):
    return (sum(p["ratio"] >= 0.95 for p in ps) / len(ps)) if ps else 1.0


if __name__ == "__main__":
    for algo in ("hybridhz3f", "hybridhz3", "peakstop3f"):
        ps = _run(algo)
        main = [p for p in ps if p["kind"].replace("start-", "") in MAIN]
        sec = [p for p in ps if p["kind"] in ("second", "other")]
        r_main, r_sec = _rate(main), _rate(sec)
        assert r_main >= 0.90, f"{algo}:near/mid/lobe/beyond 只有 {r_main:.0%} 達 95% 峰"
        assert r_sec >= 0.70, f"{algo}:次峰(有記憶)只有 {r_sec:.0%} 達 95% 峰"
        print(f"  ok  {algo}:near/mid/lobe/beyond {r_main:.0%}({len(main)} 次);次峰(有記憶){r_sec:.0%}({len(sec)} 次)")
    ps = [p for p in _run("hybridhz") if p["kind"].replace("start-", "") in ("lobe", "beyond")]
    print(f"  對照 0925 hybridhz:小山丘/外側起點 {_rate(ps):.0%} 達 95% 峰({len(ps)} 次;10/01 實機這些情況都停在 3.1~3.7)")
    print("test_af_smart6: OK")
