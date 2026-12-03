#!/usr/bin/env python3
"""1011 迴歸測試:af_sim7 --multipeak --hint --endstop --realnoise(10/01~10/08 實測地形 + Z 軸盡頭 + 實測雜訊)。

通過條件(固定 18 組情境 × 3 次對焦):
  - hybridhz4f / hybridhz4x / peakstop4f 全部情境 ≥95% 的對焦達 95% 峰;
  - 起點在盡頭(beyond / second)時,hybridhz4f 比 1005 的 hybridhz3f 快(中位數至少快 5 秒);
  - 再按一次(same)hybridhz4f 中位數 ≤ 3.5 秒。
約 3 分鐘。
"""

import multiprocessing as mp
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_sim7  # noqa: E402

af_sim7.MULTIPEAK = af_sim7.HINT = af_sim7.ENDSTOP = af_sim7.REALNOISE = True
SEEDS = range(7000, 7018)


def _run(algo):
    with mp.get_context("fork").Pool(8) as pool:
        res = pool.map(af_sim7.run_trial, [(algo, s, False) for s in SEEDS])
    return [p for r in res for p in r["presses"]]


def _med(ps, kinds):
    v = [p["sec"] for p in ps if p["kind"].replace("start-", "") in kinds]
    return statistics.median(v) if v else float("nan")


if __name__ == "__main__":
    base = _run("hybridhz3f")
    for algo in ("hybridhz4f", "hybridhz4x", "peakstop4f"):
        ps = _run(algo)
        ok = sum(p["ratio"] >= 0.95 for p in ps) / len(ps)
        assert ok >= 0.95, f"{algo}:只有 {ok:.0%} 達 95% 峰"
        print(f"  ok  {algo}:{ok:.0%} 達 95% 峰({len(ps)} 次);盡頭起點中位 {_med(ps, ('beyond', 'second')):.1f}s;"
              f"再按一次 {_med(ps, ('same',)):.1f}s")
        if algo == "hybridhz4f":
            t3, t4 = _med(base, ("beyond", "second")), _med(ps, ("beyond", "second"))
            assert t4 <= t3 - 5, f"盡頭起點沒有變快:hybridhz3f {t3:.1f}s vs hybridhz4f {t4:.1f}s"
            assert _med(ps, ("same",)) <= 3.5, "再按一次沒有變快"
            print(f"  ok  盡頭起點 hybridhz3f {t3:.1f}s → hybridhz4f {t4:.1f}s;再按一次 "
                  f"{_med(base, ('same',)):.1f}s → {_med(ps, ('same',)):.1f}s")
    print("test_af_smart7: OK")
