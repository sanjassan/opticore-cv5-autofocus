#!/usr/bin/env python3
"""AF profile 基準測試輔助。

三種實機測試（銳利度門檻請用 AF_PROFILE=test → FOCUS_GOOD_MIN=5）:
  1. 從頭按「1. Start AF」到完成 → 看 workflow HUD「AF: X.Xs」
  2. 手動 Z 調到銳利度 ≈30 再按 AF
  3. 手動 Z 調到銳利度 ≈200 再按 AF

用法:
  AF_PROFILE=test python main.py          # 門檻 5 的測試 profile
  AF_PROFILE=fast python main.py          # 較快 profile
  AF_PROFILE=fast_brake python main.py    # 極短 SEEK 塊、早煞車

  python -m align.tests.benchmark_af_profiles --parse-logs   # 解析 _autofocus_logs
  python -m align.tests.benchmark_af_profiles --profiles   # 列出各 profile 參數
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from align.af import controller as afc


def list_profiles():
    names = ("normal", "aggressive", "test", "fast", "fast_brake")
    print("AF profiles (set AF_PROFILE=...):")
    for n in names:
        afc.apply_af_profile(n)
        print(f"\n  [{n}]")
        print(f"    FOCUS_GOOD_MIN={afc.FOCUS_GOOD_MIN}")
        print(f"    SEEK_LIVE_CHUNK={afc.SEEK_LIVE_CHUNK_UNITS}  SEEK_SWEEP={afc.SEEK_SWEEP_UNITS}")
        print(f"    LIVE_ZONE_FRAC={afc.LIVE_ZONE_FRAC}  SETTLE={afc.SETTLE_SECONDS}s")
    afc.apply_af_profile("normal")


def parse_logs(log_dir: str | None = None):
    log_dir = log_dir or os.path.join(_ROOT, "_autofocus_logs")
    paths = sorted(glob.glob(os.path.join(log_dir, "af_*.log")))
    if not paths:
        print(f"No logs in {log_dir}")
        return
    pat_elapsed = re.compile(r"elapsed_time=([\d.]+)s")
    pat_start = re.compile(r"start raw=([\d.]+)")
    pat_profile = re.compile(r"profile=(\w+)")
    print(f"Parsed {len(paths)} log(s) from {log_dir}\n")
    rows = []
    for p in paths[-10:]:
        text = open(p, encoding="utf-8", errors="replace").read()
        el = pat_elapsed.search(text)
        st = pat_start.search(text)
        pr = pat_profile.search(text)
        rows.append((
            os.path.basename(p),
            pr.group(1) if pr else "?",
            st.group(1) if st else "?",
            el.group(1) if el else "?",
        ))
    print(f"{'log':<28} {'profile':<12} {'start_raw':<10} {'elapsed_s'}")
    print("-" * 60)
    for r in rows:
        print(f"{r[0]:<28} {r[1]:<12} {r[2]:<10} {r[3]}")


def main():
    ap = argparse.ArgumentParser(description="AF profile benchmark helper")
    ap.add_argument("--profiles", action="store_true", help="List profile parameters")
    ap.add_argument("--parse-logs", action="store_true", help="Parse recent AF logs")
    ap.add_argument("--log-dir", default=None)
    args = ap.parse_args()
    if args.profiles:
        list_profiles()
    elif args.parse_logs:
        parse_logs(args.log_dir)
    else:
        ap.print_help()
        print("\n實機測試步驟見檔案頂部 docstring。")


if __name__ == "__main__":
    main()
