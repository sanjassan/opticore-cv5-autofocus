#!/usr/bin/env python3
"""把 _autofocus_logs/ 裡的對焦紀錄整理成一張表(每一次按對焦一行)。

用法:
  python align/tests/af_log_summary.py                     # 本資料夾 _autofocus_logs/ 全部
  python align/tests/af_log_summary.py 20260925             # 只看檔名含這個日期的
  python align/tests/af_log_summary.py 20260925 ../0922_CV5_AF_ppfast/_autofocus_logs

欄位:時間(全自動測試的每一次加 #n)、演算法、結果、起點、終點、本次靜止最高、終點/最高、終點/真峰、耗時、粗掃趟數、延遲。
「本次靜止最高」與「終點/最高」只有 0924 hybrid 以後的 log 才有;更早的版本只列 DONE 行的資訊。
1001:「終點/真峰」= 終點 ÷ 記憶真峰(smart6 才有)。0925 以前的 log 用「本次最高」當基準,
停在小山丘時也是 100%,所以要看終點分數本身(真峰約 1650~1700)。suspect peak = 1001 判斷為疑似假峰。
"""
import glob
import os
import re
import sys

here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
key = sys.argv[1] if len(sys.argv) > 1 else ""
folder = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "_autofocus_logs")

rows = []
at_lines = []
for f in sorted(glob.glob(os.path.join(folder, "af_2*.log"))):
    if key and key not in os.path.basename(f):
        continue
    txt = open(f, encoding="utf-8", errors="replace").read()
    algo = (re.search(r"algo=(\w+)", txt) or [None, "legacy"])[1]
    start = re.search(r"start raw=([\d.]+)", txt)
    results = re.findall(r"\[HY\]\[RESULT\] (.*?)\|起點 ([\d.]+) → 終點 ([\d.]+)\(本次靜止最高 ([\d.]+),(\d+)%"
                         r"(?:;記憶真峰 [\d.]+,終點為其 (\d+)%)?\)\|([\d.]+) 秒", txt)
    done = re.search(r"DONE \((.*?)\) best_score=([\d.]+)", txt)
    el = re.search(r"elapsed_time=([\d.]+)s", txt)
    sweeps = len(re.findall(r"\[HY\]\[SWEEP\] #\d+ 停止", txt))
    lat = re.findall(r"延遲:.*?→ ([\d.]+)s", txt)
    stopped = "Stopped by user" in txt
    for line in re.findall(r"\[HY\]\[AT\] (耗時 中位.*)", txt):
        at_lines.append(f"{os.path.basename(f)[3:18]}  {algo}:{line}")
    for line in re.findall(r"\[HY\]\[LADDER\] ((?:最糊仍成功|轉糊後沒有).*)", txt):
        at_lines.append(f"{os.path.basename(f)[3:18]}  {algo} 遠近階梯:{line}")
    if results:
        lats = lat + [""] * len(results)
        for k, (rs, st, en, top, pct, pmem, sec) in enumerate(results):
            tag = os.path.basename(f)[3:18] + (f" #{k + 1}" if len(results) > 1 else "")
            rows.append((tag, algo, rs, st, en, top, pct + "%", (pmem + "%") if pmem else "", sec,
                         str(sweeps or ""), lats[k]))
        continue
    if done:
        r = (done.group(1), start.group(1) if start else "?", done.group(2), "", "", "", el.group(1) if el else "?")
    else:
        r = ("手動停止" if stopped else "?", start.group(1) if start else "?", "", "", "", "", el.group(1) if el else "")
    rows.append((os.path.basename(f)[3:18], algo) + r + (str(sweeps or ""), lat[-1] if lat else ""))

hdr = ("時間", "演算法", "結果", "起點", "終點", "靜止最高", "終點/最高", "終點/真峰", "秒", "粗掃趟", "延遲")
w = [16, 10, 24, 8, 9, 9, 9, 9, 6, 6, 6]
print("  ".join(h.ljust(n) for h, n in zip(hdr, w)))
for r in rows:
    print("  ".join(str(c).ljust(n) for c, n in zip(r, w)))
print(f"\n共 {len(rows)} 筆({folder})")
if at_lines:
    print("\n全自動測試 / 遠近階梯總結:")
    for line in at_lines:
        print("  " + line)
