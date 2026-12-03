"""
v6 閉環對位 — 與 ./run_cv5.sh 完全相同（align.startup.bootstrap_workflow + main.py）。
保留此檔僅為舊文件/腳本路徑相容；新啟動請直接用 ./run_cv5.sh。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models_config as mc
import main

if __name__ == "__main__":
    missing = mc.ensure_paths_exist()
    if missing:
        print("⚠️ 本地模型缺失,請執行: python scripts/setup_local_models.py")
        for m in missing:
            print("  ", m)
    main.main()
