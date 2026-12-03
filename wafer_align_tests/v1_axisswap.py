"""
變體 1 ─ 軸交換（最優先測試）
═══════════════════════════════
這版開起來：X(左右)→V4、Y(前後)→V5 已先打勾。
介面右側「②-2 測試設定」可隨時再調，不用改檔、不用打指令。

測什麼：方向盤 ↑↓←→ 點動時，畫面 die 是否「往右就真的往右、往上就真的往上」。
怎麼測：連相機→連馬達→（必要時用 V1/V2/V3 對焦）→ 點動看方向 →
        對到 L4 按「🔁 重複性測試」看偏移。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

wa.SETTINGS.update(axis_swap=True, variant="v1 Axis Swap")

if __name__ == "__main__":
    wa.launch_in_cv4()
