"""
變體 2 ─ 方向正負號
═══════════════════════
這版開起來：軸交換已打勾。介面上多用「X 方向反轉 / Y 方向反轉」兩個勾選。
測什麼：哪一軸旋轉方向是反的（送 + 卻往 - 跑）。
怎麼測：連相機+馬達後，依序試：兩個都不勾 → 只勾 X → 只勾 Y → 兩個都勾，
        每改一次按「✔ 套用設定」，再點動 ←→↑↓ 看方向對不對。
        方向全對的那組就是答案。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

wa.SETTINGS.update(axis_swap=True, variant="v2 Direction Sign")

if __name__ == "__main__":
    wa.launch_in_cv4()
