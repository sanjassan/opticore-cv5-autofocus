"""
變體 4 ─ 收尾(seating)方向
═══════════════════════════
這版開起來：軸交換已打勾。介面上用「收尾邊」下拉（+ / -）。
測什麼：move_to 定位時該從哪一邊把齒輪壓緊，重複定位才一致。
怎麼測：對到 L4 →「🔁 重複性測試」記下抖動 σ → 把「收尾邊」改成 - →
        「✔ 套用設定」→ 再測一次。抖動 σ 較小的那邊就是正確壓緊邊。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

wa.SETTINGS.update(axis_swap=True, variant="v4 Seat Side")

if __name__ == "__main__":
    wa.launch_in_cv4()
