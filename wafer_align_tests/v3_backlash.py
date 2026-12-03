"""
變體 3 ─ 背隙實測 / 覆寫
═══════════════════════════
這版開起來：軸交換已打勾。介面上用「量背隙 X / 量背隙 Y」按鈕與背隙輸入框。
測什麼：每顆馬達真實齒隙（正反轉的遲鈍）。
怎麼測：
  ① 連相機+馬達，把畫面對到有花樣的 die（量背隙要看得到位移）。
  ② 按「量背隙 X」「量背隙 Y」→ 程式自動來回轉，量完把步數填進輸入框。
  ③ 按「✔ 套用設定」，再按「🔁 重複性測試」看偏移是否變小。
  也可手動在背隙 X/Y 輸入框試不同值，套用→重複性測試，掃出最小偏移。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

wa.SETTINGS.update(axis_swap=True, variant="v3 Backlash Measure")

if __name__ == "__main__":
    wa.launch_in_cv4()
