"""
變體 5 ─ 相機閉環自動置中（v1~v4 都救不了時的解法）
═══════════════════════════════════════════════════════
這版開起來：軸交換 + 相機閉環 都先打勾。
測什麼：走到位後用相機 template match 量殘差、自動迭代修正，把 die 拉回畫面中央——
        不管晶圓多歪、背隙多大都能對準（用既有 template matching，免 v8 模型）。
怎麼測：
  ① 連相機+馬達，先按「🔍 持續比對」確認三個 die 模板分數正常（有載入模板）。
  ② 跑①②③記錄流程或「🔁 重複性測試」，看下方 log 每步是否把偏移收進 3px。
判讀：閉環後偏移穩定 < 3px → 這就是出貨用導航方式。
注意：閉環每步多花幾秒（會送小探針估比例再修正），精度換速度。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

wa.SETTINGS.update(axis_swap=True, closed_loop=True, variant="v5 Camera Closed-Loop")

if __name__ == "__main__":
    wa.launch_in_cv4()
