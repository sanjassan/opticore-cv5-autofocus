"""向後相容:請改用 align.af.controller。

0919:用環境變數 AF_ALGO 選對焦演算法(main.py / center_cal 的 daemon_af 都從這裡取)。
  legacy — align.af.controller 原本的狀態機(含 0919 warm start 相對門檻修正)
  slope  — align.af.smart.SmartAF:斜率 + 雜訊顯著性 + 拋物線擬合,無絕對分數門檻
  model  — align.af.smart.ModelAF:slope + 記住上一趟的峰
  0922(依 0921 實測重新設計,align/af/smart2.py):
  slope2   — slope 校正版:步距/行程/細掃依實測峰寬
  tailfit  — 峰形模型從尾巴估峰位置,直接跳過去
  liveseek — 連續邊走邊測,升後降一半就煞車
  0922 第二批(align/af/smart3.py,來回掃、最後看銳利度停,全程無銳利度門檻/無峰寬 step):
  pingpong  — 快→中→慢 三趟來回,最後達該趟最高銳利度的 98% 立刻停
  ppfast    — 同 pingpong,中速/慢速各快一倍
  pingpong2 — 快→慢 兩趟(模擬中較差,僅供對照)
  0924(align/af/smart4.py,依 0923 實機 log 設計;log 逐點全記錄 + 同名 .csv):
  hybrid    — 快速連續粗掃(366 µs)找峰 + 停下來量的靜止細掃;延遲/峰寬/方向自我學習
  hybrid550 — 同 hybrid,粗掃 550 µs
  0925(align/af/smart5.py,全自動測試 AF_AUTOTEST=N、速度保護、每幀直送):
  hybrid12 / hybridhz / hybridhz550 / peakstop / golden / segment(說明見 smart5.py 開頭)
  1005(align/af/smart6.py,依 10/01、10/05 實機 log:記憶模式、記憶只往上更新、peakstop 落點驗證):
  hybridhz3 / peakstop3 / golden3;hybridhz3f / peakstop3f 粗掃 280 µs
  1011(align/af/smart7.py,依 10/08 實機 log:Z 軸到底偵測、焦點附近直接細掃、peakstop 落點對記憶真峰):
  hybridhz4f(280 µs)/ hybridhz4x(220 µs,實驗)/ hybridhz4(366 µs)/ peakstop4f(280 µs)
行程上限:AF_TRAVEL_LIMIT(預設 15000 step,確認 Z 軸安全範圍後可放寬到 35000)
例:AF_ALGO=legacy ./run_cv5.sh
"""
import os as _os

from align.af.controller import *  # noqa: F401,F403
from align.af.controller import AutofocusController as LegacyAutofocusController  # noqa: F401

DEFAULT_AF_ALGO = "hybridhz4f"  # 本資料夾(1011_CV5_AF_ui)的預設;介面下拉選單可切換(記在 _ui_prefs.json)
AF_ALGO = _os.environ.get("AF_ALGO", DEFAULT_AF_ALGO).strip().lower()
if AF_ALGO == "slope":
    from align.af.smart import SmartAF as AutofocusController  # noqa: F811
elif AF_ALGO == "model":
    from align.af.smart import ModelAF as AutofocusController  # noqa: F811
elif AF_ALGO == "slope2":
    from align.af.smart2 import SmartAF2 as AutofocusController  # noqa: F811
elif AF_ALGO == "tailfit":
    from align.af.smart2 import TailFitAF as AutofocusController  # noqa: F811
elif AF_ALGO == "liveseek":
    from align.af.smart2 import LiveSeekAF as AutofocusController  # noqa: F811
elif AF_ALGO in ("hybrid12", "hybridhz", "hybridhz550", "peakstop", "golden", "segment"):
    from align.af import smart5 as _s5
    AutofocusController = {"hybrid12": _s5.AF5Base, "hybridhz": _s5.HybridHzAF,  # noqa: F811
                           "hybridhz550": _s5.HybridHz550AF, "peakstop": _s5.PeakStopAF,
                           "golden": _s5.GoldenAF, "segment": _s5.SegmentAF}[AF_ALGO]
elif AF_ALGO in ("hybridhz4f", "hybridhz4x", "hybridhz4", "peakstop4f"):
    from align.af import smart7 as _s7
    AutofocusController = {"hybridhz4f": _s7.HybridHz4FastAF, "hybridhz4x": _s7.HybridHz4XAF,  # noqa: F811
                           "hybridhz4": _s7.HybridHz4AF, "peakstop4f": _s7.PeakStop4FastAF}[AF_ALGO]
elif AF_ALGO in ("hybridhz3", "peakstop3", "golden3", "hybridhz3f", "peakstop3f"):
    from align.af import smart6 as _s6
    AutofocusController = {"hybridhz3": _s6.HybridHz3AF, "peakstop3": _s6.PeakStop3AF,  # noqa: F811
                           "golden3": _s6.Golden3AF, "hybridhz3f": _s6.HybridHz3FastAF,
                           "peakstop3f": _s6.PeakStop3FastAF}[AF_ALGO]
elif AF_ALGO == "hybrid":
    from align.af.smart4 import HybridAF as AutofocusController  # noqa: F811
elif AF_ALGO == "hybrid550":
    from align.af.smart4 import Hybrid550AF as AutofocusController  # noqa: F811
elif AF_ALGO == "pingpong":
    from align.af.smart3 import PingPongAF as AutofocusController  # noqa: F811
elif AF_ALGO == "ppfast":
    from align.af.smart3 import PingPongFastAF as AutofocusController  # noqa: F811
elif AF_ALGO == "pingpong2":
    from align.af.smart3 import PingPong2AF as AutofocusController  # noqa: F811
else:
    AF_ALGO = "legacy"
print(f"[AF] 對焦演算法 AF_ALGO={AF_ALGO}")

# 0925 UI:介面下拉選單可切換的演算法(名稱, 一句說明);1001 版排前面
ALGO_CHOICES = [
    ("hybridhz4f", "1011 主力:到底偵測 + 焦點附近直接細掃,280us"), ("hybridhz4x", "1011 同上,220us(實驗,更快)"),
    ("peakstop4f", "1011 peakstop 落點對記憶真峰,280us"), ("hybridhz4", "1011 同 hybridhz4f,366us(馬達保守)"),
    ("hybridhz3f", "1005 防假峰第二版,快掃 280us"), ("hybridhz3", "1005 防假峰第二版,快掃 366us"),
    ("peakstop3f", "1005 peakstop 修落點驗證,280us"), ("peakstop3", "1005 peakstop 修落點驗證,366us"),
    ("golden3", "1005 golden(不推薦,對照用)"),
    ("hybridhz", "每幀直送 + 快掃 + 靜止細掃"), ("peakstop", "邊跑邊找最高點就停"),
    ("hybridhz550", "同 hybridhz,快掃 550us"), ("golden", "黃金分割靜止搜尋"),
    ("segment", "全程分段取樣"), ("hybrid12", "0924 hybrid(預覽回呼 10 Hz)"),
    ("legacy", "原版狀態機"),
]


def controller_class(name):
    """依名稱取得對焦控制器類別(給介面切換用)。"""
    from align.af import smart5 as _s5
    from align.af import smart6 as _s6
    from align.af import smart7 as _s7
    table = {"hybridhz4f": _s7.HybridHz4FastAF, "hybridhz4x": _s7.HybridHz4XAF, "hybridhz4": _s7.HybridHz4AF,
             "peakstop4f": _s7.PeakStop4FastAF,"hybridhz3": _s6.HybridHz3AF, "peakstop3": _s6.PeakStop3AF, "golden3": _s6.Golden3AF,
             "hybridhz3f": _s6.HybridHz3FastAF, "peakstop3f": _s6.PeakStop3FastAF,
             "hybrid12": _s5.AF5Base, "hybridhz": _s5.HybridHzAF, "hybridhz550": _s5.HybridHz550AF,
             "peakstop": _s5.PeakStopAF, "golden": _s5.GoldenAF, "segment": _s5.SegmentAF,
             "legacy": LegacyAutofocusController}
    return table.get(name, LegacyAutofocusController)
