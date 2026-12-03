"""
autofocus_controller.py
───────────────────────
閉迴路視覺伺服控制器 (Closed-loop Visual Servoing)

架構：
  ┌─────────────────────────────────────────────────┐
  │  AutofocusController                            │
  │                                                 │
  │  State Machine                                  │
  │    IDLE → COARSE_SEARCH → FINE_TUNE → DONE      │
  │                                                 │
  │  呼叫 motor_api_V4.MegaMotorController            │
  │    H2 = 大旋鈕 (粗調 Z 軸)                       │
  │    V1 = 小旋鈕 (微調 Z 軸)                       │
  └─────────────────────────────────────────────────┘

在 Jetson Orin 上：
  mc = MegaMotorController("/dev/ttyACM0")
  mc.connect()
  controller = AutofocusController(mc)
  controller.update(focus_score)  ← 每幀呼叫一次
"""

import time
import threading
import os
import datetime

# ── 每輪自動對焦執行紀錄 (per-run log) ───────────────────────────────────────
# 每次按下「Start autofocus」都會在這個資料夾開一個新的 .log，記錄整輪每一幀的
# 分數、狀態轉換、馬達指令(含是否真的送出 / 例外)，方便事後查最後一次到底發生什麼事。
# 規則：寫在專案內的永久資料夾，不要用 /tmp(使用者看不到、當機會被清掉)。
AF_LOG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "_autofocus_logs")

# v6_detection 相容(v1 本體無 profile 切換; aggressive 僅略調現有常數)
_AF_PROFILE = os.environ.get("AF_PROFILE", "normal").strip().lower()


def apply_af_profile(name=None):
    """切換 AF 參數組。環境變數 AF_PROFILE=fast|test|aggressive|normal"""
    global _AF_PROFILE
    global SETTLE_SECONDS, EVAL_FRAMES, COARSE_SPEED, FINE_MIN_RUN_SECONDS
    global FOCUS_GOOD_MIN, SEEK_SWEEP_UNITS, SEEK_LIVE_CHUNK_UNITS, SEEK_MAX_SPAN
    global SEEK_PEAK_MIN, LIVE_ZONE_FRAC, CLIMB_DROP_CONFIRM, CLIMB_DROP_FRAC
    global CLIMB_MIN_USABLE, CLIMB_ZERO_SLOPE_STOP, CLIMB_ZERO_SLOPE_FRAC
    global COARSE_SPEED_ULTRA, SEEK_CHUNK_BOOST_FRAC, SEEK_CHUNK_SHRINK_FRAC
    # 還原 normal 預設
    SETTLE_SECONDS = 0.05
    EVAL_FRAMES = 2
    COARSE_SPEED = 2200
    FINE_MIN_RUN_SECONDS = 0.04
    FOCUS_GOOD_MIN = 120.0
    SEEK_SWEEP_UNITS = 75
    SEEK_LIVE_CHUNK_UNITS = 18
    SEEK_MAX_SPAN = 120
    SEEK_PEAK_MIN = 40.0
    LIVE_ZONE_FRAC = 0.88
    CLIMB_DROP_CONFIRM = 2
    CLIMB_DROP_FRAC = 0.15
    CLIMB_MIN_USABLE = 25.0
    CLIMB_ZERO_SLOPE_STOP = True
    CLIMB_ZERO_SLOPE_FRAC = 0.92
    COARSE_SPEED_ULTRA = 550
    SEEK_CHUNK_BOOST_FRAC = 0.35
    SEEK_CHUNK_SHRINK_FRAC = 0.75
    _AF_PROFILE = (name or _AF_PROFILE or "normal").strip().lower()
    if _AF_PROFILE == "aggressive":
        SETTLE_SECONDS = 0.045
        EVAL_FRAMES = 1
        COARSE_SPEED = 1800
        FINE_MIN_RUN_SECONDS = 0.035
    elif _AF_PROFILE == "test":
        # 測試用:焦區門檻極低(使用者要求先調到 5)
        FOCUS_GOOD_MIN = 5.0
        SEEK_PEAK_MIN = 3.0
        CLIMB_MIN_USABLE = 4.0
        LIVE_ZONE_FRAC = 0.80
    elif _AF_PROFILE == "fast":
        # 較快:短 SEEK 塊 + 較早煞車 + 較少 CLIMB 確認
        FOCUS_GOOD_MIN = 80.0
        SEEK_LIVE_CHUNK_UNITS = 12
        SEEK_SWEEP_UNITS = 60
        SEEK_MAX_SPAN = 90
        LIVE_ZONE_FRAC = 0.82
        CLIMB_DROP_CONFIRM = 1
        CLIMB_DROP_FRAC = 0.12
        SETTLE_SECONDS = 0.04
        EVAL_FRAMES = 1
    elif _AF_PROFILE == "fast_brake":
        # 強調即時煞車:極短 live 塊(約 0.5s/塊)
        SEEK_LIVE_CHUNK_UNITS = 8
        SEEK_SWEEP_UNITS = 64
        LIVE_ZONE_FRAC = 0.75
        CLIMB_ZERO_SLOPE_STOP = True
        CLIMB_ZERO_SLOPE_FRAC = 0.90
    elif _AF_PROFILE == "tracking":
        # 畫面移動時長開對焦:較快反應、較小 settle、較保守煞車
        FOCUS_GOOD_MIN = 80.0
        SETTLE_SECONDS = 0.03
        EVAL_FRAMES = 1
        SEEK_LIVE_CHUNK_UNITS = 10
        LIVE_ZONE_FRAC = 0.90
        CLIMB_DROP_CONFIRM = 1
        COARSE_SPEED_ULTRA = 500
    return _AF_PROFILE


# ── 馬達設定 ─────────────────────────────────────────────────────────────────
# 經手動量測與確認：
# FH 是粗調 Z 軸 (V3)，步進馬達規格為 42，實測轉一圈需 820 步
# JL 是細部微調 Z 軸 (V2)，步進馬達規格為 42，實測轉一圈需 3200 步
COARSE_AXIS = "V3"
FINE_AXIS   = "V2"

# ── 步伐/速度(這幾個就是「轉向距離太多會錯過峰值」的調整鈕)───────────────
#   每次 coarse 移動的實際行程 ≈ MIN_RUN_SECONDS 秒(被下限夾住)× 轉速。
#   速度 delay_us 越大 → 越慢 → 同樣時間走得越少 → 步伐越小越不會衝過頭。
#   想再更小就把 COARSE_STEPS / MIN_RUN_SECONDS 調小,或把 COARSE_SPEED 調大(更慢更穩)。
COARSE_SPEED  = 2200    # delay_us(原 1800)。調慢一點:更穩、同樣時間走的距離更短 → 較不會錯過最清晰點
# ★★ 關鍵修正:FINE 必須比 COARSE「走得更短」才叫微調。
#   每次馬達移動的實際行程 = run_s(被 MIN_RUN_SECONDS=0.15 夾住的秒數)× 脈衝率,
#   而脈衝率 ∝ 1/delay_us。原本 FINE_SPEED=1200 < COARSE_SPEED=2200,代表 fine 脈衝「更快」,
#   在同樣被夾住的 0.15 秒裡反而走得「更遠」(約 2200/1200 ≈ 1.8 倍 coarse 步距)!
#   → 所謂「微調」其實比粗調還粗,每動一步就衝過薄薄的景深,分數才會在 1215/461/884 之間亂跳(aliasing)。
#   修正:把 FINE_SPEED 調「慢」(delay_us 變大)到比 coarse 慢,fine 步距 ≈ 2200/6000 ≈ 0.37× coarse,
#   真正比粗調細;若還是過衝就把這個數字再調更大(更慢更短)。
FINE_SPEED    = 9000
FINE_STEPS    = 1
FINE_MIN_RUN_SECONDS = 0.04   # 微調 SyncZ 單步最短運轉(比 coarse 0.12s 短)
FINE_MAX_UNITS = 2           # 微調/bracket 單次最多 2 個邏輯步
BRACKET_MAX_CHUNK = 2         # bracket 回最佳點每次最多 2 步(避免一次 16 步過衝)
COARSE_STEPS  = 3       # coarse 單位步伐基準(SyncZ: V2+V3 同步)

# 連續 N 次分數不再提升，視為收斂
CONVERGENCE_COUNT = 6

# 粗調時的分數記錄點
# 這是「安全上限」,不是預期停點:正常會在過峰後連續下坡 COARSE_DROP_COUNT 次就提早停。
# 實測對焦點可能離起點很遠(分數要從 10 爬到 700+),30 太小會在還在爬坡時就被迫停,
# 導致根本沒到峰值、微調也跟著亂跳。放大到 150,讓它一路爬到真的退步為止。
COARSE_SCAN_STEPS = 150  # 整個行程最多掃幾個位置(任一方向);過峰自動提早停

# 依 test_motor.py 的模式，用「連續轉動」控制更穩：
# 把 UI/AF 的 steps 轉成時間長度（秒）。
STEP_TIME = 0.05          # 每 step 對應的轉動時間
MIN_RUN_SECONDS = 0.12    # 最短轉動秒數(2 秒對焦目標)

# 方向探測:在起點先往正向探一步,若分數比起點掉超過這個門檻,代表清晰點在反向 → 翻轉搜尋方向
# (用 3 幀中位數比較,不是 EMA,所以門檻可以設小一點、更靈敏)
COARSE_PROBE_EPS = 6.0

# Forward-only: scale run duration (Orin / mechanism tuning). Reverse keeps 100%.
FORWARD_MOVE_SCALE = 0.8

# Latency: compare motor end time vs first raw focus-score change (Jetson pipeline delay).
LATENCY_SCORE_DELTA = 12.0   # |focus_now - ref| >= this => "image responded"
LOG_LATENCY = True

# ── 收斂/防抖設定（解決「肉眼已清楚但馬達一直動」）──────────────────────────
SMOOTH_ALPHA = 0.25       # 分數 EMA 平滑係數（0~1，越小越平滑）
IMPROVE_EPS = 15.0        # 視為「有改善」的最小分數提升（依鏡頭/光源可調）
PLATEAU_EPS = 10.0        # 分數在此範圍內視為平台期（不再追）
STABLE_COUNT = 12         # 連續 N 幀都在平台期，直接停止
SETTLE_SECONDS = 0.05     # 馬達停後等影像穩定(縮短以加速;高 fps 相機足夠)
MAX_FINE_ITER = 20
MAX_AF_SECONDS = 60.0     # 安全上限(非目標);失焦 hunt 可能需要較長時間
TARGET_AF_SECONDS = 2.0     # 僅供 log 參考,不截斷對焦

# Score evaluation: after settle, take N frames and use median to avoid noise spikes.
# Smaller -> faster fine sweep; increase if scores are too noisy.
EVAL_FRAMES = 2

# Fine stage: local sweep around the best coarse position to avoid overshoot.
# Total sweep range = +/- (FINE_SWEEP_RANGE_STEPS * FINE_STEPS)
# ★ 原本 ±12 → 來回掃 24 個點、約 30 秒,大半時間都嚴重失焦(就是使用者看到的「對到焦又失焦、一直晃」)。
#   粗調 + 拋物線其實已經很準(本次 log 粗調峰值 1194,微調 offset 0 = 1215),
#   微調只需在峰值附近「前後輕點」確認,不需要大範圍重掃 → 收成 ±3,再配合下方 early-stop 提早收。
FINE_SWEEP_RANGE_STEPS = 2   # 峰值確認: 0 → ±1 → ±2(SyncZ)。CLIMB 已小步落在真峰 ±1~2 內,基礎掃 ±2 即足;若最佳落在邊界會自動延伸
# ★ 早停在 ±1 太激進:單幀雜訊(分數可在 262~328 間跳 ±10%)讓某一側偶然偏低,
#   就誤判「峰值在內側」提早收,落在比真峰低 10~30% 的點(第一/三次只到 310/219)。
#   成功的第二/四次正是「掃滿 ±3」才在 offset 2~3 找到更高點。→ 預設關閉早停,固定掃滿。
FINE_EARLY_STOP = False      # True 才啟用 ±k 兩側皆輸即收;False=一律掃滿 FINE_SWEEP_RANGE_STEPS
# ★峰值附近單幀雜訊大(同點可在 256↔328 飄 ±10%)。每個 offset 只取單一樣本互比 → 挑錯點、最終值偏低。
#   對策:每個 offset 連取多幀取「中位數」當該點穩定分數;若最佳點落在掃描邊界,自動往該側延伸(峰可能在更外側)。
FINE_FRAMES_PER_OFFSET = 3   # 每個微調 offset 連續取樣幀數(取中位數壓雜訊;3 較 4 省時又仍穩)
FINE_MAX_RANGE_STEPS = 6     # 邊界命中時 FINE 範圍可延伸到的硬上限(防無限外擴)

# If True: run fine stage after coarse rewind.
# If False: stop immediately at the best coarse position (recommended when latency/noise is high).
# 開啟:粗調找到峰值區後,再用 FINE_AXIS(V2 細調鈕)前後掃描微調,維持在最高銳利度點
# (對應使用者要的「回到峰值前後調整、維持在最高點」)。
ENABLE_FINE_TUNE = True

# Second-pass calibration:
# After returning to the best coarse position, do a small local probe (up/down),
# pick the best, return to it, then stop.
ENABLE_SECOND_PASS = False
SECOND_PASS_RANGE_STEPS = 1      # offsets: 0, +1, -1 (tiny local calibration)
SECOND_PASS_STEP_UNITS = 1       # keep motion subtle
SECOND_PASS_SPEED = 1600         # slower = more stable on mechanics
SECOND_PASS_APPLY_FORWARD_SCALE = False  # keep symmetric distance

# 粗調:雙向各探 COARSE_PROBE_UNITS 步(SyncZ 同步 V2+V3),再沿較清晰方向爬山
COARSE_PROBE_UNITS = 4      # 探測步距(邏輯單位);過大會衝過峰值
PEAK_DROP_FRAC = 0.12       # 比最佳低 12% 視為過峰
PEAK_STOP_RATIO = 0.97      # 達 peak 的 97% 即停止再往前

# 失焦搜尋(HUNT): 分數極低(個位數)時,PEAK_STOP_RATIO 會誤判「已對焦」→ 必須指數搜尋
FOCUS_GOOD_MIN = 120.0        # 低於此 = 雜訊區,啟動 HUNT
# 完成條件只看「峰值」(雙側變差 / 過峰下坡),不用固定分數門檻(如 650)
FOCUS_NOISE_EPS = 20.0        # 探測三點落差 < 此值 = 完全失訊
# 指數步距序列: 2 → 4 → 16 → 64 → 256 (2^1, 2^2, 2^4, 2^6, 2^8)
HUNT_STEP_SEQUENCE = (2, 4, 16, 64, 256)
HUNT_MAX_MOVES = 48
HUNT_SCORE_MULT = 2.0
HUNT_IMPROVE_EPS = 30.0
COARSE_SPEED_FAST = 900       # 低銳利度/SEEK 粗掃: 脈衝更快(深模糊時縮短 SEEK 時間)
COARSE_SPEED_ULTRA = 550      # 極低銳利度(個位數~數十): 最快粗掃
AF_BOOT_SPEED_FRAC = 2 / 3    # 起始粗搜(probe/SEEK)馬達再快 50%(delay_us×此值)
COARSE_SPEED_SLOW = 2600      # 高銳利度: 脈衝慢、步距小
SEEK_CHUNK_BOOST_FRAC = 0.35  # score < FOCUS_GOOD_MIN×此值 → SEEK 塊加大(可快走)
SEEK_CHUNK_SHRINK_FRAC = 0.75 # score > FOCUS_GOOD_MIN×此值 → SEEK 塊縮小(早煞車)
ENABLE_LIVE_AF = True
LIVE_PEAK_DROP = 0.10
# 停穩後分數若低於 session_peak×此比例 → 分數驅動回收(不靠運動中尖峰位置)
SCORE_RECLAIM_FRAC = 0.92
SCORE_RECLAIM_MAX_MOVES = 24

# ── 商用式兩段粗調:SEEK(粗掃找對焦山丘)→ CLIMB(停步量測爬上山頂)──────────────
# 設計理念(對比式自動對焦,如手機/無反相機):
#   1) SEEK:沿梯度方向 live 大範圍快掃,一進入「焦區」(score≥FOCUS_GOOD_MIN)立即停。
#      運動中位置不精準沒關係——焦區外只是單調模糊,真峰不在這裡。
#   2) CLIMB:以「每步停穩→量測→再走」方式做梯度爬山。位置精準、分數可靠。
#      步距依即時斜率自適應(爬得快→大步;接近峰頂變平→小步)。
#      只有當分數「低於沿途 running peak 的 (1-CLIMB_DROP_FRAC) 並連續確認
#      CLIMB_DROP_CONFIRM 次」才判定過峰(遲滯,杜絕單幀雜訊誤停)。
#      記錄峰值「停穩量測時的精準位置」,過峰後 PEAK_RETURN 回到該位置再微調。
SEEK_SWEEP_UNITS = 75         # SEEK 單次掃描步數(配合 900 脈衝,深模糊更快越過)
SEEK_LIVE_CHUNK_UNITS = 18    # LIVE SEEK 每塊步數(~0.9s);越小煞車越快
LIVE_ZONE_FRAC = 0.88         # 達焦區此比例即預判煞車(進焦區前稍早停)
SEEK_MAX_SPAN = 120           # 單次 SEEK 掃描 units 硬上限(反向 span 也受此限)
SEEK_RISE_MIN = 5.0           # 段末分數比段首高出此值 → 「方向正確,焦點在前方」繼續同向掃
SEEK_RISE_RATIO = 1.25        # ★低值救援:起始僅 2~3 時斜率極平坦但為正,絕對增幅 < SEEK_RISE_MIN;改用「相對成長 ≥ 此倍率」也算仍在爬升
SEEK_PEAK_MIN = 40.0          # 低對比場景:live peak 高於此才把「掉下來」視為通過真實山丘
SEEK_PASS_DROP = 0.25         # SEEK 中分數較 live peak 掉超過此比例 → 判定已通過山丘(交給 CLIMB 折返精修)
SEEK_MAX_SWEEPS = 4           # SEEK 總掃描段數上限(深模糊少來回,省時)
CLIMB_DROP_FRAC = 0.15        # CLIMB 過峰遲滯:低於 running peak 此比例才算「掉下來」
CLIMB_DROP_CONFIRM = 2        # 連續確認次數(防單幀雜訊誤判過峰)
CLIMB_MIN_USABLE = 25.0       # running peak 需高於此才允許判定過峰
CLIMB_RISE_EPS = 0.5          # 每單位步的銳利度增益 > 此值視為「仍在爬升」
# 峰值附近前後來回掃描(δ 逐級縮小),找到真正最高點再進 FINE
BRACKET_DELTAS = (4, 2, 1)   # 微調探測半徑;單次馬達仍限 BRACKET_MAX_CHUNK=2 步
BRACKET_SETTLE_EVALS = 2     # 進入 BRACKET 後先等 N 次評分(馬達停穩)
# ★抗齒隙(anti-backlash):CLIMB 過峰後 PEAK_RETURN 反向回峰,反向空程讓「同一編碼器位置」
#   在 FWD/REV 接近時對應不同物理鏡頭位置(實測 pos9 FWD=343、REV 回來只剩 261)。
#   解法:最終一律「先退到峰值另一側 BACKLASH_TAKEUP_UNITS 步,再以 CLIMB 量測的同方向單向進到峰值」,
#   讓落點齒輪受力方向與 CLIMB 量峰時一致 → 重現峰值銳利度。
BACKLASH_TAKEUP_UNITS = 6    # 反向空程吃掉量(粗單位);需略大於實際齒隙
PEAK_RETURN_MAX_PHASE1_STEPS = 12  # phase1 單趟步數上限,防 29↔35 無限震盪
PASS2_SKIP_CLIMB_FRAC = 0.95       # pass2 起點分數已達 session 峰值此比例 → 跳過 CLIMB 直接 FINE
WARM_START_FRAC = 0.85             # 單趟重按時已在焦區 → 跳過 probe/SEEK
# ★0919:warm start 改為「相對門檻」。舊版只看 score ≥ FOCUS_GOOD_MIN×0.85(=102),
#   但實際樣品對準焦時分數可達 1000+(0918 log:1103),起點 110~340 其實還很糊,
#   卻被當成已在焦區 → 只做 ±2 步 FINE 就收工(0918 共 29 次卡在糊的位置)。
#   現在須同時滿足:① 本介面曾完成對焦、留有參考峰值 ② score ≥ 參考峰值×WARM_START_FRAC。
#   參考峰值只升不降(跨趟保留)→ 換樣品/換位置時最壞只是多跑一次完整搜尋,不會再誤判。
CLIMB_ZERO_SLOPE_STOP = True       # 斜率≤0 且已近峰 → 立刻 PEAK_RETURN(少過衝)
CLIMB_ZERO_SLOPE_FRAC = 0.92     # 與 running peak 差距在此內才允許零斜率停
# ★落點自我驗證:PEAK_RETURN 抵達後的分數若明顯低於 CLIMB 實測峰值,代表這趟「踩偏」
#   (齒隙未吃乾淨 / 單幀雜訊),自動再補一趟精修——這就是把使用者「第一次偏、第二次才回來」
#   的人工重按動作自動化。好的 run(落點≈峰值)不會觸發,不影響速度。
LANDING_VERIFY_FRAC = 0.85   # 落點/CLIMB 峰值 比例門檻;低於此 → 補一趟
LANDING_MAX_RETRIES = 1      # 落點驗證最多自動補幾趟(避免雜訊抖動造成無限重跑)
ENABLE_BRACKET = False         # 改為:過峰即反轉 + ±1 微調(不再多輪 BRACKET)
SKIP_FINE_IF_BRACKET_PEAK = True
ENABLE_COARSE_PARABOLIC = False  # 拋物線次步易配合齒隙偏離整數峰值
PEAK_INSTANT_REVERSE = False   # (已停用)舊單幀反轉邏輯;改用 CLIMB 遲滯判峰


class AutofocusState:
    # 對焦流程(商用對比式 AF):
    #   COARSE_SEARCH 內含兩段:
    #     ① 三點探測鎖方向 → ② SEEK 粗掃找焦區(live) → ③ CLIMB 停步量測爬上山頂
    #   → PEAK_RETURN(回到精準峰值位置)→ FINE_TUNE(±掃描確認局部極大)→ DONE
    IDLE          = "IDLE"
    COARSE_SEARCH = "COARSE_SEARCH"
    BRACKET       = "BRACKET"       # 保留(預設關閉)
    PEAK_RETURN   = "PEAK_RETURN"   # 過峰後分段(≤2步)回到峰值位置
    FINE_TUNE     = "FINE_TUNE"
    DONE          = "DONE"


class AutofocusController:
    """
    使用 Variance of Laplacian 分數，透過爬山演算法自動對焦。

    Parameters
    ----------
    motor_ctrl : MegaMotorController | None
        若為 None 則進入 **模擬模式**（Windows 開發時使用，不需硬體）。
    on_state_change : callable(state: str, score: float) | None
        每次狀態改變時呼叫，供 UI 更新顯示。
    """

    def __init__(self, motor_ctrl=None, on_state_change=None):
        self.mc = motor_ctrl
        self.on_state_change = on_state_change

        # Optional Sync-Z coupled move hook.
        # If set, every Z motor move is routed through this callback instead of
        # driving a single axis, so V3 always compensates V2 (platform-safe).
        # Signature: sync_move_fn(run_s: float, speed_us: int, forward: bool) -> None
        self.sync_move_fn = None

        self.state = AutofocusState.IDLE
        self.enabled = False

        self._prev_score: float = 0.0
        self._best_score: float = 0.0
        self._direction: int = 1        # +1 / -1
        self._no_improve_count: int = 0
        self._coarse_done: bool = False

        # 粗調掃描紀錄 [(score, position_index), ...]
        self._coarse_scan: list[tuple[float, int]] = []
        self._coarse_pos: int = 0
        self._coarse_best: tuple[float, int] = (0.0, 0)
        self._coarse_drop_count: int = 0
        self._coarse_dir: int = 1          # +1=正向 / -1=反向(方向探測後鎖定)
        self._coarse_dir_locked: bool = False
        self._lock = threading.Lock()

        # 平滑後分數與保護欄位
        self._score_ema: float | None = None
        self._fine_iter: int = 0
        self._start_time: float | None = None
        self._stable_count: int = 0
        self._last_move_time: float | None = None

        # Latest raw focus score (updated every frame via tick_focus from UI)
        self._last_raw_focus: float | None = None
        self._last_frame_fp: float | None = None   # 影像指紋(診斷:畫面有沒有在更新)
        self._last_fps: float | None = None        # 相機 live_fps(診斷)
        self._frame_seq: int = 0   # 每張相機影像 +1(AF 工作執行緒用來偵測新影像)

        # 對 UI 公開的即時數值（平滑後分數 / 目前最佳分數）
        self.last_score: float = 0.0
        self.best_score: float = 0.0

        # One-shot latency probe after each motor move
        self._latency_pending: bool = False
        self._latency_ref_score: float = 0.0
        self._latency_motor_start: float | None = None
        self._latency_motor_end: float | None = None
        self._latency_motor_ms: float = 0.0

        # Fine-tune position tracking (so we can return to best position)
        self._fine_pos_steps: int = 0
        self._fine_best_pos_steps: int = 0

        # Fine sweep state
        self._fine_sweep_offsets: list[int] = []
        self._fine_sweep_idx: int = 0
        self._fine_sweep_best_score: float = 0.0
        self._fine_sweep_best_offset: int = 0
        self._fine_samples: dict[int, float] = {}
        self._fine_offset_buf: list[float] = []
        self._pass_idx: int = 1
        self._passes_total: int = 1
        self._landing_retries: int = 0

        # Fine mode parameters (used by sweep / second pass)
        self._fine_step_units: int = FINE_STEPS
        self._fine_speed: int = FINE_SPEED
        self._fine_apply_forward_scale: bool = True

        # Score evaluation buffer (post-move, post-settle)
        self._eval_buf: list[float] = []

        # 最近一次控制用分數 + 相對步距用 session 峰值
        self._last_ctrl_score: float = 0.0
        self._session_peak: float = 0.0
        # 跨趟保留(start() 不重置):歷次對焦實測到的最高分,給 warm start 當相對門檻
        self._warm_ref_peak: float = 0.0
        self._coarse_probe_units: int = COARSE_PROBE_UNITS
        self._coarse_just_probed: bool = False
        self._coarse_hunt_mode: bool = False
        self._coarse_hunt_mult: int = 1
        self._coarse_hunt_moves: int = 0
        self._coarse_hunt_last_best: float = 0.0
        self._coarse_hunt_step_idx: int = 0
        self._stopped: bool = False
        self._move_in_progress: bool = False
        self._move_thread: threading.Thread | None = None
        self._live_peak: float = 0.0
        self._live_drop_count: int = 0
        self._session_start_score: float = 0.0
        self._bracket_delta_i: int = 0
        self._bracket_step: int = 0
        self._bracket_center_pos: int = 0
        self._bracket_samples: dict = {}
        self._bracket_best_score: float = 0.0
        self._bracket_best_pos: int = 0
        self._bracket_warmup_evals: int = 0
        self._bracket_peak_confirmed: bool = False
        self._bracket_goto_target: int | None = None
        self._bracket_just_arrived: bool = False
        self._bracket_final_settle: int | None = None
        self._peak_return_target: int = 0
        self._peak_return_settle: int | None = None
        self._pr_phase: int = 0
        self._pr_phase1_steps: int = 0
        self._pr_committed: bool = False
        self._pr_nominal_pos: int = 0
        self._motor_abort = threading.Event()

        # ── per-run logging ──────────────────────────────────────────────
        self._log_fh = None             # 目前這輪的 log 檔案 handle
        self._log_path: str | None = None
        self._update_calls: int = 0     # update() 被呼叫幾次(=收到幾幀)
        self._eval_count: int = 0       # 真正完成一次評分(到 _do_*)幾次
        self._move_count: int = 0       # 真正送出馬達指令幾次
        self._last_logged_settle: bool = False

    # ── per-run logging helpers ──────────────────────────────────────────────
    def _open_log(self):
        """開一個新的 per-run log 檔(每次 start() 呼叫)。"""
        self._close_log()
        try:
            os.makedirs(AF_LOG_DIR, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._log_path = os.path.join(AF_LOG_DIR, f"af_{ts}.log")
            self._log_fh = open(self._log_path, "w", encoding="utf-8")
            # 同時更新一個固定檔名,方便「永遠抓最後一次」
            try:
                latest = os.path.join(AF_LOG_DIR, "af_latest.log")
                if os.path.islink(latest) or os.path.exists(latest):
                    os.remove(latest)
                os.symlink(os.path.basename(self._log_path), latest)
            except Exception:
                pass
        except Exception as e:
            self._log_fh = None
            self._log_path = None
            print(f"[AF][WARN] cannot open log file: {e}")

    def _log(self, msg: str, *, echo: bool = True):
        """寫一行帶毫秒時間戳的 log;同時印到 console(echo=True)。"""
        line = f"{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}  {msg}"
        if echo:
            try:
                print(msg)
            except (ValueError, OSError):
                pass
        fh = self._log_fh
        if fh is not None:
            try:
                fh.write(line + "\n")
                fh.flush()
            except Exception:
                pass

    def _log_done_summary(self, best_score: float, reason: str):
        """自動對焦結束(DONE)時寫總結並關檔。"""
        self._log("-" * 70, echo=False)
        self._log(f"[AF] ===== DONE ({reason}) best_score={best_score:.1f} =====")
        prev_ref = self._warm_ref_peak
        self._warm_ref_peak = max(self._warm_ref_peak, float(best_score), float(self._session_peak))
        self._log(f"[AF] warm_ref_peak {prev_ref:.1f} → {self._warm_ref_peak:.1f} "
                  f"(下次 warm start 門檻 {self._warm_ref_peak * WARM_START_FRAC:.0f})")
        self._log(f"[AF] totals: frames={self._update_calls} evals={self._eval_count} "
                  f"moves={self._move_count}")
        elapsed = (time.time() - self._start_time) if self._start_time else 0.0
        self._log(f"[AF] elapsed_time={elapsed:.2f}s  ref_target={TARGET_AF_SECONDS:.1f}s")
        if self._move_count == 0:
            self._log("[AF] !!! WARNING: 0 motor moves were issued — "
                      "馬達整輪完全沒被命令移動(請看上面是不是 SIM/mc is None,或評分根本沒進到 _do_coarse)")
        self._close_log()

    def _close_log(self):
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
        self._log_fh = None

    def _diag_str(self) -> str:
        """log 尾巴的診斷字串:fp=影像指紋、fps=相機幀率。
        若 fp 一直不變,代表相機畫面在對焦過程中是凍住的(問題在相機/執行緒,不是演算法)。"""
        parts = []
        if self._last_frame_fp is not None:
            parts.append(f"fp={self._last_frame_fp:.3f}")
        if self._last_fps is not None:
            parts.append(f"fps={self._last_fps:.1f}")
        return ("  " + " ".join(parts)) if parts else ""

    def tick_focus(self, focus_score: float, frame_fp: float = None, fps: float = None):
        """Call every video frame (even when AF disabled) so manual moves have a score reference.

        frame_fp: 便宜的「影像指紋」(例如稀疏取樣後的平均),用來在 log 裡判斷相機畫面
                  在對焦過程中到底有沒有在更新(若指紋不變=畫面凍住,而非演算法問題)。
        fps:      相機當下 live_fps,一併記錄以利診斷。
        """
        self._last_raw_focus = float(focus_score)
        if frame_fp is not None:
            self._last_frame_fp = float(frame_fp)
        if fps is not None:
            self._last_fps = float(fps)
        # 幀序號:讓 AF 工作執行緒能「每張新影像才評一次分」,而不是
        # 直接在相機執行緒裡跑馬達(會把相機卡住→心電圖/即時畫面凍住)。
        self._frame_seq += 1
        # Latency: run every frame so it works for manual motor too (AF may be off)
        if (
            LOG_LATENCY
            and self._latency_pending
            and self._latency_motor_end is not None
            and (time.time() - self._latency_motor_end) >= SETTLE_SECONDS
            and abs(float(focus_score) - self._latency_ref_score) >= LATENCY_SCORE_DELTA
        ):
            dt_ms = (time.time() - self._latency_motor_end) * 1000.0
            print(
                f"[LATENCY] motor_stop->score_change ~ {dt_ms:.1f} ms "
                f"(motor_active {self._latency_motor_ms:.1f} ms, "
                f"ref={self._latency_ref_score:.1f} now={float(focus_score):.1f})"
            )
            self._latency_pending = False

    # ── 公開 API ──────────────────────────────────────────────────────────────

    def elapsed_s(self) -> float:
        """自 start() 起經過秒數(執行中即時、完成後為總耗時)。"""
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time

    def start(self, passes: int = 1):
        """啟動自動對焦流程。
        passes=1:單趟(目前設計)。passes=2:融合式兩段——第 1 趟(初始化)只做粗定位,
        跳過 FINE,無縫接第 2 趟從近焦處精修。可抵銷長距離搜尋+反向造成的齒隙(backlash)誤差。"""
        with self._lock:
            self._passes_total = max(1, int(passes))
            self._pass_idx = 1
            self._landing_retries = 0
            self.state = AutofocusState.COARSE_SEARCH
            self.enabled = True
            self._prev_score = 0.0
            self._best_score = 0.0
            self._direction = 1
            self._no_improve_count = 0
            self._coarse_done = False
            self._coarse_scan.clear()
            self._coarse_pos = 0
            self._coarse_best = (0.0, 0)
            self._coarse_drop_count = 0
            self._coarse_dir = 1
            self._coarse_dir_locked = False
            self._score_ema = None
            self._fine_iter = 0
            self._start_time = time.time()
            self._stable_count = 0
            self._last_move_time = None
            self._latency_pending = False
            self._fine_pos_steps = 0
            self._fine_best_pos_steps = 0
            self._eval_buf.clear()
            self._fine_sweep_offsets = []
            self._fine_sweep_idx = 0
            self._fine_sweep_best_score = 0.0
            self._fine_sweep_best_offset = 0
            self._fine_samples = {}
            self._fine_offset_buf = []
            self._fine_step_units = FINE_STEPS
            self._fine_speed = FINE_SPEED
            self._fine_apply_forward_scale = True
            self.last_score = 0.0
            self.best_score = 0.0
            self._update_calls = 0
            self._eval_count = 0
            self._move_count = 0
            self._last_logged_settle = False
            self._last_ctrl_score = 0.0
            self._session_peak = 0.0
            self._coarse_probe_units = COARSE_PROBE_UNITS
            self._coarse_just_probed = False
            self._coarse_hunt_mode = False
            self._coarse_hunt_mult = 1
            self._coarse_hunt_moves = 0
            self._coarse_hunt_last_best = 0.0
            self._coarse_hunt_step_idx = 0
            self._score_reclaim_mode = False
            self._score_reclaim_moves = 0
            self._score_reclaim_dir = 1
            self._score_reclaim_stall = 0
            self._seek_active = False
            self._seek_found = False
            self._seek_passed_peak = False
            self._seek_start_score = 0.0
            self._seek_tries = 0
            self._climb_active = False
            self._climb_peak = 0.0
            self._climb_peak_pos = 0
            self._climb_drop = 0
            self._climb_prev_score = None
            self._climb_prev_units = 0
            self._last_climb_dir = 1
            self._stopped = False
            self._move_in_progress = False
            self._move_thread = None
            self._live_peak = 0.0
            self._live_drop_count = 0
            self._bracket_warmup_evals = 0
            self._bracket_peak_confirmed = False
            self._bracket_goto_target = None
            self._bracket_just_arrived = False
            self._bracket_final_settle = None
            self._peak_return_target = 0
            self._peak_return_settle = None
            self._peak_return_relocating = False
            self._pr_phase = 0
            self._pr_phase1_steps = 0
            self._pr_committed = False
            self._pr_nominal_pos = 0
            self._pr_best_score = 0.0
            self._pr_best_pos = 0
            self._motor_abort.clear()
            self._warm_start_pending = (self._passes_total == 1)
        self._open_log()
        mc_kind = "NONE(SIM)" if self.mc is None else type(self.mc).__name__
        sync = "ON (V2+V3 coupled via sync_move_fn)" if self.sync_move_fn is not None else "OFF (single-axis)"
        self._log("=" * 70, echo=False)
        self._log(f"[AF] ===== Autofocus run start ===== file={self._log_path}")
        self._log(f"[AF] motor_ctrl   = {mc_kind}")
        self._log(f"[AF] sync_move_fn = {sync}")
        self._log(f"[AF] COARSE_AXIS={COARSE_AXIS} FINE_AXIS={FINE_AXIS} "
                  f"COARSE_SPEED={COARSE_SPEED} FINE_SPEED={FINE_SPEED}")
        self._log(f"[AF] COARSE_STEPS={COARSE_STEPS} COARSE_SCAN_STEPS={COARSE_SCAN_STEPS} "
                  f"EVAL_FRAMES={EVAL_FRAMES} SETTLE_SECONDS={SETTLE_SECONDS}")
        self._log(f"[AF] ENABLE_FINE_TUNE={ENABLE_FINE_TUNE} ENABLE_SECOND_PASS={ENABLE_SECOND_PASS} "
                  f"MAX_AF_SECONDS={MAX_AF_SECONDS}")
        self._log(f"[AF] FOCUS_GOOD_MIN={FOCUS_GOOD_MIN} stop=peak-only "
                  f"HUNT_STEPS={HUNT_STEP_SEQUENCE} LIVE_AF={ENABLE_LIVE_AF}")
        self._log(f"[AF] profile={_AF_PROFILE} SEEK_CHUNK={SEEK_LIVE_CHUNK_UNITS} "
                  f"LIVE_ZONE_FRAC={LIVE_ZONE_FRAC}")
        raw0 = float(self._last_raw_focus or 0.0)
        self._log(f"[AF] start raw={raw0:.1f}  warm_ref_peak={self._warm_ref_peak:.1f}")
        self._notify()
        self._log(f"[AF] Autofocus started, state -> {self.state}")

    def _finish_and_return_to_best(self):
        """
        Stop AF and (if needed) move back to the best fine-tune position observed.
        This helps avoid stopping at a non-best point due to direction flips / noise.
        """
        with self._lock:
            best_delta = self._fine_best_pos_steps - self._fine_pos_steps

        if best_delta != 0:
            # Move opposite direction to return to best position.
            forward = best_delta > 0
            steps = abs(best_delta)
            print(f"[AF] Returning to best position: delta_steps={best_delta}")
            # Do not apply forward scaling for the return move (want symmetry).
            self._motor_step(FINE_AXIS, steps, FINE_SPEED, forward=forward, apply_forward_scale=False)

    def stop(self):
        """中止自動對焦，停止所有馬達。"""
        if self._stopped:
            return
        self._stopped = True
        self._abort_live_move("user stop")
        with self._lock:
            self.enabled = False
            self.state = AutofocusState.IDLE
        self._stop_all_motors()
        self._notify()
        self._latency_pending = False
        self._log(f"[AF] Stopped by user/timeout. "
                  f"frames={self._update_calls} evals={self._eval_count} moves={self._move_count}")
        self._close_log()

    def update(self, focus_score: float):
        """
        每幀呼叫一次，傳入目前的對焦分數。
        控制器會根據狀態機更新馬達動作。
        """
        if not self.enabled:
            return

        self._update_calls += 1

        # 超時保護：避免一直轉
        if self._start_time is not None and (time.time() - self._start_time) > MAX_AF_SECONDS:
            self._log(f"[AF] Timeout (>{MAX_AF_SECONDS:.0f}s), stopping "
                      f"(frames={self._update_calls} evals={self._eval_count} moves={self._move_count})")
            self.stop()
            return

        # 邊走邊測: 馬達在背景執行緒轉動時,每幀評估銳利度
        if self._move_in_progress:
            self._update_during_move(focus_score)
            return

        # 馬達剛動完時影像通常會抖，先等穩定再評分
        if self._last_move_time is not None and (time.time() - self._last_move_time) < SETTLE_SECONDS:
            if not self._last_logged_settle:
                self._log(f"[AF][frame {self._update_calls}] settle wait "
                          f"({(time.time() - self._last_move_time)*1000:.0f}ms < "
                          f"{SETTLE_SECONDS*1000:.0f}ms) raw={focus_score:.1f}{self._diag_str()}", echo=False)
                self._last_logged_settle = True
            return
        self._last_logged_settle = False

        # Evaluate score using a short window median to avoid single-frame spikes.
        self._eval_buf.append(float(focus_score))
        if len(self._eval_buf) < EVAL_FRAMES:
            self._log(f"[AF][frame {self._update_calls}] buffering {len(self._eval_buf)}/{EVAL_FRAMES} "
                      f"raw={focus_score:.1f}{self._diag_str()}", echo=False)
            return
        window = self._eval_buf[-EVAL_FRAMES:]
        window_sorted = sorted(window)
        med = window_sorted[len(window_sorted) // 2]
        self._eval_buf.clear()

        # EMA 只拿來「顯示」(平滑好看),不要拿來做爬山決策——α=0.25 的 EMA
        # 落後太多(探一步真實 516 會被平滑成 526.5),會害方向判斷失準、錯過峰值。
        # 控制決策一律用 3 幀「中位數 med」:已去單幀雜訊,又即時、不落後。
        if self._score_ema is None:
            self._score_ema = float(med)
        else:
            self._score_ema = (1.0 - SMOOTH_ALPHA) * self._score_ema + SMOOTH_ALPHA * float(med)
        self.last_score = self._score_ema
        self._eval_count += 1

        ctrl_score = float(med)   # ← 控制用(即時),非 EMA
        self._last_ctrl_score = ctrl_score

        with self._lock:
            state = self.state

        self._log(f"[AF][eval {self._eval_count}] state={state} window={window} "
                  f"med={med:.1f} (ctrl) ema={self._score_ema:.1f} (display)", echo=False)

        if state == AutofocusState.COARSE_SEARCH:
            self._do_coarse(ctrl_score)
        elif state == AutofocusState.PEAK_RETURN:
            if self._move_in_progress:
                return
            self._do_peak_return(ctrl_score)
        elif state == AutofocusState.BRACKET:
            if self._move_in_progress:
                return
            self._do_bracket(ctrl_score)
        elif state == AutofocusState.FINE_TUNE:
            self._do_fine(ctrl_score)

    # ── 內部：粗調 (H2 大旋鈕) ───────────────────────────────────────────────

    @staticmethod
    def _parabolic_sub_offset(samples: dict, best_pos: int) -> float:
        """
        以最佳點與左右鄰點擬合拋物線頂點，回傳次位置偏移
        (單位：粗掃位置，範圍夾在 -1.0~+1.0 之間以防雜訊過衝)。
        若鄰點缺值或退化(直線/谷)則回傳 0。
        """
        y0 = samples.get(best_pos - 1)
        y1 = samples.get(best_pos)
        y2 = samples.get(best_pos + 1)
        if y0 is None or y1 is None or y2 is None:
            return 0.0
        denom = (y0 - 2.0 * y1 + y2)
        if denom >= -1e-9:   # 需為凹口(峰)，分母應 < 0；否則放棄內插
            return 0.0
        off = 0.5 * (y0 - y2) / denom
        if off > 1.0:
            off = 1.0
        elif off < -1.0:
            off = -1.0
        return off

    def _relative_step_units(self, score: float) -> int:
        """銳利度越高 → 步距越小(SyncZ V2+V3 同步)。"""
        self._session_peak = max(self._session_peak, score, 1.0)
        peak = self._session_peak
        ratio = score / peak
        if ratio >= 0.95:
            return 1
        if ratio >= 0.85:
            return 2
        if ratio >= 0.75:
            return 4
        if ratio >= 0.50:
            return 8
        if not self._in_focus_zone(score):
            return HUNT_STEP_SEQUENCE[min(self._coarse_hunt_step_idx, len(HUNT_STEP_SEQUENCE) - 1)]
        return 16

    def _boot_speed(self, delay_us: int) -> int:
        """起始 probe/SEEK 階段:馬達脈衝再快 50%(delay_us 縮小)。"""
        lo = 50
        return max(lo, int(delay_us * AF_BOOT_SPEED_FRAC))

    def _in_boot_phase(self) -> bool:
        """尚未進入 CLIMB 精修前的粗搜階段(probe / SEEK / HUNT)。"""
        return (not self._climb_active
                and self.state == AutofocusState.COARSE_SEARCH
                and not self._warm_start_pending)

    def _adaptive_speed(self, score: float) -> int:
        """自適應馬達速度(非固定區間,依當前銳利度連續映射):
        個位數~數十(遠離焦區) → ULTRA 最快; 接近焦區 → FAST; 焦區內 → SLOW 精修。"""
        ref = max(float(score), float(self._live_peak or 0))
        zone = float(FOCUS_GOOD_MIN)
        if not self._in_focus_zone(ref):
            if ref < zone * SEEK_CHUNK_BOOST_FRAC:
                return int(COARSE_SPEED_ULTRA)
            # 35%~100% 焦區門檻: ULTRA→FAST→COARSE 線性過渡
            t = min(1.0, max(0.0, (ref - zone * SEEK_CHUNK_BOOST_FRAC)
                               / max(1.0, zone * (1.0 - SEEK_CHUNK_BOOST_FRAC))))
            fast_end = int(COARSE_SPEED_FAST + (COARSE_SPEED - COARSE_SPEED_FAST) * t)
            return int(COARSE_SPEED_ULTRA + (fast_end - COARSE_SPEED_ULTRA) * t)
        peak = max(self._session_peak, ref, 1.0)
        ratio = min(1.0, ref / peak)
        spd = int(COARSE_SPEED + (COARSE_SPEED_SLOW - COARSE_SPEED) * ratio)
        return spd

    def _speed_for_move(self, score: float) -> int:
        """對外取速:boot 階段自動 ×AF_BOOT_SPEED_FRAC。"""
        spd = self._adaptive_speed(score)
        if self._in_boot_phase():
            return self._boot_speed(spd)
        return spd

    def _adaptive_seek_chunk(self, score: float) -> int:
        """SEEK 塊大小:深模糊大步快走;接近焦區縮塊利於煞車。"""
        ref = max(float(score), float(self._live_peak or 0),
                  float(self._seek_start_score or 0))
        base = int(SEEK_LIVE_CHUNK_UNITS)
        zone = float(FOCUS_GOOD_MIN)
        if ref < zone * SEEK_CHUNK_BOOST_FRAC:
            return min(SEEK_MAX_SPAN, base * 2)
        if ref < zone * 0.55:
            return min(SEEK_MAX_SPAN, int(base * 1.4))
        if ref >= zone * SEEK_CHUNK_SHRINK_FRAC:
            return max(6, base // 2)
        return base

    def _live_score_slope(self) -> float | None:
        """SEEK live 期間的分數斜率(分/秒),供日誌與自適應。"""
        t0 = getattr(self, "_seek_live_t0", None)
        s0 = getattr(self, "_seek_live_s0", None)
        if t0 is None or s0 is None:
            return None
        dt = time.time() - t0
        if dt < 0.08:
            return None
        return (float(self._live_peak or 0) - float(s0)) / dt

    def _abort_live_move(self, reason: str):
        """停止背景馬達執行緒(邊走邊測模式)。"""
        self._motor_abort.set()
        self._stop_all_motors()
        th = self._move_thread
        if th is not None and th.is_alive():
            th.join(timeout=0.8)
        self._move_in_progress = False
        self._last_move_time = time.time()
        if reason and reason != "user stop":
            self._log(f"[AF][LIVE] {reason} peak={self._live_peak:.1f}")

    def _update_during_move(self, raw_score: float):
        """SEEK 粗掃(live)中:每幀評估。一進入焦區(score≥FOCUS_GOOD_MIN)立即停,
        交給停步量測式 CLIMB 精準定位山頂。運動中位置不精準,故此處不記錄峰值位置。"""
        score = float(raw_score)
        self._eval_count += 1
        if score > self._live_peak:
            self._live_peak = score

        if self._seek_active:
            # 進入焦區 → 停,交給 CLIMB 精準爬頂
            if score >= FOCUS_GOOD_MIN:
                self._seek_found = True
                self._abort_live_move(f"reached focus zone ({score:.1f} ≥ {FOCUS_GOOD_MIN})")
                return
            # 預判煞車:分數快速爬升且已接近焦區門檻
            zone_pre = FOCUS_GOOD_MIN * LIVE_ZONE_FRAC
            if (score >= zone_pre
                    and self._live_peak >= zone_pre
                    and score >= self._live_peak * 0.92):
                self._seek_found = True
                self._abort_live_move(
                    f"anticipate zone ({score:.1f}≥{zone_pre:.0f}×{LIVE_ZONE_FRAC})")
                return
            # 低對比場景(全場最高銳利度 < FOCUS_GOOD_MIN):分數先升後明顯回落 →
            # 代表已通過真實山丘,停下交 CLIMB 折返精修(不要傻傻掃到底再反向)
            if (self._live_peak >= SEEK_PEAK_MIN
                    and score < self._live_peak * (1.0 - SEEK_PASS_DROP)):
                self._seek_passed_peak = True
                self._abort_live_move(
                    f"passed peak (live_peak={self._live_peak:.1f}, now {score:.1f})")
                return

        if self._eval_count % 5 == 0:
            self._log(f"[AF][SEEK] sweeping score={score:.1f} peak={self._live_peak:.1f} "
                      f"dir={self._coarse_dir:+d}{self._diag_str()}", echo=False)

    def _motor_step_live(self, axis: str, steps: int, speed: int, forward: bool, *,
                         apply_forward_scale: bool = True):
        """非阻塞馬達移動:背景執行緒 sleep,主執行緒邊走邊測。"""
        if self._move_thread is not None and self._move_thread.is_alive():
            self._abort_live_move("preempt move")
        self._live_peak = max(self._last_raw_focus or 0.0, self._last_ctrl_score or 0.0)
        self._live_drop_count = 0
        self._move_in_progress = True
        self._motor_abort.clear()
        self._eval_buf.clear()

        def _run():
            try:
                self._motor_step(axis, steps, speed, forward,
                                 apply_forward_scale=apply_forward_scale)
            finally:
                self._move_in_progress = False

        self._move_thread = threading.Thread(target=_run, daemon=True)
        self._move_thread.start()

    @staticmethod
    def _in_focus_zone(score: float) -> bool:
        return float(score) >= FOCUS_GOOD_MIN

    def _both_neighbors_worse(self, center: float, left: float, right: float) -> bool:
        """感測器式峰值:中心分數高於左右兩側(含容差)才視為確認峰值。"""
        thr = max(PLATEAU_EPS, center * (1.0 - PEAK_DROP_FRAC))
        return left < thr and right < thr

    def _can_finish_coarse(self, score: float, best_score: float) -> bool:
        """粗調不可因「分數夠高」提早停;僅在掃描紀錄已確認雙側變差時才允許 shortcut。"""
        if best_score < FOCUS_GOOD_MIN:
            return False
        if len(self._coarse_scan) < 3:
            return False
        samples = {p: s for (s, p) in self._coarse_scan}
        bp = self._coarse_best[1]
        left = samples.get(bp - 1)
        right = samples.get(bp + 1)
        if left is None or right is None:
            return False
        if not self._both_neighbors_worse(best_score, left, right):
            return False
        return score >= best_score * PEAK_STOP_RATIO

    @staticmethod
    def _scores_flat(*vals: float) -> bool:
        if not vals:
            return True
        return max(vals) - min(vals) < FOCUS_NOISE_EPS

    def _hunt_direction(self, base: float, fwd: float, rev: float) -> int:
        if fwd > base + FOCUS_NOISE_EPS and fwd >= rev:
            return 1
        if rev > base + FOCUS_NOISE_EPS:
            return -1
        return 1 if fwd >= rev else -1

    def _enter_hunt(self, reason: str, direction: int):
        self._coarse_hunt_mode = True
        self._coarse_hunt_step_idx = 0
        self._coarse_hunt_moves = 0
        self._coarse_hunt_last_best = self._coarse_best[0]
        self._coarse_dir = direction if direction != 0 else 1
        self._log(f"[AF][HUNT] {reason} → exp steps {HUNT_STEP_SEQUENCE} dir={self._coarse_dir:+d}")

    def _do_hunt(self, score: float):
        """失焦區:指數放大步距沿梯度方向搜尋,直到分數進入 FOCUS_GOOD_MIN。"""
        best_score, _best_pos = self._coarse_best
        if score > best_score:
            self._coarse_best = (score, self._coarse_pos)
            self.best_score = score
            best_score = score

        if self._in_focus_zone(score):
            last_best = max(self._coarse_hunt_last_best, 1.0)
            rising = ((score > last_best * 1.12 + 2.0)
                      or (score > last_best + HUNT_IMPROVE_EPS))
            if rising:
                self._coarse_hunt_mode = False
                self._coarse_hunt_step_idx = 0
                self._session_peak = max(self._session_peak, score)
                self._log(f"[AF][HUNT] rising slope score={score:.1f} (>{last_best:.1f}) → climb")
            else:
                self._log(f"[AF][HUNT] in zone but flat score={score:.1f} — keep hunting")
            return

        prev = self._coarse_hunt_last_best
        improved = (score > prev + HUNT_IMPROVE_EPS) or (
            prev > 1.0 and score >= prev * HUNT_SCORE_MULT)
        if improved:
            self._coarse_hunt_step_idx = max(0, self._coarse_hunt_step_idx - 1)
            self._coarse_hunt_last_best = max(score, best_score)
        else:
            self._coarse_hunt_step_idx = min(
                len(HUNT_STEP_SEQUENCE) - 1, self._coarse_hunt_step_idx + 1)
            if self._coarse_hunt_step_idx >= len(HUNT_STEP_SEQUENCE) - 1:
                self._coarse_dir *= -1
                self._coarse_hunt_step_idx = 0
                self._log("[AF][HUNT] max step reached → flip direction")

        self._coarse_hunt_moves += 1
        if self._coarse_hunt_moves >= HUNT_MAX_MOVES:
            self._log(f"[AF][HUNT] limit reached best={best_score:.1f} — stop hunt")
            self._finish_coarse("hunt limit")
            return

        units = HUNT_STEP_SEQUENCE[self._coarse_hunt_step_idx]
        speed = self._speed_for_move(score)
        self._log(f"[AF][HUNT] score={score:.1f} best={best_score:.1f} "
                  f"step={units} spd={speed} dir={self._coarse_dir:+d}")
        self._coarse_pos += self._coarse_dir * units
        self._sync_z_move_units(units, speed, forward=(self._coarse_dir > 0), live=True)

    def _start_score_reclaim(self, reason: str):
        """停穩後分數遠低於 session_peak → 依即時銳利度小步爬山找回峰值。"""
        self._score_reclaim_mode = True
        self._score_reclaim_moves = 0
        self._score_reclaim_dir = self._coarse_dir if self._coarse_dir != 0 else 1
        self._score_reclaim_stall = 0
        self._score_reclaim_ref = self._coarse_best[0]
        tgt = self._session_peak * SCORE_RECLAIM_FRAC
        self._log(f"[AF][RECLAIM] {reason} → climb toward ≥{tgt:.1f} "
                  f"(session_peak={self._session_peak:.1f})")

    def _do_score_reclaim(self, score: float):
        best_sc, _ = self._coarse_best
        if score > best_sc:
            self._coarse_best = (score, self._coarse_pos)
            self.best_score = score
            self._score_reclaim_stall = 0
            self._score_reclaim_ref = score
        else:
            self._score_reclaim_stall += 1
            if self._score_reclaim_stall >= 2:
                self._score_reclaim_dir *= -1
                self._score_reclaim_stall = 0
                self._log(f"[AF][RECLAIM] score drop → flip dir={self._score_reclaim_dir:+d}")

        self._score_reclaim_moves += 1
        tgt = self._session_peak * SCORE_RECLAIM_FRAC
        if score >= tgt:
            self._score_reclaim_mode = False
            self._log(f"[AF][RECLAIM] reached {score:.1f} ≥ {tgt:.1f} → continue")
            self._coarse_to_next(score)
            return
        if self._score_reclaim_moves >= SCORE_RECLAIM_MAX_MOVES:
            self._score_reclaim_mode = False
            self._log(f"[AF][RECLAIM] move limit best={self._coarse_best[0]:.1f}")
            self._coarse_to_next(self._coarse_best[0])
            return

        units = 2
        speed = self._adaptive_speed(score)
        self._log(f"[AF][RECLAIM] score={score:.1f} best={self._coarse_best[0]:.1f} "
                  f"dir={self._score_reclaim_dir:+d} step={units}")
        self._coarse_pos += self._score_reclaim_dir * units
        self._sync_z_move_units(units, speed, forward=(self._score_reclaim_dir > 0))

    def _sync_z_move_units(self, units: int, speed: int, forward: bool, *, live: bool = False):
        """SyncZ 同步移動:units 同時作用於 V2+V3 的 run_s(不是只調 V3)。"""
        use_live = live and ENABLE_LIVE_AF and self.state == AutofocusState.COARSE_SEARCH
        fn = self._motor_step_live if use_live else self._motor_step
        fn(COARSE_AXIS, max(1, int(units)), speed,
           forward=forward, apply_forward_scale=False)

    def _coarse_move_dir(self, score: float, direction: int):
        units = self._relative_step_units(score)
        speed = self._adaptive_speed(score)
        self._coarse_pos += direction * units
        live = ENABLE_LIVE_AF and self._in_focus_zone(score)
        self._sync_z_move_units(units, speed, forward=(direction > 0), live=live)
        return units

    def _do_coarse(self, score: float):
        """
        粗調(SyncZ V2+V3 同步):
          A. baseline @0 → 探 +PROBE 步 → 回退並探 -PROBE 步 → 比較三點
          B. 沿較清晰方向爬山,分數 < best*(1-PEAK_DROP_FRAC) 視為過峰
        步距依 score/session_peak 比值自適應(非固定 800/1700 門檻)。
        """
        self._coarse_scan.append((score, self._coarse_pos))
        best_score, best_pos = self._coarse_best
        if score > best_score:
            self._coarse_best = (score, self._coarse_pos)
            self.best_score = score
            best_score, best_pos = score, self._coarse_pos

        n = len(self._coarse_scan)
        probe = self._coarse_probe_units

        # 單趟重按且起點已在焦區 → 跳過 ±probe 與 SEEK(第二次應明顯較快)
        if getattr(self, "_warm_start_pending", False) and n == 1:
            self._warm_start_pending = False
            warm_min = max(FOCUS_GOOD_MIN, self._warm_ref_peak) * WARM_START_FRAC
            if self._warm_ref_peak <= 0.0:
                self._log(f"[AF][WARM] 尚無參考峰值(本介面還沒完成過對焦) → 完整搜尋")
            elif score < warm_min:
                self._log(f"[AF][WARM] {score:.1f} < 參考峰值 {self._warm_ref_peak:.1f}×"
                          f"{WARM_START_FRAC} = {warm_min:.0f} → 不在焦區,完整搜尋")
            if self._warm_ref_peak > 0.0 and score >= warm_min:
                self._coarse_dir_locked = True
                self._coarse_just_probed = True
                self._coarse_scan = [(score, 0)]
                self._coarse_best = (score, 0)
                self.best_score = score
                self._session_peak = max(self._session_peak, score)
                self._log(f"[AF][WARM] in focus zone ({score:.1f}≥{warm_min:.0f}, "
                          f"ref_peak={self._warm_ref_peak:.1f}) → skip probe/SEEK")
                peak_ref = max(self._session_peak, score)
                if score >= peak_ref * PASS2_SKIP_CLIMB_FRAC:
                    with self._lock:
                        self.state = AutofocusState.FINE_TUNE
                        self._prev_score = score
                        self._best_score = score
                        self._init_fine_sweep()
                    self._notify()
                    self._log("[AF] State -> FINE_TUNE (warm start)")
                    return
                self._begin_climb(score)
                return

        if not self._coarse_dir_locked:
            if n == 1:
                self._log(f"[AF][COARSE] baseline={score:.1f} @0 → probe +{probe} (SyncZ)")
                self._coarse_pos = probe
                self._sync_z_move_units(probe, self._speed_for_move(score), forward=True)
                return
            if n == 2:
                self._log(f"[AF][COARSE] +{probe} score={score:.1f} → probe -{probe} (via -{2*probe})")
                self._coarse_pos = -probe
                self._sync_z_move_units(2 * probe, self._speed_for_move(score), forward=False)
                return
            base = self._coarse_scan[0][0]
            fwd = self._coarse_scan[1][0]
            rev = score
            self._coarse_dir_locked = True
            self._coarse_drop_count = 0
            candidates = [(base, 0), (fwd, probe), (rev, -probe)]
            win_score, win_pos = max(candidates, key=lambda t: t[0])
            self._coarse_best = (win_score, win_pos)
            self.best_score = win_score
            self._session_peak = max(self._session_peak, win_score)
            delta = win_pos - self._coarse_pos
            self._coarse_dir = self._hunt_direction(base, fwd, rev)
            self._log(f"[AF][COARSE] pick pos={win_pos} score={win_score:.1f} "
                      f"(base={base:.1f} +{probe}={fwd:.1f} -{probe}={rev:.1f}) "
                      f"dir={self._coarse_dir:+d}")
            if delta != 0:
                self._coarse_pos = win_pos
                self._sync_z_move_units(abs(delta), COARSE_SPEED, forward=(delta > 0))
                self._coarse_just_probed = True
                return
            # 已在最佳探測點:焦區內直接 CLIMB,否則 SEEK 粗掃找焦區
            if self._in_focus_zone(win_score):
                self._begin_climb(win_score)
            else:
                self._begin_seek()
            return

        if self._coarse_just_probed:
            self._coarse_just_probed = False
            if self._in_focus_zone(score):
                peak_ref = max(self._session_peak, self._climb_peak, score)
                if (self._pass_idx > 1 and peak_ref > FOCUS_GOOD_MIN
                        and score >= peak_ref * PASS2_SKIP_CLIMB_FRAC):
                    self._coarse_best = (score, self._coarse_pos)
                    self.best_score = score
                    self._log(f"[AF] pass2 near peak ({score:.1f}≥{peak_ref * PASS2_SKIP_CLIMB_FRAC:.1f}) "
                              f"→ skip CLIMB, FINE")
                    with self._lock:
                        self.state = AutofocusState.FINE_TUNE
                        self._prev_score = score
                        self._best_score = score
                        self._init_fine_sweep()
                    self._notify()
                    self._log("[AF] State -> FINE_TUNE")
                    return
                self._begin_climb(score)
            else:
                self._begin_seek()
            return

        if self._seek_active:
            if self._move_in_progress:
                return
            self._do_seek(score)
            return

        if self._climb_active:
            if self._move_in_progress:
                return
            self._do_climb(score)
            return

        # 後援(理論上不會到):無模式時直接收尾
        self._finish_coarse("no active coarse mode")

    # ── SEEK:粗掃找對焦山丘(live,進焦區即停)────────────────────────────────
    def _begin_seek(self):
        self._seek_active = True
        self._seek_found = False
        self._seek_passed_peak = False
        self._climb_active = False
        if self._coarse_dir == 0:
            self._coarse_dir = -1
        self._seek_start_score = float(self._last_ctrl_score or 0.0)
        self._seek_chunk_remaining = int(SEEK_SWEEP_UNITS)
        self._seek_live_t0 = time.time()
        self._seek_live_s0 = self._seek_start_score
        self._log(f"[AF][SEEK] sweep up to {SEEK_SWEEP_UNITS} units "
                  f"(chunk={SEEK_LIVE_CHUNK_UNITS}) dir={self._coarse_dir:+d} "
                  f"(find focus zone ≥{FOCUS_GOOD_MIN}, start={self._seek_start_score:.1f})")
        self._seek_launch_chunk()

    def _seek_launch_chunk(self):
        """LIVE SEEK 分塊移動:每塊較短,進焦區時煞車延遲更小。"""
        if self._seek_chunk_remaining <= 0:
            return
        ref = max(float(self._live_peak or 0), float(self._last_ctrl_score or 0))
        chunk = min(self._adaptive_seek_chunk(ref), self._seek_chunk_remaining)
        speed = self._speed_for_move(ref)
        self._seek_chunk_remaining -= chunk
        self._coarse_pos += self._coarse_dir * chunk
        slope = self._live_score_slope()
        sl_txt = f" slope={slope:.1f}/s" if slope is not None else ""
        self._log(f"[AF][SEEK] chunk={chunk} spd={speed} score={ref:.1f}{sl_txt}")
        self._sync_z_move_units(chunk, speed, forward=(self._coarse_dir > 0), live=True)

    def _seek_continue(self, span: int, reason: str):
        """以目前 _coarse_dir 再掃一段(span units,封頂於 SEEK_MAX_SPAN)。"""
        span = int(min(span, SEEK_MAX_SPAN))
        self._log(f"[AF][SEEK] {reason} → sweep dir={self._coarse_dir:+d} span={span} "
                  f"(try {self._seek_tries})")
        self._seek_chunk_remaining = span
        self._seek_launch_chunk()

    def _do_seek(self, score: float):
        # 0) 本段 SEEK 還有剩餘 chunk 且尚未進焦區 → 繼續下一塊(不等整段 75 步跑完)
        if (self._seek_active and not self._seek_found
                and not self._seek_passed_peak
                and getattr(self, "_seek_chunk_remaining", 0) > 0):
            self._seek_launch_chunk()
            return
        # 1) 真正進入焦區:以「現在這點」當新原點,改用停步量測爬頂
        if self._seek_found or self._in_focus_zone(score):
            self._seek_active = False
            self._coarse_pos = 0
            self._log(f"[AF][SEEK] focus zone reached score={score:.1f} → CLIMB (reset pos origin)")
            self._begin_climb(score)
            return
        # 2) 低對比場景已通過山丘(分數先升後落):折返方向交 CLIMB 精修
        if self._seek_passed_peak:
            self._seek_active = False
            self._seek_passed_peak = False
            self._coarse_pos = 0
            self._coarse_dir *= -1   # 已越過山丘 → 回頭朝山丘方向
            self._log(f"[AF][SEEK] passed peak (live_peak={self._live_peak:.1f}) "
                      f"→ CLIMB back dir={self._coarse_dir:+d} (reset pos origin)")
            self._begin_climb(score)
            return

        self._seek_tries += 1
        if self._seek_tries >= SEEK_MAX_SWEEPS:
            self._log("[AF][SEEK] sweeps exhausted → finish at best")
            self._finish_coarse("seek exhausted")
            return

        # 3) 本段掃完仍未進焦區 → 依「段末分數 vs 段首分數」決定同向續掃 or 反向。
        #    ★關鍵:用段末分數(end),不可用 live_peak。開頭若有瞬時假峰(如 4→10→掉回 1.5),
        #      live_peak=10 會騙過方向判斷讓它往錯方向一直走;段末分數 1.5 < 段首 4 → 立即反向才正確。
        start = self._seek_start_score
        end = float(score)
        rising = (end - start >= SEEK_RISE_MIN) or (start > 0.5 and end >= start * SEEK_RISE_RATIO)
        if rising:
            # 段末仍高於段首 = 朝焦點爬升中 → 繼續同向
            self._seek_start_score = end
            self._seek_continue(SEEK_SWEEP_UNITS, f"still rising ({start:.1f}→{end:.1f})")
            return
        # 段末已回落 = 方向錯誤(或越過小突起)→ 反向。反向需越過原點+探另一側,span 較大但封頂
        self._coarse_dir *= -1
        self._seek_start_score = end
        self._seek_continue(SEEK_SWEEP_UNITS * 2, f"declined ({start:.1f}→{end:.1f}); reverse")

    # ── CLIMB:停步量測式梯度爬山,遲滯判峰(精準定位山頂)──────────────────────
    def _begin_climb(self, score: float):
        self._climb_active = True
        self._seek_active = False
        self._coarse_hunt_mode = False
        self._climb_peak = score
        self._climb_peak_pos = self._coarse_pos
        self._climb_drop = 0
        self._climb_prev_score = None
        self._climb_prev_units = 0
        self._coarse_best = (score, self._coarse_pos)
        self.best_score = max(self.best_score, score)
        self._session_peak = max(self._session_peak, score)
        if self._coarse_dir == 0:
            self._coarse_dir = -1
        self._log(f"[AF][CLIMB] start pos={self._coarse_pos} score={score:.1f} "
                  f"dir={self._coarse_dir:+d}")

    def _climb_step_units(self, score: float, slope) -> int:
        """依即時斜率決定步距。★實測對焦峰是「窄脊」:從峰頂往外 ±4~8 粗格就掉 50~100 分,
        大步(8)會一腳跨過真正山頂、落在低 4~8 格的肩部(就是第一/三次只到 310/219 的主因)。
        策略:一旦進入焦區(score≥FOCUS_GOOD_MIN)就強制小步密集取樣,嚴禁跨過窄峰;
        只有在仍模糊的接近階段才允許較大步快走。"""
        in_focus = score >= FOCUS_GOOD_MIN
        if in_focus:
            if slope is None:
                return 3
            if slope > 25.0:
                return 2   # 陡升區(數百~上千):縮步防過衝
            if slope > 8.0:
                return 3
            if slope > 2.0:
                return 2
            return 1
        # 仍模糊(SEEK 交棒後尚未達焦區):斜率越大步距越大(自適應快走)
        if slope is None:
            return 5
        if slope > 20.0:
            return 8
        if slope > 6.0:
            return 6
        if slope > 2.0:
            return 4
        if slope > CLIMB_RISE_EPS:
            return 2
        return 1

    def _do_climb(self, score: float):
        # 停穩量測 → 位置可靠,更新沿途 running peak 與其精準位置
        if score > self._climb_peak:
            self._climb_peak = score
            self._climb_peak_pos = self._coarse_pos
            self._climb_drop = 0
        elif (self._climb_peak >= CLIMB_MIN_USABLE
              and score < self._climb_peak * (1.0 - CLIMB_DROP_FRAC)):
            self._climb_drop += 1
        else:
            self._climb_drop = 0
        if score > self._coarse_best[0]:
            self._coarse_best = (score, self._coarse_pos)
            self.best_score = score
        self._session_peak = max(self._session_peak, score)

        # 遲滯確認過峰 → 回到精準峰值位置
        if self._climb_drop >= CLIMB_DROP_CONFIRM:
            self._coarse_best = (self._climb_peak, self._climb_peak_pos)
            self.best_score = self._climb_peak
            self._climb_active = False
            self._last_climb_dir = self._coarse_dir
            self._log(f"[AF][CLIMB] passed summit peak={self._climb_peak:.1f}"
                      f"@{self._climb_peak_pos} now={score:.1f} → PEAK_RETURN")
            self._finish_coarse("climb passed summit")
            return
        if len(self._coarse_scan) >= COARSE_SCAN_STEPS:
            self._coarse_best = (self._climb_peak, self._climb_peak_pos)
            self._climb_active = False
            self._finish_coarse("climb scan limit")
            return

        prev = self._climb_prev_score
        slope = None if prev is None else (score - prev) / max(1, self._climb_prev_units)
        if (CLIMB_ZERO_SLOPE_STOP and slope is not None and slope <= 0
                and self._climb_peak >= CLIMB_MIN_USABLE
                and score >= self._climb_peak * CLIMB_ZERO_SLOPE_FRAC):
            self._coarse_best = (self._climb_peak, self._climb_peak_pos)
            self.best_score = self._climb_peak
            self._climb_active = False
            self._last_climb_dir = self._coarse_dir
            self._log(f"[AF][CLIMB] slope≤0 near peak ({score:.1f}≈{self._climb_peak:.1f}) "
                      f"→ PEAK_RETURN (early stop)")
            self._finish_coarse("climb zero-slope stop")
            return
        units = self._climb_step_units(score, slope)
        speed = self._adaptive_speed(score)
        self._climb_prev_score = score
        self._climb_prev_units = units
        self._log(f"[AF][CLIMB] pos={self._coarse_pos} score={score:.1f} "
                  f"peak={self._climb_peak:.1f}@{self._climb_peak_pos} "
                  f"slope={'NA' if slope is None else f'{slope:.2f}'} step={units} "
                  f"drop={self._climb_drop} dir={self._coarse_dir:+d}")
        self._coarse_pos += self._coarse_dir * units
        self._sync_z_move_units(units, speed, forward=(self._coarse_dir > 0))

    def _finish_coarse(self, reason: str):
        """粗調結束:停止 live 移動,進 PEAK_RETURN。
        ★ PEAK_RETURN 會往回走並「沿途停步量測」,落在真正實測最高分的位置
          (CLIMB 大步可能跨過峰值,記錄點不一定是真峰;往回走時再精準定位)。"""
        best_score, best_pos = self._coarse_best
        self._abort_live_move("")
        self._peak_return_target = int(best_pos)
        self._peak_return_settle = None
        self._peak_return_relocating = False
        self._pr_phase = 0   # 0=退到峰值另一側(undershoot),1=同向單向逼近峰值,2=settle
        self._pr_phase1_steps = 0
        self._pr_committed = False
        self._pr_nominal_pos = int(best_pos)
        # 往回走沿途追蹤的真實最高分(以停穩量測為準)
        self._pr_best_score = best_score
        self._pr_best_pos = int(best_pos)
        self._log(f"[AF][COARSE] {reason}: peak={best_score:.1f} @pos={best_pos} "
                  f"current={self._coarse_pos} dir={self._coarse_dir:+d} → PEAK_RETURN (anti-backlash 單向逼近)")
        with self._lock:
            self.state = AutofocusState.PEAK_RETURN
        self._notify()

    def _do_peak_return(self, score: float):
        """過峰後以 anti-backlash 單向逼近回到峰值:
          phase0:先退到峰值「另一側」(undershoot = target - dir*B),純定位不採信分數;
          phase1:以 CLIMB 量峰時的同方向(+dir)單向進到 target,最終落點齒輪受力與量峰一致;
          phase2:停穩 settle 後進微調。如此可重現 CLIMB 看到的峰值,消除反向空程誤差。"""
        d = self._coarse_dir if self._coarse_dir != 0 else 1
        target = self._peak_return_target
        chunk_cap = 3   # 重定位用,略大於 FINE_MAX_UNITS 以省時(最終落點仍精準)

        # phase0:退到峰值下風側(undershoot),把反向空程一次吃在這裡(此處分數不可信,不採用)
        if self._pr_phase == 0:
            undershoot = target - d * BACKLASH_TAKEUP_UNITS
            if self._coarse_pos != undershoot:
                delta = undershoot - self._coarse_pos
                chunk = max(-chunk_cap, min(chunk_cap, delta))
                self._log(f"[AF][PEAK-RETURN] phase0 undershoot pos={self._coarse_pos}→{undershoot} "
                          f"chunk={chunk:+d} (target={target} dir={d:+d})")
                self._coarse_pos += chunk
                self._sync_z_move_units(abs(chunk), COARSE_SPEED, forward=(chunk > 0))
                return
            self._pr_phase = 1   # 已到下風側,改單向逼近

        # phase1:以 +dir 單向逼近 target;沿途若發現更高分 → 承諾真峰,不再回頭走向 nominal
        if self._pr_phase == 1:
            self._pr_phase1_steps += 1
            if score > self._pr_best_score:
                self._pr_best_score = score
                self._pr_best_pos = self._coarse_pos
            # 真峰位置與 CLIMB 名義點不同 → 承諾真峰,不再回頭走向 nominal
            if (not self._pr_committed
                    and self._pr_best_pos != self._pr_nominal_pos
                    and self._pr_best_score >= self._climb_peak * 0.95):
                self._pr_committed = True
                self._peak_return_target = int(self._pr_best_pos)
                self._log(f"[AF][PEAK-RETURN] commit true peak pos={self._pr_best_pos} "
                          f"score={self._pr_best_score:.1f} (nominal={self._pr_nominal_pos})")
            target = int(self._peak_return_target)
            # 安全閥:步數用盡 → 強制以目前最佳進 settle
            if self._pr_phase1_steps >= PEAK_RETURN_MAX_PHASE1_STEPS:
                land_pos = int(self._pr_best_pos)
                land_score = self._pr_best_score
                self._coarse_pos = land_pos
                self._pr_phase = 2
                self._peak_return_settle = BRACKET_SETTLE_EVALS
                self._coarse_best = (land_score, land_pos)
                self.best_score = max(self.best_score, land_score)
                self._log(f"[AF][PEAK-RETURN] phase1 step limit → land @{land_pos} "
                          f"score={land_score:.1f}", echo=False)
                return
            if self._coarse_pos != target:
                delta = target - self._coarse_pos
                chunk = max(-chunk_cap, min(chunk_cap, delta))
                self._log(f"[AF][PEAK-RETURN] phase1 approach pos={self._coarse_pos}→{target} "
                          f"chunk={chunk:+d} best={self._pr_best_score:.1f}@{self._pr_best_pos}")
                self._coarse_pos += chunk
                self._sync_z_move_units(abs(chunk), COARSE_SPEED, forward=(chunk > 0))
                return
            land_score = max(score, self._pr_best_score)
            land_pos = int(self._pr_best_pos) if self._pr_best_score >= score else self._coarse_pos
            self._coarse_pos = land_pos
            self._pr_phase = 2
            self._peak_return_settle = BRACKET_SETTLE_EVALS
            self._coarse_best = (land_score, land_pos)
            self.best_score = max(self.best_score, land_score)
            self._log(f"[AF][PEAK-RETURN] arrived peak pos={land_pos} score={land_score:.1f} "
                      f"(anti-backlash+true-peak, settle {BRACKET_SETTLE_EVALS})", echo=False)
            return

        # phase2:停穩 settle,取最高
        if self._peak_return_settle > 0:
            self._peak_return_settle -= 1
            if score > self._coarse_best[0]:
                self._coarse_best = (score, self._coarse_pos)
                self.best_score = score
            return
        self._coarse_to_next(self._coarse_best[0])

    def _retry_peak_return(self):
        """落點驗證失敗:不重跑整趟(CLIMB/SEEK/probe),只重新 PEAK_RETURN 到 CLIMB 真峰。"""
        target = int(self._climb_peak_pos)
        self._peak_return_target = target
        self._peak_return_settle = None
        self._pr_phase = 0
        self._pr_phase1_steps = 0
        self._pr_committed = False
        self._pr_nominal_pos = target
        self._pr_best_score = self._climb_peak
        self._pr_best_pos = target
        self._coarse_dir = getattr(self, "_last_climb_dir", self._coarse_dir) or 1
        with self._lock:
            self.state = AutofocusState.PEAK_RETURN
        self._log(f"[AF] 落點重定位 → PEAK_RETURN @{target} "
                  f"(climb_peak={self._climb_peak:.1f},輕量重試免 probe)")
        self._notify()

    def _begin_next_pass(self, best_score: float, *, skip_probe: bool = True):
        """進入下一趟對焦(精修趟)。保留目前物理位置、log、session_peak 與 enabled,
        只重置粗調/SEEK/CLIMB/PEAK_RETURN/FINE 狀態,讓下一幀以全新 baseline 重新探測。
        因起點已在焦區,探測後會直接走 CLIMB(免 SEEK),移動極短、反向少 → 抵銷齒隙。"""
        with self._lock:
            self._pass_idx += 1
            self.state = AutofocusState.COARSE_SEARCH
            self._coarse_scan.clear()
            self._coarse_pos = 0
            self._coarse_best = (best_score, 0)
            self._coarse_drop_count = 0
            if skip_probe and best_score >= FOCUS_GOOD_MIN:
                # 已在焦區:跳過 ±probe 三點探測(省 3 次馬達往返),直接 CLIMB
                self._coarse_dir = getattr(self, "_last_climb_dir", 1) or 1
                self._coarse_dir_locked = True
                self._coarse_just_probed = True
                self._coarse_scan = [(best_score, 0)]
            else:
                self._coarse_dir = 1
                self._coarse_dir_locked = False
                self._coarse_just_probed = False
            self._coarse_probe_units = COARSE_PROBE_UNITS
            self._coarse_hunt_mode = False
            self._score_ema = None
            self._eval_buf.clear()
            self._seek_active = False
            self._seek_found = False
            self._seek_passed_peak = False
            self._seek_start_score = 0.0
            self._seek_tries = 0
            self._climb_active = False
            self._climb_peak = 0.0
            self._climb_peak_pos = 0
            self._climb_drop = 0
            self._climb_prev_score = None
            self._climb_prev_units = 0
            self._peak_return_target = 0
            self._peak_return_settle = None
            self._peak_return_relocating = False
            self._pr_phase = 0
            self._pr_phase1_steps = 0
            self._pr_committed = False
            self._pr_nominal_pos = 0
            self._pr_best_score = 0.0
            self._pr_best_pos = 0
            self._fine_iter = 0
            self._fine_sweep_offsets = []
            self._fine_sweep_idx = 0
            self._fine_samples = {}
            self._fine_offset_buf = []
        self._log(f"[AF] ===== PASS {self._pass_idx}/{self._passes_total} (精修) start — "
                  f"pass1 粗定位 best={best_score:.1f},自近焦處重新精對 =====")
        self._notify()

    def _coarse_to_next(self, best_score: float):
        """粗調收斂後的共用轉場:依設定進 BRACKET / 微調 / 直接 DONE。"""
        # 仍在模糊區且 SEEK 嘗試未用盡 → 再粗掃一次找焦區(避免卡住)
        if best_score < FOCUS_GOOD_MIN and self._seek_tries < SEEK_MAX_SWEEPS:
            self._log(f"[AF] coarse ended blur ({best_score:.1f}) → re-SEEK")
            with self._lock:
                self.state = AutofocusState.COARSE_SEARCH
            self._begin_seek()
            self._notify()
            return

        # ★ 落點自我驗證:抵達分數明顯低於 CLIMB 實測峰值 → 這趟踩偏(齒隙未吃乾淨/單幀雜訊),
        #   自動補一趟精修(從近焦處重新對,移動極短)。直接修掉「第一次偏、第二次才回來」。
        if (self._climb_peak > FOCUS_GOOD_MIN
                and best_score < self._climb_peak * LANDING_VERIFY_FRAC
                and self._landing_retries < LANDING_MAX_RETRIES):
            self._landing_retries += 1
            self._log(f"[AF] 落點驗證未過 arrived={best_score:.1f} < "
                      f"climb_peak={self._climb_peak:.1f}×{LANDING_VERIFY_FRAC:.2f}"
                      f"={self._climb_peak * LANDING_VERIFY_FRAC:.1f} "
                      f"→ 輕量重定位 (retry {self._landing_retries}/{LANDING_MAX_RETRIES})")
            self._retry_peak_return()
            return

        # ★ 融合式兩段:第 1 趟(初始化)粗定位完成且已進焦區 → 跳過 FINE,直接開第 2 趟精修。
        #   第 1 趟把鏡頭帶到峰值附近;第 2 趟從近焦處重新對(免 SEEK、移動極短),
        #   最終落點的反向行程很小 → 齒隙誤差極小,可穩定落在真峰(這就是「第二次才準」的原理)。
        if self._pass_idx < self._passes_total and best_score >= FOCUS_GOOD_MIN:
            self._begin_next_pass(best_score)
            return
        if ENABLE_BRACKET:
            with self._lock:
                self.state = AutofocusState.BRACKET
                self._prev_score = best_score
                self._best_score = best_score
                self._init_bracket()
            self._notify()
            self._log("[AF] State -> BRACKET (±δ oscillate around peak)")
            return
        if not ENABLE_FINE_TUNE:
            if not ENABLE_SECOND_PASS:
                with self._lock:
                    self.state = AutofocusState.DONE
                    self.enabled = False
                    self._best_score = best_score
                self._stop_all_motors()
                self._latency_pending = False
                self._notify()
                self._log_done_summary(best_score, "coarse done, no fine/second-pass")
                return
            # second-pass:在粗調最佳點附近做 ±1 小幅探測校正
            with self._lock:
                self.state = AutofocusState.FINE_TUNE
                self._prev_score = best_score
                self._best_score = best_score
                self._direction = 1
                self._no_improve_count = 0
                self._init_second_pass()
            self._notify()
            self._log("[AF] State -> FINE_TUNE (second pass)")
            return
        with self._lock:
            self.state = AutofocusState.FINE_TUNE
            self._prev_score = best_score
            self._best_score = best_score
            self._direction = 1
            self._no_improve_count = 0
            self._init_fine_sweep()
        self._notify()
        self._log("[AF] State -> FINE_TUNE")

    # ── 峰值附近 ±δ 來回掃描(BRACKET)────────────────────────────────────────

    def _init_bracket(self):
        self._bracket_delta_i = 0
        self._bracket_step = 0
        self._bracket_anchor_pos = self._coarse_pos
        self._bracket_samples = {}
        self._bracket_best_score = self._coarse_best[0]
        self._bracket_best_pos = self._coarse_pos
        self._bracket_warmup_evals = BRACKET_SETTLE_EVALS
        self._bracket_peak_confirmed = False
        self._bracket_final_settle = None
        self._log(f"[AF][BRACKET] anchor pos={self._bracket_anchor_pos} "
                  f"score={self._bracket_best_score:.1f} deltas={BRACKET_DELTAS} "
                  f"(settle {BRACKET_SETTLE_EVALS} evals before probe)")

    def _bracket_goto(self, target_pos: int, speed: int) -> bool:
        """SyncZ 移動 toward target_pos,每次最多 BRACKET_MAX_CHUNK 步。回傳 True=已到達。"""
        delta = target_pos - self._coarse_pos
        if delta == 0:
            self._bracket_goto_target = None
            return True
        chunk = max(-BRACKET_MAX_CHUNK, min(BRACKET_MAX_CHUNK, delta))
        self._coarse_pos += chunk
        self._sync_z_move_units(abs(chunk), speed, forward=(chunk > 0))
        if self._coarse_pos == target_pos:
            self._bracket_goto_target = None
            self._bracket_just_arrived = True
            return True
        self._bracket_goto_target = target_pos
        return False

    def _do_bracket(self, score: float):
        """在粗調最佳點附近: 中心 → +δ → 回中心 → -δ → 回中心;δ 逐級縮小。雙側都更差才提早停。"""
        if self._bracket_delta_i >= len(BRACKET_DELTAS):
            self._finish_bracket()
            return

        if self._bracket_warmup_evals > 0:
            self._bracket_warmup_evals -= 1
            self._log(f"[AF][BRACKET] settle wait ({score:.1f}) "
                      f"{BRACKET_SETTLE_EVALS - self._bracket_warmup_evals}/"
                      f"{BRACKET_SETTLE_EVALS}", echo=False)
            return

        d = BRACKET_DELTAS[self._bracket_delta_i]
        spd = self._adaptive_speed(score)
        anchor = self._bracket_anchor_pos

        # 分段移動中: 每 eval 最多走 BRACKET_MAX_CHUNK,未到達則不量測
        if self._bracket_goto_target is not None:
            self._bracket_goto(self._bracket_goto_target, spd)
            return
        if getattr(self, "_bracket_just_arrived", False):
            self._bracket_just_arrived = False
            return  # 到達後多等一 eval 讓影像穩定

        # 每輪 δ 開始前,先確保在 anchor
        if self._bracket_step == 0 and self._coarse_pos != anchor:
            self._log(f"[AF][BRACKET] δ={d} return to anchor {anchor} (now {self._coarse_pos})")
            self._bracket_goto(anchor, spd)
            return

        if self._bracket_step == 0:
            self._bracket_samples["c"] = score
            if score > self._bracket_best_score:
                self._bracket_best_score = score
                self._bracket_best_pos = self._coarse_pos
            self._log(f"[AF][BRACKET] δ={d} center={score:.1f} → probe +{d}")
            self._bracket_step = 1
            self._bracket_goto(anchor + d, spd)
            return

        if self._bracket_step == 1:
            self._bracket_samples["+"] = score
            if score > self._bracket_best_score:
                self._bracket_best_score = score
                self._bracket_best_pos = self._coarse_pos
            self._log(f"[AF][BRACKET] δ={d} +side={score:.1f} → return to anchor")
            self._bracket_step = 2
            self._bracket_goto(anchor, spd)
            return

        if self._bracket_step == 2:
            self._log(f"[AF][BRACKET] δ={d} at anchor → probe -{d}")
            self._bracket_step = 3
            self._bracket_goto(anchor - d, spd)
            return

        if self._bracket_step == 3:
            self._bracket_samples["-"] = score
            if score > self._bracket_best_score:
                self._bracket_best_score = score
                self._bracket_best_pos = self._coarse_pos
            c = self._bracket_samples.get("c", 0.0)
            p = self._bracket_samples.get("+", 0.0)
            m = score
            self._log(f"[AF][BRACKET] δ={d} c={c:.0f} +={p:.0f} -={m:.0f} "
                      f"best={self._bracket_best_score:.1f}@pos={self._bracket_best_pos}")
            self._bracket_step = 4
            self._bracket_goto(self._bracket_best_pos, spd)
            return

        if self._bracket_step == 4:
            if self._bracket_goto_target is not None:
                return  # 仍分段移向本輪最佳點
            # 已回到本輪最佳點,決定下一輪
            self._coarse_best = (self._bracket_best_score, self._bracket_best_pos)
            self.best_score = self._bracket_best_score
            self._bracket_anchor_pos = self._bracket_best_pos
            c = self._bracket_samples.get("c", 0.0)
            p = self._bracket_samples.get("+", 0.0)
            m = self._bracket_samples.get("-", 0.0)
            peak_ok = self._both_neighbors_worse(c, m, p)
            self._bracket_delta_i += 1
            self._bracket_step = 0
            self._bracket_samples = {}
            if peak_ok:
                self._bracket_peak_confirmed = True
                self._log(f"[AF][BRACKET] both sides worse than center → peak confirmed "
                          f"(best={self._bracket_best_score:.1f}@pos={self._bracket_best_pos})")
                self._finish_bracket()
            elif self._bracket_delta_i >= len(BRACKET_DELTAS):
                self._finish_bracket()
            return

    def _finish_bracket(self):
        """BRACKET 完成 → 回到最佳點 → FINE 或 DONE。"""
        if self._bracket_goto_target is not None:
            self._bracket_goto(self._bracket_best_pos, COARSE_SPEED)
            return
        if self._bracket_just_arrived:
            self._bracket_just_arrived = False
            return
        if self._coarse_pos != self._bracket_best_pos:
            delta = self._bracket_best_pos - self._coarse_pos
            self._log(f"[AF][BRACKET] final return to best pos {self._bracket_best_pos} (Δ={delta})")
            self._bracket_goto(self._bracket_best_pos, COARSE_SPEED)
            return
        if self._bracket_final_settle is None:
            self._bracket_final_settle = BRACKET_SETTLE_EVALS
            self._log(f"[AF][BRACKET] at best pos={self._bracket_best_pos}, "
                      f"settle {BRACKET_SETTLE_EVALS} evals before finish", echo=False)
            return
        if self._bracket_final_settle > 0:
            self._bracket_final_settle -= 1
            return
        self._bracket_final_settle = None
        self._coarse_best = (self._bracket_best_score, self._bracket_best_pos)
        self.best_score = self._bracket_best_score
        if SKIP_FINE_IF_BRACKET_PEAK and self._bracket_peak_confirmed:
            with self._lock:
                self.state = AutofocusState.DONE
                self.enabled = False
            self._stop_all_motors()
            self._notify()
            self._log_done_summary(self._bracket_best_score,
                                   "bracket peak confirmed (skip fine)")
            return
        if not ENABLE_FINE_TUNE:
            with self._lock:
                self.state = AutofocusState.DONE
                self.enabled = False
            self._stop_all_motors()
            self._notify()
            self._log_done_summary(self._bracket_best_score, "bracket done")
            return
        with self._lock:
            self.state = AutofocusState.FINE_TUNE
            self._prev_score = self._bracket_best_score
            self._best_score = self._bracket_best_score
            self._init_fine_sweep()
        self._notify()
        self._log(f"[AF] State -> FINE_TUNE (after bracket best={self._bracket_best_score:.1f})")

    # ── 內部：微調 (V1 小旋鈕) ──────────────────────────────────────────────

    def _init_fine_sweep(self):
        # Start from offset=0 (current), then +1, -1, +2, -2, ...
        r = int(FINE_SWEEP_RANGE_STEPS)
        offsets = [0]
        for k in range(1, r + 1):
            offsets.append(+k)
            offsets.append(-k)
        self._fine_sweep_offsets = offsets
        self._fine_sweep_idx = 0
        # ★★ 關鍵修正:微調 best 必須用「微調自己量到的分數」起算,不能用粗調分數 self._best_score。
        #   粗調峰值(如 1793)是在『退回前』那個物理位置量的;退回時有齒隙(backlash),
        #   退回後的 offset 0 實際只剩 ~652。若把 best 種成 1793,微調量到的 652/1339/1740
        #   永遠贏不過 1793 → 最後竟然停回最模糊的 offset 0(652)。這正是「對焦完成還很模糊」的元凶。
        #   改成 -inf,讓 offset 0 的真實量測直接當起點,之後誰真的最清晰就停在誰。
        self._fine_sweep_best_score = float("-inf")
        self._fine_sweep_best_offset = 0
        self._fine_step_units = FINE_STEPS
        self._fine_speed = FINE_SPEED
        self._fine_apply_forward_scale = True
        self._fine_samples = {}
        self._fine_offset_buf = []
        print(f"[AF] Fine sweep init: offsets={len(offsets)} range=±{r} (FINE_STEPS={FINE_STEPS})")

    def _init_second_pass(self):
        r = int(SECOND_PASS_RANGE_STEPS)
        offsets = [0]
        for k in range(1, r + 1):
            offsets.append(+k)
            offsets.append(-k)
        self._fine_sweep_offsets = offsets
        self._fine_sweep_idx = 0
        self._fine_sweep_best_score = float("-inf")  # 同上:用微調自身量測起算,避免種入粗調分數
        self._fine_sweep_best_offset = 0
        self._fine_step_units = int(max(1, SECOND_PASS_STEP_UNITS))
        self._fine_speed = int(SECOND_PASS_SPEED)
        self._fine_apply_forward_scale = bool(SECOND_PASS_APPLY_FORWARD_SCALE)
        print(
            f"[AF] Second pass init: offsets={len(offsets)} range=±{r} "
            f"(step_units={self._fine_step_units}, speed={self._fine_speed})"
        )

    def _finish_fine_to_best(self, cur_offset):
        """微調收尾:回到掃描中分數最高的 offset,停止並收尾。
        最終回位一律從同一方向逼近(先回到 best,再多走一點點吃掉齒隙 backlash 後折返),
        讓最後落點更貼近真正的最佳點,避免方向翻轉造成的齒隙誤差導致『又失焦』。"""
        delta = self._fine_sweep_best_offset - cur_offset
        if delta != 0:
            forward = delta > 0
            steps = abs(delta) * self._fine_step_units
            self._log(f"[AF] Fine done. Returning to best offset "
                      f"{self._fine_sweep_best_offset} (delta {delta}).")
            self._motor_step(FINE_AXIS, steps, self._fine_speed,
                             forward=forward, apply_forward_scale=False)
        with self._lock:
            self.state = AutofocusState.DONE
            self.enabled = False
        self._stop_all_motors()
        self._latency_pending = False
        self._notify()
        self._log_done_summary(self._fine_sweep_best_score, "fine converged")

    def _maybe_extend_fine(self) -> bool:
        """若掃描中最佳 offset 落在目前範圍的邊界(±r_now),代表真峰可能在更外側,
        往該側追加一個 offset 繼續掃(夾在 FINE_MAX_RANGE_STEPS 內)。回傳是否有延伸。"""
        bo = self._fine_sweep_best_offset
        r_now = max(abs(o) for o in self._fine_sweep_offsets)
        if r_now >= FINE_MAX_RANGE_STEPS:
            return False
        if bo == r_now:
            self._fine_sweep_offsets.append(r_now + 1)
            self._log(f"[AF][FINE] best@+{bo} 在邊界 → 延伸掃描 +{r_now + 1}")
            return True
        if bo == -r_now:
            self._fine_sweep_offsets.append(-(r_now + 1))
            self._log(f"[AF][FINE] best@{bo} 在邊界 → 延伸掃描 -{r_now + 1}")
            return True
        return False

    def _do_fine(self, score: float):
        # Local sweep strategy:
        # - Evaluate current position (score)
        # - Move to next offset relative to the starting best position
        # - After visiting all offsets, go to best offset and stop

        if not self._fine_sweep_offsets:
            self._init_fine_sweep()

        # Current target offset we are sitting at
        cur_offset = self._fine_sweep_offsets[self._fine_sweep_idx]

        # ── 每個 offset 連取多幀,取中位數當「穩定分數」(壓單幀雜訊)────────────────
        self._fine_offset_buf.append(float(score))
        if len(self._fine_offset_buf) < FINE_FRAMES_PER_OFFSET:
            return   # 同一位置續取樣,先不動馬達

        # 完成一個 offset 量測 → 迭代計數(以 offset 為單位,非每幀)
        self._fine_iter += 1
        if self._fine_iter >= MAX_FINE_ITER:
            with self._lock:
                self.state = AutofocusState.DONE
                self.enabled = False
            self._stop_all_motors()
            self._latency_pending = False
            self._finish_and_return_to_best()
            self._notify()
            self._log_done_summary(self._best_score, f"fine iteration limit ({MAX_FINE_ITER})")
            return

        buf = sorted(self._fine_offset_buf)
        off_score = buf[len(buf) // 2]
        self._fine_offset_buf = []
        self._fine_samples[cur_offset] = off_score

        if off_score > self._fine_sweep_best_score:
            self._fine_sweep_best_score = off_score
            self._fine_sweep_best_offset = cur_offset
        self._best_score = max(self._best_score, off_score)
        self.best_score = self._best_score

        self._log(
            f"[AF][FINE] sweep idx={self._fine_sweep_idx}/{len(self._fine_sweep_offsets)-1} "
            f"offset={cur_offset} score={off_score:.1f} (median of {len(buf)}) "
            f"best={self._fine_sweep_best_score:.1f}@{self._fine_sweep_best_offset}",
            echo=False,
        )

        # ── 提早收斂(預設關閉)──────────────────────────────────────────────────
        r = abs(cur_offset)
        if FINE_EARLY_STOP and r >= 1 and cur_offset < 0 and abs(self._fine_sweep_best_offset) < r:
            self._log(f"[AF][FINE] early-stop: radius ±{r} 兩側都沒贏過 "
                      f"best@{self._fine_sweep_best_offset}({self._fine_sweep_best_score:.1f}) → 收斂")
            self._finish_fine_to_best(cur_offset)
            return

        # 掃完規劃的 offsets:若最佳點落在邊界,峰可能在更外側 → 自動延伸該側再掃
        if self._fine_sweep_idx >= len(self._fine_sweep_offsets) - 1:
            if not self._maybe_extend_fine():
                self._finish_fine_to_best(cur_offset)
                return

        # Move to next offset
        next_offset = self._fine_sweep_offsets[self._fine_sweep_idx + 1]
        delta = next_offset - cur_offset
        if delta != 0:
            forward = delta > 0
            steps = abs(delta) * self._fine_step_units
            print(f"[AF][FINE] move to next_offset={next_offset} (delta={delta}, steps={steps}, dir={'FWD' if forward else 'REV'})")
            self._motor_step(FINE_AXIS, steps, self._fine_speed, forward=forward, apply_forward_scale=self._fine_apply_forward_scale)
        self._fine_sweep_idx += 1

    # ── 內部：馬達輔助 ────────────────────────────────────────────────────────

    def _motor_step(self, axis: str, steps: int, speed: int, forward: bool, *, apply_forward_scale: bool = True):
        """
        傳送步進指令。
        若 mc 為 None 則模擬（列印指令）。
        """
        ref = self._last_raw_focus if self._last_raw_focus is not None else 0.0

        # IMPORTANT:
        # Use "scaled steps" (not scaled time) so FWD/REV distance stays symmetric.
        # Otherwise, coarse rewind can overshoot and fine sweep starts from the wrong center.
        steps_eff = int(max(1, steps))
        if forward and apply_forward_scale:
            steps_eff = int(max(1, round(steps_eff * FORWARD_MOVE_SCALE)))

        # 微調 / 小步: 限制單次步數並用較短 run_s(SyncZ V2+V3 仍同步)
        is_fine = self.state == AutofocusState.FINE_TUNE
        is_bracket = self.state == AutofocusState.BRACKET
        if not self._move_in_progress:
            self._motor_abort.clear()
        if is_fine:
            steps_eff = min(steps_eff, FINE_MAX_UNITS)
            min_run = FINE_MIN_RUN_SECONDS
        elif is_bracket:
            steps_eff = min(steps_eff, BRACKET_MAX_CHUNK)
            min_run = FINE_MIN_RUN_SECONDS
        else:
            min_run = MIN_RUN_SECONDS
        run_s = max(steps_eff * STEP_TIME, min_run)

        # Track fine position in effective step units (closer to physical distance)
        if axis == FINE_AXIS and self.state == AutofocusState.FINE_TUNE:
            self._fine_pos_steps += (steps_eff if forward else -steps_eff)

        direction = "FWD" if forward else "REV"
        self._move_count += 1

        if self.mc is None:
            # ★ 這是「馬達根本沒動」的頭號嫌疑：mc 為 None → 只是模擬,不會送任何指令
            self._log(f"[AF][MOVE {self._move_count}] *** SIM (mc is None) *** {axis} {direction} "
                      f"run {run_s:.3f}s steps={steps_eff}/{steps} speed={speed} — NO REAL MOTOR COMMAND")
            t0 = time.time()
            time.sleep(run_s)
            t1 = time.time()
            self._latency_ref_score = ref
            self._latency_motor_start = t0
            self._latency_motor_end = t1
            self._latency_motor_ms = (t1 - t0) * 1000.0
            self._latency_pending = True
            self._last_move_time = t1
            return
        route = "SyncZ(V2+V3)" if (self.sync_move_fn is not None and axis in (COARSE_AXIS, FINE_AXIS)) else f"direct({axis})"
        self._log(f"[AF][MOVE {self._move_count}] {axis} {direction} run {run_s:.3f}s "
                  f"steps={steps_eff}/{steps} speed={speed} route={route}")
        try:
            t0 = time.time()
            # 粗調/微調/bracket 的 Z 軸一律走 SyncZ(V2+V3 同步)
            if self.sync_move_fn is not None and axis in (COARSE_AXIS, FINE_AXIS):
                self.sync_move_fn(run_s, speed, forward)
            else:
                # Same as test_motor.py: SPD -> FWD/REV -> sleep -> STOP
                self.mc.run_for(axis, run_s, delay_us=speed, forward=forward)
            t1 = time.time()
            self._latency_ref_score = ref
            self._latency_motor_start = t0
            self._latency_motor_end = t1
            self._latency_motor_ms = (t1 - t0) * 1000.0
            self._latency_pending = True
            self._last_move_time = t1
            self._log(f"[AF][MOVE {self._move_count}] done ({self._latency_motor_ms:.0f}ms active)", echo=False)
        except Exception as e:
            self._log(f"[AF][WARN] Motor command FAILED on {axis} {direction}: {e!r}")

    def _stop_all_motors(self):
        if self.mc is None:
            return
        for axis in ("V2", "V3", COARSE_AXIS, FINE_AXIS):
            try:
                self.mc.stop(axis)
            except Exception:
                pass

    def _notify(self):
        if self.on_state_change:
            self.on_state_change(self.state, self._best_score)

    # ── 手動馬達控制（給 UI 按鈕使用）───────────────────────────────────────

    def manual_step(self, axis: str, steps: int, forward: bool, speed: int = 800):
        """UI 的手動微調按鈕直接呼叫這個。"""
        self._motor_step(axis, steps, speed, forward)
