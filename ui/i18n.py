"""介面中英切換 + 文字不超出框(0925)。

為什麼中文要「畫成圖片」:
  本機 Python 附的 Tk 沒有編進 Xft,只能用 X 伺服器的舊式點陣字型;實機桌面只有 GB2312 簡體字模,
  繁體字(對、動、開…)會缺字或變方塊(原作者在 _update_focus_graph 也註解過)。
  中文模式改用 PIL + Noto Sans CJK TC 把文字畫成透明背景的圖片貼在元件上;英文模式維持 Tk 原字型。
  不需要改動 Python 環境。

程式邏輯不受影響:
  元件的 text 永遠記住原本的英文;cget("text") / widget["text"] 讀到的仍是英文原文。

不超出框:
  元件排版後若「需要的寬度 > 分到的寬度」,從原字級往下縮(文字最小 6pt、圖片最小 8px),
  縮到最小仍放不下才截斷並加「…」。視窗大小改變時重新計算,空間變大會恢復原字級。
  有設 wraplength 的標籤改為自動換行,不縮字。

不翻譯:下拉選單的值(相機名稱、解析度等資料)、對話框、畫布上的小字(Tk 畫布無法畫中文)、
  [SEND]/[SIM] 等馬達指令除錯訊息。
"""

import json
import os
import re
import tkinter as tk
import tkinter.font as tkfont
import weakref
from collections import OrderedDict

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except Exception:          # 沒有 PIL 就只能用英文
    Image = None

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PREF_PATH = os.path.join(_ROOT_DIR, "_ui_prefs.json")
_FONT_CANDIDATES = {
    False: [("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0)],
    True: [("/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc", 3),
           ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 3),
           ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
           ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0)],
}
MIN_PT, MIN_PX = 6, 8
LANG = "zh"
_root = None
_registry = weakref.WeakSet()
_img_cache = OrderedDict()
_font_cache = {}
_fit_pending = set()

# ── 翻譯表(英文原文 → 繁體中文) ──────────────────────────────────────────────
ZH = {
    # 標題列
    "Microscope Visual Servo System": "顯微鏡視覺伺服系統",
    "Hide Motor Panel": "隱藏馬達面板", "Show Motor Panel": "顯示馬達面板",
    "Quit App": "結束程式", "Open Output Folder": "開啟輸出資料夾", "Fullscreen": "全螢幕",
    "READY": "就緒",
    # 相機
    "Camera": "相機", "Resolution": "解析度", "Release cam": "釋放相機", "Rescan": "重新掃描",
    "Connect": "連線", "Disconnect": "中斷連線",
    "> Capture / Record": "> 拍照 / 錄影", "v Capture / Record": "v 拍照 / 錄影",
    "Snap": "拍照", "Record": "錄影", "Stop Rec": "停止錄影", "Recording...": "錄影中…",
    # 自動對焦
    "> Autofocus (Z)": "> 自動對焦(Z)", "v Autofocus (Z)": "v 自動對焦(Z)",
    "Start autofocus": "開始自動對焦", "Stop autofocus": "停止自動對焦",
    "State:  --": "狀態:  --", "Best score:  --": "最佳分數:  --",
    "Live focus (peak = sharpest)": "即時銳利度(峰值 = 最清楚)",
    "Idle": "待機", "Coarse scan...": "粗掃中…", "Return to peak…": "回到峰值…",
    "Bracket ±δ…": "夾峰 ±δ…", "Fine tune...": "細調中…",
    # 對位流程
    "Align workflow": "對位流程",
    "1. Autofocus": "1. 自動對焦", "1. Start AF": "1. 開始對焦", "(use main window AF)": "(用主視窗的自動對焦)",
    "2. Detection": "2. 偵測", "2a Load": "2a 載入", "2 Start": "2 開始", "Stop": "停止", "Unload": "卸載",
    "Searching...": "搜尋中…", "Model not loaded": "模型未載入", "not loaded": "未載入",
    "RF-DETR not loaded yet": "RF-DETR 尚未載入",
    "3. Deskew": "3. 校正歪斜", "3a ROI": "3a 區域", "3b Dsk prv": "3b 校正預覽", "3c Lock": "3c 鎖定",
    "Deskew: --": "歪斜: --", "Deskew: collecting...": "歪斜:收集中…",
    "4. Center": "4. 置中", "4. Center now": "4. 立即置中",
    "Center: busy…": "置中:忙碌中…", "Center: done": "置中:完成", "Center: moving…": "置中:移動中…",
    "5. Centerlines": "5. 中線", "5. Measure": "5. 量測", "Centerline: —": "中線: —",
    "Sharp: --  |  AF: --": "銳利度: --  |  對焦: --",
    "Align settings": "對位設定", "Detector": "偵測器", "Model": "模型", "Class": "類別", "Conf": "信心",
    "Mode": "模式", "Mode: --": "模式: --", "Preset": "預設", "Step": "步數", "Cycles": "次數", "Y": "Y",
    "Seat side": "靠邊方向", "Backlash X": "X 齒隙", "Speed µs delay": "速度 µs 延遲", "(smaller = faster)": "(越小越快)",
    "Connect camera": "連線相機", "Disconnect camera": "中斷相機", "Connect motor": "連線馬達",
    "Measure backlash X": "量測 X 齒隙", "Measure backlash Y": "量測 Y 齒隙",
    "Live match (show score)": "即時比對(顯示分數)", "Stop match": "停止比對",
    "Repeatability test (press at L4)": "重複性測試(在 L4 按)",
    "Test result: not tested yet": "測試結果:尚未測試",
    "Test result: not tested yet\n(press Repeatability test above)": "測試結果:尚未測試\n(請按上方的重複性測試)",
    "Save session JSON": "儲存工作階段 JSON",
    "[OK] Apply settings (rebuild move engine)": "[OK] 套用設定(重建移動引擎)",
    "[OK] Record vec_a (here = L5)": "[OK] 記錄 vec_a(此處 = L5)",
    "[OK] Record vec_b (here = K4)": "[OK] 記錄 vec_b(此處 = K4)",
    "(1) Set here = L4 origin": "(1) 此處設為 L4 原點", "(2) Go to L5 estimate": "(2) 前往 L5 估計位置",
    "(3) Back to L4 origin": "(3) 回到 L4 原點", "(4) Go to K4 estimate": "(4) 前往 K4 估計位置",
    "From L4: X 0  Y 0": "距 L4:X 0  Y 0",
    "Live probe: no anchor (check focus/ROI or press 2 Start)": "即時探測:沒有錨點(請檢查對焦/區域,或按 2 開始)",
    "Anchor: nmos / dienumber (detection class, not a separate die label)": "錨點:nmos / dienumber(偵測類別,不是另外的晶粒標籤)",
    # 即時資訊 / MPU
    "> Live stats": "> 即時資訊", "v Live stats": "v 即時資訊",
    "FPS:  --": "FPS:  --", "Resolution:  --": "解析度:  --", "Focus score:  --": "銳利度:  --", "Rec time:  --": "錄影時間:  --",
    "> MPU Sensor": "> MPU 感測器", "v MPU Sensor": "v MPU 感測器", "Enable MPU Sensor": "啟用 MPU 感測器",
    "Pitch: -- | Roll: --": "俯仰: -- | 橫滾: --", "MPU Temp:  --": "MPU 溫度:  --",
    "Tilt log: starting...": "傾斜紀錄:啟動中…", "V1 tilt analysis: --": "V1 傾斜分析: --",
    "Auto-level while V1 runs (V3 fast Roll compensation)": "V1 運轉時自動調平(V3 快速補償橫滾)",
    "Joystick A0/A1 = V3 platform | V1 = W/S or V1 button (Remote)": "搖桿 A0/A1 = V3 平台 | V1 = W/S 或 V1 按鈕(遠端)",
    # 馬達面板
    "Speed (µs delay):": "速度(µs 延遲):", "Steps:": "步數:", "Apply speed": "套用速度",
    "Keyboard Hotkeys": "鍵盤快捷鍵", "Preset: Custom": "預設:自訂", "Preset: Fast (1)": "預設:快 (1)",
    "Preset: Medium (2)": "預設:中 (2)", "Preset: Slow (3)": "預設:慢 (3)", "Preset: Very Slow (4)": "預設:很慢 (4)",
    "Preset: Ultra Slow (5)": "預設:極慢 (5)",
    "Start Recording": "開始記錄", "Stop Recording": "停止記錄", "Reset Counters": "計數歸零", "Not Recording": "未記錄",
    "Lights:": "燈號:", "Red": "紅", "Yellow": "黃", "Green": "綠", "Buzzer": "蜂鳴器", "Off": "關", "Auto": "自動",
    "Mode:": "模式:", "Remote": "遠端", "Local": "本機", "Follow SW": "跟隨開關", "Limits:": "限位:", "On": "開",
    "REMOTE": "遠端",
    "Up": "上", "Dn": "下", "Set": "設定", "-Lim": "-限位", "+Lim": "+限位", "Stop Sync": "停止同步",
    "Sync Z (V2+V3)": "同步 Z(V2+V3)", "Open Wafer Align Test": "開啟晶圓對位測試", "[X] Close Wafer Align Test": "[X] 關閉晶圓對位測試",
    "A4 mode: LOCAL = joystick (V4/V5) + A0/A1 (V3)  |  REMOTE = joystick off (keyboard/UI unrestricted)":
        "A4 模式:本機 = 搖桿(V4/V5)+ A0/A1(V3) | 遠端 = 搖桿關閉(鍵盤/介面不受限)",
    "Motor Name": "馬達", "Keys": "按鍵", "Dir -": "方向 -", "Dir +": "方向 +", "Count / Dist": "計數 / 距離",
    "BL(st)": "齒隙(步)", "Limit Go": "限位移動",
    "V1 Coarse Z": "V1 粗調 Z", "V2 Fine Z": "V2 微調 Z", "V3 Stage Vert": "V3 載台升降", "V4 X-Axis": "V4 X 軸",
    "V5 Y-Axis": "V5 Y 軸", "Left": "左", "Right": "右", "Front": "前", "Back": "後",
    # 狀態列
    "* Camera disconnected": "* 相機未連線", "* Starting — connecting motor…": "* 啟動中 — 連線馬達…",
    "* Motor ready — sensor zeroing in background, keyboard control available now": "* 馬達就緒 — 感測器背景歸零中,可用鍵盤操作",
    "* Motor simulation mode": "* 馬達模擬模式", "* Motor panel hidden": "* 馬達面板已隱藏", "* Motor panel visible": "* 馬達面板已顯示",
    "* Align workflow ready (right sidebar)": "* 對位流程就緒(右側欄)", "* Counters reset": "* 計數已歸零",
    "* MPU stream turned ON": "* MPU 資料串流開啟", "* MPU stream turned OFF": "* MPU 資料串流關閉",
    "* Travel recording started": "* 開始記錄移動量", "* Travel recording stopped": "* 停止記錄移動量",
    "* Preview: full camera frame": "* 預覽:完整畫面", "No process was locking /dev/video*": "沒有程式占用 /dev/video*",
    "[!] E-STOP A2 - all motors stopped": "[!] 緊急停止 A2 — 所有馬達已停止",
    "[!] No MPU data detected; auto-disabled (check sensor connection)": "[!] 沒有 MPU 資料,已自動停用(請檢查感測器連線)",
    "[!] Firmware is outdated (needs REMOTE); please reflash mega.ino": "[!] 韌體太舊(需要 REMOTE 指令),請重新燒錄 mega.ino",
    "* Speed preset set to Fast (1)": "* 速度預設:快 (1)", "* Speed preset set to Medium (2)": "* 速度預設:中 (2)",
    "* Speed preset set to Slow (3)": "* 速度預設:慢 (3)", "* Speed preset set to Very Slow (4)": "* 速度預設:很慢 (4)",
    "* Speed preset set to Ultra Slow (5)": "* 速度預設:極慢 (5)",
    # 0925 新增的元件
    "Algorithm": "演算法", "Autotest ×5": "全自動測試 ×5", "Reset learned": "重設學習值", "Language": "語言",
    # 偵測狀態 / 控制模式
    "loading...": "載入中…", "loaded (idle)": "已載入(待命)", "detecting": "偵測中", "load failed": "載入失敗",
    "ready": "就緒", "* Control mode: reading...": "* 控制模式:讀取中…",
    "V1=W/S  V2=E/D  V3=R/F  V4=L/J  V5=K/I  SyncZ=Z/X": "V1=W/S  V2=E/D  V3=R/F  V4=L/J  V5=K/I  同步Z=Z/X",
    # 0925 對焦面板 / 錯誤橫幅
    "Result:  --": "結果:  --", "Z (AF est.):  --": "Z(對焦估計):  --",
    "* Learned values reset": "* 已重設學習值(延遲、峰寬、方向)",
    "[!] Stop autofocus before switching algorithm": "[!] 請先停止自動對焦再切換演算法",
    "[!] This algorithm has no autotest": "[!] 這個演算法沒有全自動測試",
    "[!] Stop autofocus first": "[!] 請先停止自動對焦",
    # 1001 對焦面板
    "Blur ladder test": "遠近階梯測試",
    "Test pos.": "測試位置", "Start AF": "開始對焦", "Clear": "清除",
    "Test tally (this algorithm, this position)": "測試進度(這個演算法、這個位置)",
    "near": "近", "mid": "中", "far": "遠", "v.far": "很遠",
    "near <5k · mid 5k-15k · far 15k-30k · v.far >30k step": "近 <5千 · 中 5千–1.5萬 · 遠 1.5–3萬 · 很遠 >3萬 step",
    "[!] Ladder test needs a 1005 algorithm (*3)": "[!] 遠近階梯測試要用 1005 版演算法(名稱結尾是 3 或 3f)",
}

# 動態字串:{} 會照順序填回(括號內再遞迴翻譯一次)
PATTERNS = [
    ("Sharp: {}  |  AF: {}  [{}|{}]", "銳利度: {}  |  對焦: {}  [{}|{}]"),
    ("State:  {}", "狀態:  {}"), ("Done (score {})", "完成(分數 {})"),
    ("Best score:  {}", "最佳分數:  {}"), ("Peak (recent):  {}", "近期峰值:  {}"),
    ("FPS:  {}", "FPS:  {}"), ("Focus score:  {}", "銳利度:  {}"), ("Resolution:  {}x{}", "解析度:  {}x{}"),
    ("Rec: {}:{}:{}", "錄影: {}:{}:{}"), ("Recording: {}", "錄影中: {}"),
    ("Pitch: {} | Roll: {}", "俯仰: {} | 橫滾: {}"), ("MPU Temp: {}°C", "MPU 溫度: {}°C"),
    ("Accel: X:{} Y:{} Z:{} (g)", "加速度: X:{} Y:{} Z:{} (g)"), ("Gyro: X:{} Y:{} Z:{} (°/s)", "角速度: X:{} Y:{} Z:{} (°/s)"),
    ("Tilt logging -> {}", "傾斜紀錄 -> {}"), ("Count: {}   {}", "計數: {}   {}"),
    ("Deskew: collecting {}/{}...", "歪斜:收集中 {}/{}…"), ("Deskew: {}° ({}) [LOCKED]", "歪斜: {}° ({}) [已鎖定]"),
    ("Centerline: {}", "中線: {}"), ("Centerline err: {}", "中線錯誤: {}"), ("Mode: {}", "模式: {}"),
    ("From L4: X {}  Y {}", "距 L4:X {}  Y {}"), ("Live probe OK: {} {}", "即時探測 OK: {} {}"),
    ("Variant: {} (applied)", "版本: {}(已套用)"), ("Variant: {}", "版本: {}"), ("LOAD FAILED: {}", "載入失敗: {}"),
    ("* Connected  {}  |  {}×{}", "* 已連線  {}  |  {}×{}"), ("Resolution set to {}x{}", "解析度設為 {}x{}"),
    ("Resolution will apply on Connect: {}×{}", "解析度將在連線時套用: {}×{}"),
    ("Released camera lock: {}", "已釋放相機占用: {}"), ("Released: {}", "已釋放: {}"), ("Saved: {}", "已儲存: {}"),
    ("* UI screenshot saved: {}", "* 介面截圖已存: {}"), ("* MPU toggle failed: {}", "* MPU 切換失敗: {}"),
    ("[!] ERROR: {}", "[!] 錯誤: {}"), ("[!] Failed to set {}x{}", "[!] 無法設定 {}x{}"),
    ("[!] Limit switch triggered on {} (Pin {})", "[!] {} 觸發限位開關(腳位 {})"),
    ("[!] MPU hardware error: {} — cannot enable", "[!] MPU 硬體錯誤: {} — 無法啟用"),
    ("[!] MPU hardware error: {}", "[!] MPU 硬體錯誤: {}"), ("[!] MPU warning: {} ({}/5)", "[!] MPU 警告: {} ({}/5)"),
    ("[!] Auto-connect camera failed: {}", "[!] 自動連線相機失敗: {}"),
    ("[!] Align workflow failed: {}", "[!] 對位流程失敗: {}"), ("[!] Align workflow UI error: {}", "[!] 對位流程介面錯誤: {}"),
    ("* Deskew angle LOCKED at {}°", "* 歪斜角鎖定在 {}°"), ("* Deskew preview ON  angle={}°", "* 歪斜預覽開啟  角度={}°"),
    ("Scan: {} camera(s){}", "掃描:{} 台相機{}"),
    ("{} ok · ready", "{} 正常 · 就緒"), ("{} · hit {}", "{} · 命中 {}"), ("{} · ready", "{} · 就緒"),
    ("* Control mode: {}", "* 控制模式:{}"), ("Count: {}  /  {}", "計數: {}  /  {}"),
    ("CPU {}% · app {}% · cam {}fps · focus {}Hz/{}ms · UI lag {}ms",
     "CPU {}% · 本程式 {}% · 相機 {}fps · 對焦 {}Hz/{}ms · 介面延遲 {}ms"),
    ("cam {}fps · focus {}Hz/{}ms · UI lag {}ms", "相機 {}fps · 對焦 {}Hz/{}ms · 介面延遲 {}ms"),
    ("Result:  {} (suspect: {} of known peak) · {}s", "結果:  {}(疑似假峰:只有記憶真峰的 {})· {} 秒"),
    ("Result:  {} ({} of known peak) · {}s", "結果:  {}(記憶真峰的 {})· {} 秒"),
    ("Result:  {} ({} of best) · {}s", "結果:  {}(本次最高的 {})· {} 秒"),
    ("Result:  {} · {}s", "結果:  {} · {} 秒"),
    ("Autotest {}/{} · {}s", "全自動測試 {}/{} · {} 秒"),
    ("Ladder {}/{} · {}s", "遠近階梯測試 {}/{} · {} 秒"),
    ("Z (AF est.):  {} step · last peak {}", "Z(對焦估計,手動移動不計):  {} · 上次峰 {}"),
    ("Z (AF est.):  {} step", "Z(對焦估計,手動移動不計):  {}"),
    ("* AF algorithm: {}", "* 對焦演算法:{}"),
    ("Not found: {}", "沒找到:{} 次"),
    ("[!] MOTOR {}", "[!] 馬達 {}"),
    ("MTR:{}  MDL:{}  CAM:{}", "馬達:{}  模型:{}  相機:{}"),
]
_PAT = []


def _compile():
    _PAT.clear()
    for en, zh in PATTERNS:
        rx = "^" + re.escape(en).replace(r"\{\}", "(.*?)") + "$"
        _PAT.append((re.compile(rx, re.S), zh))


_compile()
_CJK = re.compile(r"[⺀-鿿豈-﫿　-〿＀-￯]")


def has_cjk(s):
    return bool(s) and bool(_CJK.search(s))


def _needs_img(w, disp):
    """中文模式下只要有 Latin-1 以外的字(中文、…、—、δ…)就畫成圖片;實機的舊式 X 字型缺這些字。"""
    if Image is None:
        return False
    if getattr(w, "_i18n_force_img", False):
        return True
    return LANG == "zh" and any(ord(c) > 0xFF for c in str(disp))


def translate(s, depth=0):
    if LANG == "en" or not isinstance(s, str) or not s.strip():
        return s
    if s in ZH:
        return ZH[s]
    if depth < 2:
        for rx, zh in _PAT:
            m = rx.match(s)
            if m:
                return zh.format(*(translate(g, depth + 1) for g in m.groups()))
    return s


# ── 偏好設定 ─────────────────────────────────────────────────────────────────
def load_pref():
    global LANG
    try:
        with open(_PREF_PATH, encoding="utf-8") as f:
            LANG = json.load(f).get("lang", LANG)
    except Exception:
        pass
    if Image is None:
        LANG = "en"
    return LANG


def get_pref(key, default=None):
    try:
        with open(_PREF_PATH, encoding="utf-8") as f:
            return json.load(f).get(key, default)
    except Exception:
        return default


def set_pref(key, value):
    try:
        d = {}
        if os.path.exists(_PREF_PATH):
            with open(_PREF_PATH, encoding="utf-8") as f:
                d = json.load(f)
        d[key] = value
        with open(_PREF_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
    except Exception:
        pass


def save_pref():
    set_pref("lang", LANG)


# ── 中文畫成圖片 ─────────────────────────────────────────────────────────────
def _pil_font(px, bold):
    key = (px, bold)
    if key in _font_cache:
        return _font_cache[key]
    for path, idx in _FONT_CANDIDATES[bold]:
        try:
            f = ImageFont.truetype(path, px, index=idx)
            _font_cache[key] = f
            return f
        except Exception:
            continue
    _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


def _wrap_lines(text, font, width_px):
    out = []
    for para in text.split("\n"):
        line = ""
        for ch in para:
            if width_px and line and font.getlength(line + ch) > width_px:
                out.append(line)
                line = ch
            else:
                line += ch
        out.append(line)
    return out


def _render(text, px, bold, color, wrap_px=0):
    key = (text, px, bold, color, wrap_px)
    img = _img_cache.get(key)
    if img is not None:
        _img_cache.move_to_end(key)
        return img
    font = _pil_font(px, bold)
    lines = _wrap_lines(text, font, wrap_px)
    asc, desc = font.getmetrics()
    lh = asc + desc
    w = max(1, int(max(font.getlength(l) for l in lines) + 2))
    h = max(1, lh * len(lines))
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        d.text((1, i * lh), l, font=font, fill=color)
    photo = ImageTk.PhotoImage(im, master=_root)
    _img_cache[key] = photo
    while len(_img_cache) > 800:
        _img_cache.popitem(last=False)
    return photo


def _color(w, key="fg"):
    try:
        c = tk.Misc.cget(w, key)
        r, g, b = (v // 257 for v in w.winfo_rgb(c))
        return (r, g, b, 255)
    except Exception:
        return (255, 255, 255, 255)


_finfo_cache = {}


def _tkfont(w):
    spec = getattr(w, "_i18n_font", None) or tk.Misc.cget(w, "font")
    key = str(spec)
    f = _finfo_cache.get(key)
    if f is None:
        try:
            f = tkfont.Font(root=_root, font=spec)
        except Exception:
            f = tkfont.nametofont("TkDefaultFont")
        _finfo_cache[key] = f
    return f


def _font_info(w):
    """元件目前字型的 (點數, 是否粗體)。"""
    try:
        f = _tkfont(w)
        return f.actual("size"), f.actual("weight") == "bold"
    except Exception:
        return 9, False


def _pt_to_px(size):
    if size < 0:
        return -size
    try:
        scale = float(_root.tk.call("tk", "scaling"))
    except Exception:
        scale = 1.333
    return max(MIN_PX, int(round(size * scale)))


# ── 元件更新 ─────────────────────────────────────────────────────────────────
def _source(w):
    tv = getattr(w, "_i18n_tv", None)
    if tv is not None:
        try:
            return w.getvar(str(tv))
        except Exception:
            return ""
    return getattr(w, "_i18n_src", None)


def refresh(w):
    """依目前語言重畫元件文字(不做縮字,縮字在排版後的 _fit)。"""
    src = _source(w)
    if src is None:
        return
    disp = translate(src)
    w._i18n_disp = disp
    w._i18n_scale = 1.0
    w._i18n_trim = None
    w._i18n_retry = False
    _apply(w)
    _schedule_fit(w)


def _apply(w):
    disp = w._i18n_disp
    if w._i18n_trim is not None:
        disp = w._i18n_trim
    use_img = _needs_img(w, disp)
    wch = getattr(w, "_i18n_width", None)
    try:
        if use_img:
            size, bold = _font_info(w)
            px = max(MIN_PX, int(round(_pt_to_px(size) * w._i18n_scale)))
            wrap = 0
            try:
                wrap = int(tk.Misc.cget(w, "wraplength") or 0)
            except Exception:
                pass
            photo = _render(disp, px, bold, _color(w), wrap)
            w._i18n_img = photo
            kw = {"image": photo}
            if getattr(w, "_i18n_tv", None) is None:
                kw["text"] = ""
            if wch:
                kw["width"] = int(wch * _char_w(w))
            tk.Misc.configure(w, **kw)
            w._i18n_mode = "img"
        else:
            kw = {"image": ""}
            if getattr(w, "_i18n_tv", None) is None:
                kw["text"] = disp
            if wch:
                kw["width"] = wch
            base = getattr(w, "_i18n_font", None)
            if w._i18n_scale < 1.0 and base is not None:
                kw["font"] = _scaled_font(base, w._i18n_scale)
            elif base is not None:
                kw["font"] = base
            tk.Misc.configure(w, **kw)
            w._i18n_img = None
            w._i18n_mode = "text"
    except tk.TclError:
        pass


def _char_w(w):
    try:
        return _tkfont(w).measure("0")
    except Exception:
        return 7


def _scaled_font(base, scale):
    try:
        f = tkfont.Font(root=_root, font=base)
        size = f.actual("size")
        new = max(MIN_PT, int(round(size * scale)))
        key = (str(base), new)
        if key not in _font_cache:
            g = f.copy()
            g.configure(size=new)
            _font_cache[key] = g
        return _font_cache[key]
    except Exception:
        return base


# ── 不超出框 ─────────────────────────────────────────────────────────────────
# 判斷依據是 Tk 的真實狀態:「要求的寬度 > 實際分到的寬度」= 文字被切掉。
# 一律先用原大小顯示、等排版完再判斷;已縮小的元件在視窗大小改變/切語言時先恢復原大小重試一次
# (否則「分到的寬度 = 自己要求的寬度」的按鈕,縮小後永遠回不來)。
def _schedule_fit(w, delay=60):
    if _root is None:
        return
    key = str(w)
    if key in _fit_pending:
        return
    _fit_pending.add(key)

    def run():
        _fit_pending.discard(key)
        try:
            if w.winfo_exists():
                _fit(w)
        except tk.TclError:
            pass
    _root.after(delay, run)


def _clipped(w):
    try:
        return w.winfo_ismapped() and w.winfo_reqwidth() > w.winfo_width() + 1
    except tk.TclError:
        return False


def _pad(w):
    tot = 0
    for k in ("padx", "bd", "highlightthickness"):
        try:
            tot += 2 * int(float(str(tk.Misc.cget(w, k)) or 0))
        except Exception:
            pass
    return tot


def _content_w(w, scale, trim):
    """某個縮放比例下,文字(或圖片)本身需要的寬度(像素)。"""
    disp = trim if trim is not None else w._i18n_disp
    lines = str(disp).split("\n")
    use_img = _needs_img(w, disp)
    size, bold = _font_info(w)
    if use_img:
        px = max(MIN_PX, int(round(_pt_to_px(size) * scale)))
        f = _pil_font(px, bold)
        return max(f.getlength(l) for l in lines) + 2
    f = _tkfont(w) if scale >= 1.0 else _scaled_font(getattr(w, "_i18n_font", None) or tk.Misc.cget(w, "font"), scale)
    return max(f.measure(l) for l in lines)


def _fit(w):
    try:
        if int(tk.Misc.cget(w, "wraplength") or 0) > 0 or not w.winfo_ismapped():
            return                         # 會自動換行的標籤不縮;沒顯示的不處理
    except Exception:
        return
    shrunk = (w._i18n_scale, w._i18n_trim) != (1.0, None)
    if shrunk and not getattr(w, "_i18n_retry", False):
        w._i18n_retry = True                # 先恢復原大小,排版後再判斷一次
        w._i18n_scale, w._i18n_trim = 1.0, None
        _apply(w)
        _schedule_fit(w, 80)
        return
    w._i18n_retry = False
    if not _clipped(w):
        return
    alloc, req = w.winfo_width(), w.winfo_reqwidth()
    overhead = max(_pad(w), req - int(_content_w(w, w._i18n_scale, w._i18n_trim)))
    avail = alloc - overhead
    if avail <= 4:
        return                              # 版面還沒排好(寬度接近 0),等下一次
    scale, trim = 1.0, None
    if _content_w(w, 1.0, None) > avail + 1:
        for k in range(1, 9):
            scale = max(0.55, 1.0 - 0.06 * k)
            if _content_w(w, scale, None) <= avail + 1:
                break
        else:
            full = str(w._i18n_disp)
            dots = "…" if _needs_img(w, full) else "..."     # 英文用半形點,舊式字型沒有「…」
            for n in range(len(full) - 1, 0, -1):
                trim = full[:n].rstrip() + dots
                if _content_w(w, scale, trim) <= avail + 1:
                    break
            else:
                trim = full[:1]                  # 連「X...」都放不下:只留第一個字
    if (scale, trim) != (w._i18n_scale, w._i18n_trim):
        w._i18n_scale, w._i18n_trim = scale, trim
        _apply(w)


def fit_all(delay=60):
    for w in list(_registry):
        w._i18n_retry = False
        _schedule_fit(w, delay)


_last_root_size = [None]


def _on_root_configure(e):
    if e.widget is not _root:
        return
    size = (e.width, e.height)
    if size != _last_root_size[0]:
        _last_root_size[0] = size
        fit_all(300)                        # 視窗大小改變:0.3 秒後整體重算(拖曳時不會一直算)


# ── 攔截 Tk 元件的 text ──────────────────────────────────────────────────────
_CLASSES = (tk.Label, tk.Button, tk.Checkbutton, tk.Radiobutton)
_installed = False


def _register(w, src, tv, font, width):
    w._i18n_src = src
    w._i18n_tv = tv
    w._i18n_font = font
    w._i18n_width = width if (isinstance(width, int) and width > 0) else None
    w._i18n_scale, w._i18n_trim, w._i18n_retry = 1.0, None, False
    _registry.add(w)
    if tv is not None:
        try:
            w.tk.call("trace", "add", "variable", str(tv), "write",
                      w.register(lambda *a, ww=w: refresh(ww)))
        except Exception:
            pass
    refresh(w)


def _patch(cls):
    orig_init = cls.__init__

    def __init__(self, master=None, cnf={}, **kw):
        merged = dict(cnf or {})
        merged.update(kw)
        src = merged.get("text")
        tv = merged.get("textvariable")
        orig_init(self, master, **merged)
        if src is not None or tv is not None:
            _register(self, src, tv, merged.get("font"), merged.get("width"))

    def configure(self, cnf=None, **kw):
        if isinstance(cnf, dict):
            kw = {**cnf, **kw}
            cnf = None
        if cnf is not None and not kw:
            return tk.Misc.configure(self, cnf)            # 查詢
        if not hasattr(self, "_i18n_src") or not kw:
            return tk.Misc.configure(self, **kw) if kw else tk.Misc.configure(self)
        touched = False
        if "text" in kw:
            self._i18n_src = kw.pop("text")
            touched = True
        if "font" in kw:
            self._i18n_font = kw["font"]
            touched = True
        if "width" in kw:
            wv = kw.pop("width")
            self._i18n_width = wv if (isinstance(wv, int) and wv > 0) else None
            touched = True
        for k in ("fg", "foreground", "wraplength"):
            if k in kw:
                touched = True
        r = tk.Misc.configure(self, **kw) if kw else None
        if touched:
            refresh(self)
        return r

    def cget(self, key):
        if key == "text" and hasattr(self, "_i18n_src"):
            return self._i18n_src if self._i18n_src is not None else ""
        return tk.Misc.cget(self, key)

    cls.__init__ = __init__
    cls.configure = cls.config = configure
    cls.cget = cls.__getitem__ = cget


def install(root):
    """在建立任何有文字的元件之前呼叫一次。"""
    global _root, _installed
    _root = root
    load_pref()
    if _installed:
        return
    for cls in _CLASSES:
        _patch(cls)
    _installed = True
    root.bind("<Configure>", _on_root_configure, add="+")


def set_lang(lang):
    global LANG
    LANG = "zh" if lang == "zh" and Image is not None else "en"
    save_pref()
    for w in list(_registry):
        try:
            if w.winfo_exists():
                refresh(w)
        except tk.TclError:
            pass
    fit_all()


def toggle():
    set_lang("en" if LANG == "zh" else "zh")
    return LANG


def report_overflow(root):
    """回傳所有文字仍被切掉的元件(Tk 要求寬度 > 實際寬度),給檢查腳本用。"""
    bad = []
    for w in list(_registry):
        try:
            if w.winfo_exists() and _clipped(w):
                bad.append((str(w), getattr(w, "_i18n_trim", None) or getattr(w, "_i18n_disp", ""),
                            w.winfo_reqwidth(), w.winfo_width()))
        except tk.TclError:
            pass
    return bad


def report_shrunk():
    """目前被縮小或截斷的元件(給檢查腳本用)。"""
    out = []
    for w in list(_registry):
        try:
            if w.winfo_exists() and w.winfo_ismapped() and (w._i18n_scale, w._i18n_trim) != (1.0, None):
                out.append((str(w), w._i18n_disp, round(w._i18n_scale, 2), w._i18n_trim))
        except tk.TclError:
            pass
    return out
