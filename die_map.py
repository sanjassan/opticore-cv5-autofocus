"""
die_map.py  ─  SJSU NMOS 晶圓 die 座標圖(獨立資料模組,不依賴 main.py / UI)
═══════════════════════════════════════════════════════════════════════════════
這支只負責「邏輯座標」:哪些 die 存在、每顆 die 的格點 (row, col) → 理想座標 (u, v)。
它不知道「一格幾 mm」「載物台在哪」——那要靠:
    • 物理 pitch(die 中心間距 mm)→ 你提供或用 calibrate_xy.py 量(見下方 PITCH_*)
    • 對位轉換 (θ, Δx, Δy) → 之後 alignment.py 由兩個 alignment mark 求出
這樣分層後,掃描迴圈只要:die 標籤 → 理想 (u,v) → 套對位轉換 → 載物台 XY。

來源:使用者提供的 SJSU 2-mask NMOS 晶圓圖(Flat Side Down,標籤印在每顆 die 上)。
編址:列 = 字母 B→O(上到下),行 = 數字 1→9(左到右)。
"""

from dataclasses import dataclass

# ── 列定義(上→下)。注意沒有 'A';共 14 列 ──────────────────────────────────
ROWS = ["B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"]
ROW_INDEX = {r: i for i, r in enumerate(ROWS)}   # B=0 ... O=13
COLS = list(range(1, 10))                         # 1..9

# ── 實際存在的 die(依晶圓圖逐列清點;粉紅/淺藍區是 logo 或非 die 結構,不列入)──
PRESENT = {
    "B": [4, 5, 6],
    "C": [5, 6],
    "D": [5, 6],
    "E": [3, 4, 5, 6, 7, 8],
    "F": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "G": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "H": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "I": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "J": [1, 4, 5, 6, 9],
    "K": [1, 4, 5, 6, 9],
    "L": [2, 3, 4, 5, 6, 7, 8],
    "M": [2, 3, 4, 5, 6, 7, 8],
    "N": [3, 4, 5, 6, 7],
    "O": [6],
}

# ── 顯微鏡可掃描範圍(硬體移動極限 + 排除晶圓中心空洞)────────────────────────
# 規則:die 必須在 PRESENT 內 且 在 SCANNABLE 內才會進入掃描序列。
# J5/J6/K5/K6 = 晶圓中心空洞,排除。
# 其餘顯微鏡夠不到的 die 直接不列入。
SCANNABLE = {
    "J": [4],
    "K": [4],
    "L": [4, 5, 6, 7, 8],
    "M": [4, 5, 6, 7, 8],
    "N": [4, 5, 6, 7],
}

# ── 原點 die:校正用的參考 die,在可掃範圍內取固定點 ──────────────────────────
ORIGIN_DIE = ("L", 4)   # L4:可掃範圍左上角,校正時的起始點

# ── 對位基準:中心列左右兩端各一個 alignment mark(晶圓圖右側箭頭標示)──────────
#    ⚠️ 待你確認:marks 實際在哪一「列」、以及它們相對 die 格點的偏移。
#    這裡先以「中心列 I、落在 col 0 與 col 10(即第 1 行左外側、第 9 行右外側)」為暫定值。
ALIGN_ROW = "I"            # TODO 確認(看起來在晶圓中段那一列)
ALIGN_MARK_LEFT  = (ALIGN_ROW, 0)    # 左端,col1 外側
ALIGN_MARK_RIGHT = (ALIGN_ROW, 10)   # 右端,col9 外側

# ── die 幾何(使用者量測,2026-06-24)──────────────────────────────────────────
DIE_W_MM   = 9.05          # 單顆 die 寬(行/column 方向)
DIE_H_MM   = 6.85          # 單顆 die 高(列/row 方向)
STREET_MM  = 0.65          # 切割道(scribe street)寬,橫豎相同

# ── 物理 pitch(die 中心間距,mm)= die 尺寸 + 切割道 ─────────────────────────────
PITCH_X_MM = DIE_W_MM + STREET_MM   # 行(數字)方向 = 9.70mm(L4→L5)
PITCH_Y_MM = DIE_H_MM + STREET_MM   # 列(字母)方向 = 7.50mm(L4→K4)
WAFER_DIAMETER_MM = None            # TODO 約 100mm(4 吋)?待確認


@dataclass(frozen=True)
class Die:
    row: str
    col: int

    @property
    def label(self) -> str:
        return f"{self.row}{self.col}"


def all_dies() -> list[Die]:
    """回傳所有存在的 die(依列、行排序)。"""
    out = []
    for r in ROWS:
        for c in PRESENT.get(r, []):
            out.append(Die(r, c))
    return out


def scannable_dies() -> list[Die]:
    """回傳顯微鏡可掃描的 die(排除硬體極限外 + 晶圓中心空洞)。"""
    out = []
    for r in ROWS:
        for c in SCANNABLE.get(r, []):
            if c in PRESENT.get(r, []):
                out.append(Die(r, c))
    return out


def exists(row: str, col: int) -> bool:
    return col in PRESENT.get(row, [])


def is_scannable(row: str, col: int) -> bool:
    return col in SCANNABLE.get(row, []) and exists(row, col)


def grid_uv(row: str, col: int) -> tuple[float, float]:
    """
    die 的理想格點座標 (u, v),單位 = die pitch(尚未乘上 mm)。
    以 ORIGIN_DIE 為 (0,0);u 隨行(右為 +),v 隨列(下為 +)。
    """
    o_row, o_col = ORIGIN_DIE
    u = float(col - o_col)
    v = float(ROW_INDEX[row] - ROW_INDEX[o_row])
    return u, v


def grid_xy_mm(row: str, col: int) -> tuple[float, float]:
    """理想實體座標 (x, y) mm(未對位,僅格點×pitch)。需先填 PITCH_*。"""
    if PITCH_X_MM is None or PITCH_Y_MM is None:
        raise ValueError("PITCH_X_MM / PITCH_Y_MM 尚未校正,無法換算 mm")
    u, v = grid_uv(row, col)
    return u * PITCH_X_MM, v * PITCH_Y_MM


def raster_order(boustrophedon: bool = True, scannable_only: bool = False) -> list[Die]:
    """
    回傳掃描順序:逐列由上到下,列內左右來回(蛇行,減少 XY 回程)。
    scannable_only=True 只回傳 SCANNABLE 範圍內的 die(預設掃描模式)。
    boustrophedon=False 則每列都從左到右。
    """
    order = []
    for i, r in enumerate(ROWS):
        src = SCANNABLE if scannable_only else PRESENT
        cols = [c for c in src.get(r, []) if exists(r, c)]
        if boustrophedon and i % 2 == 1:
            cols = list(reversed(cols))
        for c in cols:
            order.append(Die(r, c))
    return order


# ── 自我檢視:python3 die_map.py ───────────────────────────────────────────────
if __name__ == "__main__":
    dies = all_dies()
    print(f"存在的 die 數:{len(dies)}")
    counts = {r: len(PRESENT.get(r, [])) for r in ROWS}
    print("每列數量:", ", ".join(f"{r}:{n}" for r, n in counts.items()))
    print(f"原點 die:{ORIGIN_DIE[0]}{ORIGIN_DIE[1]}")
    print(f"對位 marks(暫定):L={ALIGN_MARK_LEFT}  R={ALIGN_MARK_RIGHT}  列={ALIGN_ROW}")

    # 視覺化格網(■=存在,·=空)
    print("\n    " + " ".join(f"{c}" for c in COLS))
    for r in ROWS:
        cells = " ".join("■" if exists(r, c) else "·" for c in COLS)
        print(f"  {r} {cells}")

    print("\n蛇行掃描順序(前 12):",
          " → ".join(d.label for d in raster_order()[:12]), "…")

    # 範例:幾顆 die 的理想格點
    for lbl in [("I", 5), ("F", 1), ("O", 6), ("B", 4)]:
        u, v = grid_uv(*lbl)
        print(f"  {lbl[0]}{lbl[1]} → 格點 (u,v)=({u:+.0f},{v:+.0f})")
