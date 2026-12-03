"""
nmos_crop.py  ─  從一張相機畫面偵測 NMOS 規則陣列,自動切出每一顆
═══════════════════════════════════════════════════════════════════
不需要硬體,純離線處理一張影像。

用法:
    python3 nmos_crop.py captures/your_snapshot.png
    python3 nmos_crop.py captures/your_snapshot.png --cols 5 --rows 5
    python3 nmos_crop.py captures/your_snapshot.png --sobel   # 用梯度(線條多時較準)

輸出:
    <name>_grid.png            疊上偵測到的格線 → 你先看這張確認切得對不對
    nmos_cells/<name>_r{r}_c{c}.png   每顆 NMOS 的裁切

原理:NMOS 是等間距規則陣列。把影像沿 X/Y 做投影,對投影做「自相關」,
      第一個明顯的峰值就是陣列週期(pitch)。再用週期定位每個格點切下來。
      間距是『量出來的』,不需要你事先告訴程式。
"""

import os
import sys
import argparse
import numpy as np
import cv2


def _profiles(gray, use_sobel):
    """回傳 (col_profile, row_profile):沿 X、Y 的結構強度投影(已去均值)。"""
    g = gray.astype(np.float32)
    if use_sobel:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
    else:
        # 用對比(局部標準差)當結構強度,對光照較穩
        mag = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        mag = np.abs(mag)
    col = mag.mean(axis=0)          # 長度 = 寬,描述「每一行有多少結構」
    row = mag.mean(axis=1)          # 長度 = 高
    return col - col.mean(), row - row.mean()


def _autocorr_pitch(profile, pitch_min=40, pitch_max=None):
    """
    對 1D 投影做自相關,找『陣列週期』(px)。找不到回 None。
    重點:不能抓第一個峰(那常是 NMOS 內部小結構),要在合理範圍內挑
    最能解釋整體的『基頻』——取所有局部極大中,其諧波(2P,3P)也都強的那個。
    """
    n = len(profile)
    if pitch_max is None:
        pitch_max = n // 2
    ac = np.correlate(profile, profile, mode="full")[n - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]                 # 正規化,ac[0]=1

    # 收集所有夠強的局部極大
    peaks = []
    for i in range(pitch_min, min(pitch_max, n - 1)):
        if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.1:
            peaks.append(i)
    if not peaks:
        return None

    # 基頻評分:候選 P 的得分 = 自身強度 + 其諧波(2P,3P,4P)的強度總和。
    # 真正的陣列週期,其倍數位置也會有峰 → 分數最高。
    def harmonic_score(P):
        s = ac[P]
        for k in (2, 3, 4):
            j = P * k
            if j < n:
                s += ac[j]
        return s

    best = max(peaks, key=harmonic_score)
    return best


def _phase(profile, pitch):
    """已知週期,找格線起點 offset∈[0,pitch):讓格點落在投影峰值上。"""
    n = len(profile)
    best_off, best_score = 0, -1e18
    for off in range(pitch):
        idx = np.arange(off, n, pitch)
        score = profile[idx].sum()
        if score > best_score:
            best_score, best_off = score, off
    return best_off


def find_grid(gray, use_sobel=False, cols=None, rows=None):
    """
    回傳 dict:pitch_x, pitch_y, off_x, off_y, nx, ny, centers_x, centers_y。
    cols/rows 若指定,則用『影像尺寸 / 數量』反推週期(覆蓋自動偵測)。
    """
    h, w = gray.shape
    col, row = _profiles(gray, use_sobel)

    if cols:
        pitch_x = w / cols
    else:
        pitch_x = _autocorr_pitch(col)
    if rows:
        pitch_y = h / rows
    else:
        pitch_y = _autocorr_pitch(row)

    if not pitch_x or not pitch_y:
        return None

    pitch_x = int(round(pitch_x)); pitch_y = int(round(pitch_y))
    # 相位對齊到結構投影的峰值 → 這些位置就是每顆 NMOS 的中心
    off_x = _phase(col, pitch_x)
    off_y = _phase(row, pitch_y)

    # 只保留「整顆都在畫面內」的中心(邊緣半顆不切,避免殘缺)
    hx, hy = pitch_x // 2, pitch_y // 2
    centers_x = [x for x in range(off_x, w, pitch_x) if x - hx >= 0 and x + hx <= w]
    centers_y = [y for y in range(off_y, h, pitch_y) if y - hy >= 0 and y + hy <= h]
    # 格線(顆與顆的邊界)= 中心 ± 半個 pitch,純粹給疊圖看
    lines_x = [x - hx for x in centers_x] + ([centers_x[-1] + hx] if centers_x else [])
    lines_y = [y - hy for y in centers_y] + ([centers_y[-1] + hy] if centers_y else [])

    return {
        "pitch_x": pitch_x, "pitch_y": pitch_y,
        "off_x": off_x, "off_y": off_y,
        "lines_x": lines_x, "lines_y": lines_y,
        "centers_x": centers_x, "centers_y": centers_y,
        "nx": len(centers_x), "ny": len(centers_y),
    }


def draw_overlay(bgr, grid):
    """畫出偵測到的格線(綠)與每顆中心(紅點),回傳疊圖。"""
    out = bgr.copy()
    h, w = out.shape[:2]
    for x in grid["lines_x"]:
        cv2.line(out, (x, 0), (x, h), (0, 220, 0), 1)
    for y in grid["lines_y"]:
        cv2.line(out, (0, y), (w, y), (0, 220, 0), 1)
    for cy in grid["centers_y"]:
        for cx in grid["centers_x"]:
            cv2.circle(out, (cx, cy), 3, (0, 0, 255), -1)
    cv2.putText(out, f"pitch={grid['pitch_x']}x{grid['pitch_y']}px  "
                     f"grid={grid['nx']}x{grid['ny']}={grid['nx']*grid['ny']}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def crop_cells(bgr, grid, out_dir, name, pad_frac=0.5):
    """依格點把每顆 NMOS 裁出來存檔。pad_frac=半個 pitch → 剛好一格。"""
    os.makedirs(out_dir, exist_ok=True)
    hx = int(grid["pitch_x"] * pad_frac)
    hy = int(grid["pitch_y"] * pad_frac)
    h, w = bgr.shape[:2]
    n = 0
    for r, cy in enumerate(grid["centers_y"]):
        for c, cx in enumerate(grid["centers_x"]):
            x1, x2 = max(0, cx - hx), min(w, cx + hx)
            y1, y2 = max(0, cy - hy), min(h, cy + hy)
            cell = bgr[y1:y2, x1:x2]
            if cell.size == 0:
                continue
            cv2.imwrite(os.path.join(out_dir, f"{name}_r{r}_c{c}.png"), cell)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="相機畫面影像路徑")
    ap.add_argument("--cols", type=int, default=None, help="(可選)手動指定每列幾顆")
    ap.add_argument("--rows", type=int, default=None, help="(可選)手動指定每行幾顆")
    ap.add_argument("--sobel", action="store_true", help="用 Sobel 梯度偵測(線條多時)")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        print(f"讀不到影像:{args.image}"); sys.exit(1)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    grid = find_grid(gray, use_sobel=args.sobel, cols=args.cols, rows=args.rows)
    if grid is None:
        print("❌ 偵測不到規則陣列。試試:加 --sobel,或用 --cols/--rows 手動指定數量。")
        sys.exit(2)

    name = os.path.splitext(os.path.basename(args.image))[0]
    overlay = draw_overlay(bgr, grid)
    grid_path = os.path.join(os.path.dirname(args.image) or ".", f"{name}_grid.png")
    cv2.imwrite(grid_path, overlay)

    cells_dir = os.path.join(os.path.dirname(args.image) or ".", "nmos_cells")
    n = crop_cells(bgr, grid, cells_dir, name)

    print(f"✓ 偵測到 {grid['nx']}×{grid['ny']} = {grid['nx']*grid['ny']} 顆")
    print(f"  週期 pitch = {grid['pitch_x']}×{grid['pitch_y']} px")
    print(f"  疊圖(先看這張確認):{grid_path}")
    print(f"  裁切 {n} 顆 → {cells_dir}/{name}_r*_c*.png")
    print("\n若格線沒對準:加 --sobel 再試,或用 --cols N --rows M 手動指定數量。")


if __name__ == "__main__":
    main()
