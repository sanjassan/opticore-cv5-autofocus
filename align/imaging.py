"""影像工具與模板比對。"""

import os
import cv2
import numpy as np

from align.config import SNAP_REFS, TEMPLATE_HALF

_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()

# CLAHE:把模板與即時畫面都做局部對比正規化,抵抗重放後光照/曝光差異
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
def _prep(img_gray):
    return _CLAHE.apply(img_gray)

def _crop_center(img_gray, half):
    h, w = img_gray.shape
    cy, cx = h // 2, w // 2
    return img_gray[max(0, cy-half):cy+half, max(0, cx-half):cx+half]

def _remove_crosshair(img_gray):
    """塗掉 calibrate_xy_gui 截圖中央烙印的十字準星+圓圈(±30px 線、r=8 圓)。
    用 inpaint 由周圍紋理補回,避免十字汙染 template matching。"""
    h, w = img_gray.shape
    cy, cx = h // 2, w // 2
    mask = np.zeros((h, w), np.uint8)
    # 橫線、直線各 ±30px,寬度抓粗一點(±2px)確保蓋掉抗鋸齒邊緣
    cv2.line(mask, (cx - 32, cy), (cx + 32, cy), 255, 3)
    cv2.line(mask, (cx, cy - 32), (cx, cy + 32), 255, 3)
    cv2.circle(mask, (cx, cy), 9, 255, 3)
    return cv2.inpaint(img_gray, mask, 3, cv2.INPAINT_TELEA)

def load_templates():
    """從參考截圖裁出灰階模板,回傳 dict。
    優先用 *_raw.png(乾淨原圖);若只有疊加版,自動 inpaint 掉中央十字。"""
    out = {}
    for label, path in SNAP_REFS.items():
        raw_path = path.replace(".png", "_raw.png")
        if os.path.exists(raw_path):
            img = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
        elif os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            img = _remove_crosshair(img)   # 舊圖:塗掉十字
        else:
            raise FileNotFoundError(
                f"找不到參考截圖:{path}\n"
                "請先在 calibrate_xy_gui.py 裡開啟相機,把 die 對好十字後按「📷截圖」")
        out[label] = _prep(_crop_center(img, TEMPLATE_HALF))   # 模板先做 CLAHE
    return out

def find_template(frame_gray, template):
    """
    在 frame_gray 裡搜尋 template(雙方都做 CLAHE 正規化)。
    回傳 (dx_px, dy_px, score):模板中心相對畫面中心的偏移,以及相關分數。
    """
    res = cv2.matchTemplate(_prep(frame_gray), template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    th, tw = template.shape[:2]
    fh, fw = frame_gray.shape[:2]
    return (mx + tw//2 - fw//2), (my + th//2 - fh//2), float(score)
