"""內建中心線投影量測(取代外部 m3_2_error_measurement)。"""

from __future__ import annotations

import cv2
import numpy as np

_H_LINES = frozenset({"xline", "xlinec", "xlinep"})
_V_LINES = frozenset({"yline", "ylinec", "ylinep"})


def _line_center_global(crop_bgr, coords, axis: str) -> float | None:
    """axis='h' → 回傳全域 Y; axis='v' → 回傳全域 X。"""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if axis == "h":
        proj = bw.sum(axis=1).astype(np.float32)
        if proj.max() < 1:
            return None
        row = int(np.argmax(proj))
        return float(coords[1]) + row
    proj = bw.sum(axis=0).astype(np.float32)
    if proj.max() < 1:
        return None
    col = int(np.argmax(proj))
    return float(coords[0]) + col


def draw_center_lines_on_image(frame_bgr, cropped_regions: dict, anchor_bbox=None):
    """
    cropped_regions: {class: [{coords, image, confidence}, ...]}
    anchor_bbox: 可選 nmos 外框，中線延伸至整個 anchor 寬/高。
    回傳 (annotated_bgr, all_centers) 與 predict.py 相容。
    """
    img = frame_bgr.copy()
    ax1 = ay1 = ax2 = ay2 = None
    if anchor_bbox is not None:
        ax1, ay1, ax2, ay2 = (float(v) for v in anchor_bbox)
        cv2.rectangle(img, (int(ax1), int(ay1)), (int(ax2), int(ay2)), (0, 255, 100), 2)

    all_centers: dict[str, list[float]] = {}
    colors = {
        "xline": (65, 105, 225), "xlinec": (138, 43, 226), "xlinep": (255, 215, 0),
        "yline": (65, 105, 225), "ylinec": (138, 43, 226), "ylinep": (255, 215, 0),
    }
    for cls, items in (cropped_regions or {}).items():
        key = str(cls).lower()
        axis = "h" if key in _H_LINES else "v" if key in _V_LINES else None
        if axis is None:
            continue
        col = colors.get(key, (0, 255, 0))
        vals = []
        for it in items:
            coords = it.get("coords")
            crop = it.get("image")
            if not coords:
                continue
            c = _line_center_global(crop, coords, axis)
            if c is None:
                continue
            vals.append(c)
            x1, y1, x2, y2 = (int(v) for v in coords)
            if axis == "h":
                cy = int(c)
                lx1 = int(ax1) if ax1 is not None else x1
                lx2 = int(ax2) if ax2 is not None else x2
                cv2.line(img, (lx1, cy), (lx2, cy), col, 2, cv2.LINE_AA)
                cv2.circle(img, ((lx1 + lx2) // 2, cy), 4, col, -1, cv2.LINE_AA)
            else:
                cx = int(c)
                ly1 = int(ay1) if ay1 is not None else y1
                ly2 = int(ay2) if ay2 is not None else y2
                cv2.line(img, (cx, ly1), (cx, ly2), col, 2, cv2.LINE_AA)
                cv2.circle(img, (cx, (ly1 + ly2) // 2), 4, col, -1, cv2.LINE_AA)
        if vals:
            all_centers[key] = vals
    return img, all_centers
