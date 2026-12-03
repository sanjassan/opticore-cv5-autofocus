"""置中偏移計算與 deskew 暫停。"""

import time

from align.config import SETTINGS
from align.roi import box_inside_roi_strict, crop_center_roi


def pause_deskew_updates(seconds: float = 5.0):
    SETTINGS["deskew_pause_until"] = time.time() + max(0.5, float(seconds))


def deskew_updates_paused() -> bool:
    return time.time() < float(SETTINGS.get("deskew_pause_until") or 0.0)


def bbox_center_offset(bbox, frame_bgr):
    if not bbox or frame_bgr is None:
        return None
    crop, x0, y0 = crop_center_roi(frame_bgr)
    crh, crw = crop.shape[:2]
    bx1, by1, bx2, by2 = (float(v) for v in bbox)
    cx = (bx1 + bx2) * 0.5 - float(x0)
    cy = (by1 + by2) * 0.5 - float(y0)
    return cx - crw * 0.5, cy - crh * 0.5


def compute_center_offset(parts, frame_bgr=None):
    """預設 overlay dx/dy(含 clip/edge);完整 ROI 內才用幾何中心。"""
    dx_px, dy_px = float(parts[0]), float(parts[1])
    label = str(parts[3] or "")
    bbox = parts[4] if len(parts) > 4 else None
    if "[clip-" in label or "[hint-" in label:
        return dx_px, dy_px
    if bbox is not None and frame_bgr is not None:
        crop, x0, y0 = crop_center_roi(frame_bgr)
        crh, crw = crop.shape[:2]
        bx1, by1, bx2, by2 = (float(v) for v in bbox)
        gx1, gy1 = bx1 - float(x0), by1 - float(y0)
        gx2, gy2 = bx2 - float(x0), by2 - float(y0)
        if box_inside_roi_strict(gx1, gy1, gx2, gy2, crw, crh):
            off = bbox_center_offset(bbox, frame_bgr)
            if off is not None:
                return float(off[0]), float(off[1])
    return dx_px, dy_px
