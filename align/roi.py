"""ROI 裁切與框可見性判斷。"""

from align.config import SETTINGS, yellow_roi_rect


def box_inside_roi_strict(x1, y1, x2, y2, fw, fh) -> bool:
    frac = float(SETTINGS.get("roi_inner_margin_frac", 0.02))
    inset = max(8, int(min(fw, fh) * frac))
    return (x1 >= inset and y1 >= inset and x2 <= fw - inset and y2 <= fh - inset)


def box_anchor_visible(x1, y1, x2, y2, fw, fh) -> bool:
    if x2 <= x1 or y2 <= y1:
        return False
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    if not (0 <= cx <= fw and 0 <= cy <= fh):
        return False
    ix1, iy1 = max(0.0, x1), max(0.0, y1)
    ix2, iy2 = min(float(fw), x2), min(float(fh), y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1.0, (x2 - x1) * (y2 - y1))
    return inter / area >= 0.35


def crop_center_roi(frame_bgr, roi_center=None, roi_ref=None):
    roi = roi_center if roi_center is not None else SETTINGS.get("roi_center")
    if not roi:
        return frame_bgr, 0, 0
    fh0, fw0 = frame_bgr.shape[:2]
    ref = roi_ref if roi_ref is not None else SETTINGS.get("roi_ref")
    if ref and len(ref) >= 2 and ref[0] > 0 and ref[1] > 0:
        x0, y0, rw, rh = yellow_roi_rect(
            fw0, fh0, int(roi[0]), int(roi[1]), int(ref[0]), int(ref[1]))
    else:
        rw = min(int(roi[0]), fw0)
        rh = min(int(roi[1]), fh0)
        x0 = (fw0 - rw) // 2
        y0 = (fh0 - rh) // 2
    return frame_bgr[y0:y0 + rh, x0:x0 + rw], x0, y0
