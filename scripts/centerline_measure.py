#!/usr/bin/env python3
"""框內六類線(xline/xlinec/xlinep/yline/ylinec/ylinep)中心線量測。"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import models_config as mc
    LINE_CLASSES = tuple(mc.CENTERLINE_CLASSES)
except Exception:
    LINE_CLASSES = ("xline", "xlinec", "xlinep", "yline", "ylinec", "ylinep")


def _import_draw_centerlines():
    """載入中心線繪製:內建 align.centerline_draw → 外部 m3(若存在)。"""
    try:
        from align import centerline_draw as dcl
        return dcl
    except Exception:
        pass
    m2 = os.path.join(ROOT, "models", "m2_roi_detection")
    for extra in (m2, os.path.dirname(m2), ROOT):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    try:
        from m3_2_error_measurement import draw_center_lines_projection
        return draw_center_lines_projection
    except Exception:
        pass
    try:
        import draw_center_lines_projection
        return draw_center_lines_projection
    except Exception:
        return None


def boxes_to_cropped_regions(frame_bgr, boxes, anchor_bbox=None):
    """從偵測框建立 centerline 模組需要的 cropped_regions dict。"""
    regions = defaultdict(list)
    ax1 = ay1 = ax2 = ay2 = None
    if anchor_bbox is not None:
        ax1, ay1, ax2, ay2 = (float(v) for v in anchor_bbox)
    fh, fw = frame_bgr.shape[:2]
    for item in boxes:
        if len(item) < 7:
            continue
        label, _cid, x1, y1, x2, y2, conf = item[:7]
        if str(label) not in LINE_CLASSES:
            continue
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        if anchor_bbox is not None:
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            if not (ax1 <= cx <= ax2 and ay1 <= cy <= ay2):
                continue
        ix1 = max(0, int(x1)); iy1 = max(0, int(y1))
        ix2 = min(fw, int(x2)); iy2 = min(fh, int(y2))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        crop = frame_bgr[iy1:iy2, ix1:ix2].copy()
        regions[str(label).lower()].append({
            "coords": (x1, y1, x2, y2),
            "image": crop,
            "confidence": float(conf),
        })
    return dict(regions)


def measure_centerlines(frame_bgr, boxes, anchor_bbox=None):
    """量測中心線偏移。回傳 (offsets_dict, annotated_bgr|None)。"""
    regions = boxes_to_cropped_regions(frame_bgr, boxes, anchor_bbox)
    offsets = {
        "x_axis_error_px": None,
        "y_axis_error_px": None,
        "regions": {k: len(v) for k, v in regions.items()},
    }
    if not regions:
        offsets["error"] = "no line classes in anchor ROI"
        return offsets, None

    dcl = _import_draw_centerlines()
    if dcl is None:
        offsets["error"] = "draw_center_lines_projection not installed"
        return offsets, None

    try:
        img_cv, all_centers = dcl.draw_center_lines_on_image(
            frame_bgr.copy(), regions, anchor_bbox=anchor_bbox)
        xline = all_centers.get("xline", [])
        xlinep = all_centers.get("xlinep", [])
        yline = all_centers.get("yline", [])
        ylinep = all_centers.get("ylinep", [])
        if xline and xlinep:
            offsets["x_axis_error_px"] = float(abs(np.mean(xline) - np.mean(xlinep)))
        if yline and ylinep:
            offsets["y_axis_error_px"] = float(abs(np.mean(yline) - np.mean(ylinep)))
        offsets["centers"] = {k: list(v) for k, v in all_centers.items()}
        return offsets, img_cv
    except Exception as e:
        offsets["error"] = str(e)
        return offsets, None
