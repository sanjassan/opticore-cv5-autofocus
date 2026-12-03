"""偵測輔助函式。"""

import os
import re

from align.config import SETTINGS

try:
    import models_config as _MC
except ImportError:
    _MC = None

_ONNX_DEFAULT = None

def _init_onnx_default():
    global _ONNX_DEFAULT
    try:
        import models_config as mc
        _ONNX_DEFAULT = mc.ONNX_SIM
    except ImportError:
        _ONNX_DEFAULT = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "models", "onnx", "inference_model.sim.onnx")
    return _ONNX_DEFAULT

_init_onnx_default()

def _unpack_overlay(ov):
    """Unpack overlay. Returns (dx, dy, score, label, bbox, sub_boxes, rot) or None."""
    if ov is None:
        return None
    sub = ov[5] if len(ov) >= 6 else ()
    rot = ov[6] if len(ov) >= 7 else None
    if len(ov) >= 5:
        return ov[0], ov[1], ov[2], ov[3], ov[4], sub, rot
    return ov[0], ov[1], ov[2], ov[3], None, sub, rot


def _display_label(tag):
    """OpenCV putText 不支援中文,去掉非 ASCII 避免 ???? 亂碼。"""
    if not tag:
        return ""
    import re
    s = re.sub(r"[^\x20-\x7E]", "", str(tag))
    return s.strip() or str(tag)


def _default_model_paths():
    """回傳 (model_path, predict_py, rfdetr_src, onnx_path) 本地預設。"""
    if _MC is not None:
        return _MC.CHECKPOINT, _MC.PREDICT_PY, _MC.RFDETR_SRC, _MC.ONNX_SIM
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    m2 = os.path.join(root, "models", "m2_roi_detection")
    ckpt = os.path.join(m2, "output",
        "nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine",
        "checkpoint_best_ema.pth")
    return ckpt, os.path.join(m2, "predict.py"), m2, _ONNX_DEFAULT


def anchor_centered_for_sub_overlay(dx_px, dy_px, label, *, tol_px=45.0) -> bool:
    """錨點幾何置中後可顯示子類別框(clip 標籤不阻擋,僅幾何偏移判斷)。"""
    return abs(float(dx_px)) <= tol_px and abs(float(dy_px)) <= tol_px


def anchor_needs_nav_hint(label) -> bool:
    tag = str(label or "")
    return "[hint-" in tag or "[clip-" in tag


def _offset_zone_text(dx, dy, fw, fh) -> str:
    """Describe object position in ROI for logs."""
    parts = []
    if abs(dx) > 5:
        parts.append("right" if dx > 0 else "left")
    if abs(dy) > 5:
        parts.append("below" if dy > 0 else "above")
    if not parts:
        parts.append("center")
    return "/".join(parts) + f" dx={dx:+.1f} dy={dy:+.1f} roi={fw}x{fh}"

