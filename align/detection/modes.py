"""RF-DETR 推論模式設定。"""

import os

from align.config import SETTINGS, YELLOW_ROI_W, YELLOW_ROI_H, YELLOW_ROI_REF_W, YELLOW_ROI_REF_H, sync_roi_for_frame
from align.detection.helpers import _default_model_paths

try:
    import models_config as _MC
except ImportError:
    _MC = None

_ONNX_DEFAULT = None

def _get_onnx_default():
    global _ONNX_DEFAULT
    if _ONNX_DEFAULT is None:
        try:
            import models_config as mc
            _ONNX_DEFAULT = mc.ONNX_SIM
        except ImportError:
            _ONNX_DEFAULT = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "models", "onnx", "inference_model.sim.onnx")
    return _ONNX_DEFAULT

RFDETR_MODES = {
    "v6": {
        "label": "v6 · fp32/768 (standard)",
        "detector": "rfdetr",
        "rfdetr_fp16": False,
        "rfdetr_res": None,
        "rfdetr_compile": False,
    },
    "v6.1": {
        "label": "v6.1 · fp32/512 (faster)",
        "detector": "rfdetr",
        "rfdetr_fp16": False,
        "rfdetr_res": 512,
        "rfdetr_compile": False,
    },
    "v6.2": {
        "label": "v6.2 · ONNX/CUDA",
        "detector": "rfdetr_onnx",
        "onnx_path": _get_onnx_default(),
        "onnx_providers": None,
    },
    "v6.2-trt": {
        "label": "v6.2 · ONNX/TensorRT",
        "detector": "rfdetr_onnx",
        "onnx_path": _get_onnx_default(),
        "onnx_providers": "tensorrt",
    },
    "v6.3-int8": {
        "label": "v6.3 · ONNX/INT8",
        "detector": "rfdetr_onnx",
        "onnx_path": None,
        "onnx_providers": "tensorrt",
    },
}

def apply_rfdetr_mode(mode_key):
    """套用 v6 / v6.1 / v6.2 推論模式(保留黃框 ROI)。"""
    if mode_key not in RFDETR_MODES:
        raise ValueError(f"unknown mode: {mode_key}")
    spec = dict(RFDETR_MODES[mode_key])
    if mode_key in ("v6.2", "v6.2-trt") and _MC is not None:
        spec["onnx_path"] = _MC.ONNX_SIM
    if mode_key == "v6.3-int8":
        base = _get_onnx_default() if _MC is None else _MC.ONNX_SIM
        if base:
            d = os.path.dirname(base)
            int8 = os.path.join(d, "inference_model.int8.onnx")
            spec["onnx_path"] = int8 if os.path.exists(int8) else base
    mp, pp, src, onnx = _default_model_paths()
    if os.path.exists(mp):
        SETTINGS["model_path"] = mp
        SETTINGS["rfdetr_predict_py"] = pp
        SETTINGS["rfdetr_src"] = src
    SETTINGS["variant"] = spec["label"]
    SETTINGS["detector"] = spec["detector"]
    for k in ("rfdetr_fp16", "rfdetr_res", "rfdetr_compile", "onnx_path"):
        if k in spec:
            SETTINGS[k] = spec[k]
        elif k.startswith("rfdetr"):
            SETTINGS[k] = False if k == "rfdetr_fp16" else None
    SETTINGS["onnx_providers"] = spec.get("onnx_providers")
    SETTINGS["onnx_int8"] = mode_key == "v6.3-int8"
    SETTINGS["roi_ref"] = [YELLOW_ROI_REF_W, YELLOW_ROI_REF_H]
    SETTINGS["roi_center"] = [YELLOW_ROI_W, YELLOW_ROI_H]
    return spec


def _sync_roi_ref_from_frame(frame_bgr):
    """依實際相機解析度等比縮放黃框(保持 1920×1080 上的比例)。"""
    if frame_bgr is None:
        return
    fh, fw = frame_bgr.shape[:2]
    sync_roi_for_frame(fw, fh)

