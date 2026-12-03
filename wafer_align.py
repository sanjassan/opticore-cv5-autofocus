"""
wafer_align.py  ─  晶圓每次放片的自動對位工具
═══════════════════════════════════════════════
每次放片前跑一次(約 2-3 分鐘):
  1. 使用者把載台大概對到 L4 附近(± 2mm 以內即可)
  2. 連相機 + 連馬達
  3. 按「自動對位」:
       (1) 校正影像座標系(X/Y 各動一下)
       (2) 找 L4 -> 自動置中
       (3) 移到 L5 -> 找 L5 -> 量實際 vec_a
       (4) 回 L4 -> 移到 K4 -> 找 K4 -> 量實際 vec_b
  4. 按「存檔」-> 產生 session_*.json -> wafer_scan.py 讀取

模板來源:calibrate_xy_gui.py 截圖(snap_*.png),首次使用需先截圖一次。
"""

import os, sys, time, json, queue, threading, datetime

def _bootstrap_tensorrt_lib_path():
    """Prepend tensorrt_libs to LD_LIBRARY_PATH before onnxruntime loads."""
    try:
        import glob
        import tensorrt
        base = os.path.dirname(tensorrt.__file__)
        hits = glob.glob(base.replace("tensorrt", "tensorrt_libs"))
        if hits:
            lp = hits[0]
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            if lp not in cur.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{lp}:{cur}" if cur else lp
    except Exception:
        pass

_bootstrap_tensorrt_lib_path()
import tkinter as tk
from tkinter import ttk, messagebox
import tkinter.font as tkfont
import numpy as np

from align.overlay import (
    CENTER_STATUS, center_status_set,
    draw_center_status_banner, draw_center_guide,
)
from align.config import (
    SETTINGS, WORKFLOW_STEPS, X_AXIS, Y_AXIS,
    SNAP_REFS, CALIB_JSON, TEMPLATE_HALF, MATCH_THRESH,
    YELLOW_ROI_W, YELLOW_ROI_H, YELLOW_ROI_REF_W, YELLOW_ROI_REF_H,
    JOG_DIRS, yellow_roi_rect, sync_roi_for_frame, roi_size_for_frame,
)
from align.centering import (
    compute_center_offset, bbox_center_offset,
    pause_deskew_updates, deskew_updates_paused,
)
from align.roi import (
    box_inside_roi_strict as _box_inside_roi_strict,
    box_anchor_visible as _box_anchor_visible,
    crop_center_roi as _crop_center_roi,
)
from align.logging import det_log as _det_log

# Standalone AlignGUI window only — embed mode uses CV4 camera (see microscope_ui).
# Do NOT force low resolution here; it would poison CV4 when imported first.
os.environ.setdefault("CAMERA_WIDTH", "1920")
os.environ.setdefault("CAMERA_HEIGHT", "1080")
os.environ.setdefault("CAMERA_FPS", "30")
os.environ.setdefault("PREVIEW_MAX_WIDTH", "1920")
os.environ.setdefault("FOCUS_EVERY_N_FRAMES", "100000")

DET_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_detection_logs")
try:
    import cv2; cv2.setNumThreads(2)
except Exception:
    pass

from PIL import Image, ImageTk
from camera_core import CameraManager, OUTPUT_DIR
import calibrate_xy as cal
import alignment as aln

_ONNX_DEFAULT = None  # 延遲設定,見 _init_model_paths()


def _init_model_paths():
    """載入 models_config 本地路徑,並設定 HF cache。"""
    global _ONNX_DEFAULT
    try:
        import models_config as mc
        mc.apply_hf_env()
        _ONNX_DEFAULT = mc.ONNX_SIM
        return mc
    except ImportError:
        _ONNX_DEFAULT = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models", "onnx", "inference_model.sim.onnx")
        return None


_MC = _init_model_paths()


# ── align/ 套件 re-export(向後相容 facade)────────────────────────────────────
from align.imaging import (
    _gray, _prep, _crop_center, _remove_crosshair, load_templates, find_template,
)
from align.detection.modes import RFDETR_MODES, apply_rfdetr_mode, _sync_roi_ref_from_frame
from align.detection.models import (
    _load_yolo, _load_rfdetr, _optimize_rfdetr, _rfdetr_cache_key,
    _attach_class_names, _rfdetr_class_names, _RFDETR_CACHE, _RFDETR_CLASS_NAMES,
    _YOLO_CACHE, _PRELOAD_RESULT,
)
from align.detection.helpers import (
    _unpack_overlay, _display_label, _default_model_paths,
    anchor_centered_for_sub_overlay, anchor_needs_nav_hint, _offset_zone_text,
)
from align.deskew import (
    _synthetic_corners_from_angle, _pack_rotation_result, _draw_rotated_overlay,
    estimate_box_rotation, estimate_deskew_weighted, estimate_box_rotation_best,
    DESKEW_RECHECK_SECONDS, DESKEW_ANGLE_TOLERANCE, DESKEW_MIN_SAMPLES,
    DESKEW_FORCE_UPDATE_DELTA, DESKEW_SAMPLE_STABLE_SPREAD, DESKEW_OUTLIER_DEG,
    DESKEW_UPDATE_ALPHA, normalize_deskew_angle, deskew_tilt_from_corners,
    deskew_correction_angle, rotate_deskew_frame, deskew_map_point, deskew_map_aabb,
    deskew_yellow_region, DeskewTracker,
)
from align.detection.tracking import AnchorByteTracker, AnchorIoUTracker
from align.detection.onnx import (
    _ONNX_CACHE, _IMAGENET_MEAN, _IMAGENET_STD,
    _onnx_providers_resolve, _onnx_provider_cache_key, _load_onnx_session, _onnx_class_names,
)
from align.detection.verify import (
    _apply_v6_torch_defaults, _restore_v6_torch_defaults, _read_ckpt_meta,
    format_model_info, preload_rfdetr_before_ui, verify_rfdetr, unload_rfdetr,
)
from align.aligner import Aligner
from align.gui import AlignGUI


def launch_in_cv4():
    """開 CV4 主介面（與 main.py / run_cv5.sh 相同）。"""
    from align.startup import bootstrap_workflow
    bootstrap_workflow(preload_model=True)
    import main as _cv4          # CV5/main.py（sys.path 已含上層目錄）
    _cv4.main()


def main():
    """獨立測試視窗（開發用）。正式請用 launch_in_cv4() 走 CV4。"""
    root = tk.Tk()
    app  = AlignGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
