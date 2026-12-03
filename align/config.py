"""對位流程全域設定與常數。"""

import os

from camera_core import OUTPUT_DIR

X_AXIS = "V5"
Y_AXIS = "V4"

SETTINGS = {
    "axis_swap": False,
    "flip_x": False,
    "flip_y": False,
    "backlash_x": None,
    "backlash_y": None,
    "seat_side": "+",
    "seat_margin": 40,
    "closed_loop": False,
    "center_step_per_px_x": 0.6,
    "center_step_per_px_y": 0.6,
    "center_min_steps": 4,
    "center_max_steps": 80,
    "center_large_off_px": 180.0,
    "center_cover_frac": 0.35,
    "center_lock_secs": 60.0,
    "detector": "template",
    "model_path": None,
    "target_class": None,
    "track_classes": None,
    "clip_margin": 3,
    "clip_push_frac": 0.30,
    "class_ratios": {"nmos": [1.16, 1.27], "dienumber": [1.66, 2.02],
                     "nmos_number": [0.45, 0.58]},
    "class_ratios_hw": {"nmos_number": [1.70, 2.30], "dienumber": [0.48, 0.62]},
    "ratio_clip_frac": 0.75,
    "yolo_conf": 0.25,
    "rfdetr_model_type": "small",
    "rfdetr_predict_py": None,
    "rfdetr_src": None,
    "roi_ref": [1920, 1080],
    "roi_center": [991, 557],
    "rfdetr_fp16": False,
    "rfdetr_res": None,
    "rfdetr_compile": False,
    "onnx_path": None,
    "onnx_providers": None,
    "onnx_num_select": 300,
    "class_names": None,
    "variant": "original",
    "deskew_auto_angle": True,
    "deskew_save_snapshots": False,
    "deskew_pause_until": 0.0,
    "deskew_freeze_display": False,
    "use_byte_track": True,
    "use_iou_tracker": False,
    "anchor_allow_clipped": True,
    "auto_center_iters": 20,
    "auto_center_tol_px": 5.0,
    "center_motor_speed_us": 11000,
    "center_negate_x": True,
    "center_negate_y": True,
    "center_auto_flip": False,
    "center_lock_iou_min": 0.15,
    "center_lock_min_area": 150000,
    "center_offset_jump_px": 80.0,
    "centerline_live_ms": 800,
    "centerline_live_max_off_px": 60.0,
    "center_probe_steps": 20,
    "center_probe_steps_y_mul": 2.0,
    "center_probe_axis_order": "y_first",
    "center_probe_startup_delay_s": 5.0,
    "center_probe_precheck_grabs": 10,
    "center_probe_precheck_grab_delay_s": 0.45,
    "center_probe_precheck_retry_wait_s": 20.0,
    "center_probe_precheck_max_cycles": 30,
    "center_probe_on_af_done": True,
    "center_probe_af_before_cal": True,
    "center_probe_af_max_s": 90.0,
    "center_phase_min_lap_var": 8.0,
    "center_probe_min_texture_score": 30.0,
    "center_probe_min_focus_score": 80.0,
    "center_probe_focus_score_fallback": False,
    "center_probe_adaptive_patch": True,
    "center_probe_patch_size": 192,
    "center_probe_patch_stride": 48,
    "center_probe_search_full_frame": True,
    "center_probe_retry_mul": 2,
    "center_probe_max_steps": 48,
    "center_probe_settle_s": 0.45,
    "center_probe_mode": "backlash_fast",
    "center_probe_backlash_repeats": 3,
    "center_probe_preload_steps": 16,
    "center_probe_takeup_steps": 8,
    "center_probe_settle_fast_s": 0.16,
    "center_probe_max_pps": 5.0,
    "center_probe_max_jump_px": 45.0,
    "center_probe_pps_ratio_max": 3.0,
    "center_probe_phase_fallback": True,
    "center_probe_shift_methods": ["phase_hann", "phase", "flow", "orb"],
    "center_probe_min_shift_response": 0.06,
    "center_probe_method_agree_px": 3.5,
    "center_probe_max_seg_jump_px": None,
    "center_probe_allow_partial": True,
    "center_probe_auto_flip_sign": True,
    "center_pps_ema_alpha": 0.4,
    "center_pps_x": None,
    "center_pps_y": None,
    "auto_start_detection": True,
}

SNAP_REFS = {
    "L4": os.path.join(OUTPUT_DIR, "snap_20260624_125634.png"),
    "L5": os.path.join(OUTPUT_DIR, "snap_20260624_125745.png"),
    "K4": os.path.join(OUTPUT_DIR, "snap_20260624_130103.png"),
}
CALIB_JSON = os.path.join(OUTPUT_DIR, "grid_calib_20260624_corrected.json")

TEMPLATE_HALF = 80
MATCH_THRESH = 0.50

YELLOW_ROI_W, YELLOW_ROI_H = 991, 557
YELLOW_ROI_REF_W, YELLOW_ROI_REF_H = 1920, 1080

WORKFLOW_STEPS = (
    "1. Autofocus (main window)",
    "2. Start detection",
    "3. Deskew lock (optional)",
    "4. Center platform",
    "5. Measure centerlines",
)

JOG_DIRS = {
    "up": ("I", "^", (0, +1)),
    "left": ("J", "<-", (-1, 0)),
    "down": ("K", "v", (0, -1)),
    "right": ("L", "->", (+1, 0)),
}


def yellow_roi_rect(fw, fh,
                    roi_w=YELLOW_ROI_W, roi_h=YELLOW_ROI_H,
                    ref_w=YELLOW_ROI_REF_W, ref_h=YELLOW_ROI_REF_H):
    rw = max(1, min(int(fw * roi_w / ref_w), fw))
    rh = max(1, min(int(fh * roi_h / ref_h), fh))
    x0 = (fw - rw) // 2
    y0 = (fh - rh) // 2
    return x0, y0, rw, rh


def roi_size_for_frame(fw, fh):
    """依解析度等比縮放黃框(基準 1920×1080 上 991×557)。"""
    x0, y0, rw, rh = yellow_roi_rect(fw, fh, YELLOW_ROI_W, YELLOW_ROI_H,
                                      YELLOW_ROI_REF_W, YELLOW_ROI_REF_H)
    return rw, rh


def sync_roi_for_frame(fw, fh):
    """確保 roi 使用基準尺寸;依畫面等比縮放由 yellow_roi_rect 計算(避免雙重縮放)。"""
    if fw <= 0 or fh <= 0:
        return
    SETTINGS["roi_ref"] = [YELLOW_ROI_REF_W, YELLOW_ROI_REF_H]
    SETTINGS["roi_center"] = [YELLOW_ROI_W, YELLOW_ROI_H]
    SETTINGS["_roi_frame"] = [int(fw), int(fh)]
