"""CV5 統一啟動參數 — run_cv5.sh / main.py / v6_detection.py 共用。"""

import os

_BOOTSTRAP_DONE = False


def apply_env_defaults():
    """相機與對焦相關環境變數(可被使用者 shell 覆寫)。"""
    os.environ.setdefault("FOCUS_EVERY_N_FRAMES", "3")
    os.environ.setdefault("CAMERA_WIDTH", "1920")
    os.environ.setdefault("CAMERA_HEIGHT", "1080")
    os.environ.setdefault("PREVIEW_MAX_WIDTH", "1920")
    os.environ.setdefault("AF_PROFILE", "normal")


def apply_workflow_defaults():
    """v6 閉環對位流程的 SETTINGS(偵測 / 置中 / 模型路徑)。"""
    from align.config import SETTINGS, YELLOW_ROI_W, YELLOW_ROI_H, YELLOW_ROI_REF_W, YELLOW_ROI_REF_H
    from align.detection.helpers import _default_model_paths
    from align.detection.modes import apply_rfdetr_mode

    try:
        import models_config as mc
        mc.apply_hf_env()
    except ImportError:
        mc = None

    apply_rfdetr_mode("v6.2")

    mp, pp, src, onnx = _default_model_paths()
    patch = {
        "axis_swap": True,
        "closed_loop": False,
        "detector": "rfdetr_onnx",
        "clip_margin": 3,
        "clip_push_frac": 0.30,
        "class_ratios": {"nmos": [1.16, 1.27], "dienumber": [1.66, 2.02],
                         "nmos_number": [0.45, 0.58]},
        "class_ratios_hw": {"nmos_number": [1.70, 2.30], "dienumber": [0.48, 0.62]},
        "yolo_conf": 0.25,
        "rfdetr_fp16": False,
        "rfdetr_res": None,
        "rfdetr_compile": False,
        "roi_ref": [YELLOW_ROI_REF_W, YELLOW_ROI_REF_H],
        "roi_center": [YELLOW_ROI_W, YELLOW_ROI_H],
        "variant": "v6 RF-DETR (nmosv8/DINOv3) closed-loop",
        "auto_start_detection": True,
        "center_motor_speed_us": 11000,
        "center_step_per_px_x": 0.6,
        "center_step_per_px_y": 0.6,
        "center_min_steps": 4,
        "center_max_steps": 80,
        "center_large_off_px": 180.0,
        "center_cover_frac": 0.35,
        "center_offset_jump_px": 120.0,
        "center_lock_secs": 60.0,
        "center_lock_min_area": 150000,
        "auto_center_iters": 20,
        "auto_center_tol_px": 5.0,
        "center_negate_x": True,
        "center_negate_y": True,
        "center_auto_flip": True,
        "use_byte_track": True,
    }
    if mc is not None:
        patch["class_names"] = list(mc.CLASS_NAMES)
        patch["track_classes"] = list(mc.ANCHOR_CLASSES)
        if os.path.exists(mc.CHECKPOINT):
            patch["model_path"] = mc.CHECKPOINT
        if os.path.exists(mc.PREDICT_PY):
            patch["rfdetr_predict_py"] = mc.PREDICT_PY
        if os.path.isdir(mc.RFDETR_SRC):
            patch["rfdetr_src"] = mc.RFDETR_SRC
        if os.path.exists(mc.ONNX_SIM):
            patch["onnx_path"] = mc.ONNX_SIM
    else:
        if os.path.exists(mp):
            patch["model_path"] = mp
        if pp and os.path.exists(pp):
            patch["rfdetr_predict_py"] = pp
        if src and os.path.isdir(src):
            patch["rfdetr_src"] = src
        if onnx and os.path.exists(onnx):
            patch["onnx_path"] = onnx

    SETTINGS.update(patch)


def bootstrap_workflow(*, preload_model: bool = True, af_profile: str | None = None):
    """一次套用環境 + SETTINGS + AF profile;啟動前可選預檢權重/預載模型。"""
    global _BOOTSTRAP_DONE
    if _BOOTSTRAP_DONE:
        return
    apply_env_defaults()
    apply_workflow_defaults()

    from align.config import SETTINGS
    from autofocus_controller import apply_af_profile
    prof = af_profile or os.environ.get("AF_PROFILE", "normal")
    apply_af_profile(prof)
    print(f"[startup] AF profile: {prof}")
    print(f"[startup] workflow variant: {SETTINGS.get('variant')}")

    if preload_model:
        from align.detection.verify import preload_rfdetr_before_ui
        preload_rfdetr_before_ui()
    try:
        from align.logging import log_session_start
        from align.detection.verify import _preload_mode
        import sys
        daemon = os.environ.get("CV5_MODEL_DAEMON", "")
        extra = f"daemon={daemon or 'off'}"
        log_session_start(
            python=sys.executable,
            preload_mode=_preload_mode() if preload_model else "none",
            extra=extra,
        )
    except Exception:
        pass

    _BOOTSTRAP_DONE = True
