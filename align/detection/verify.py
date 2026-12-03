"""RF-DETR / ONNX 預載與驗證。"""

import os
import time

import cv2
import numpy as np

from align.config import SETTINGS, YELLOW_ROI_W, YELLOW_ROI_H
from align.roi import crop_center_roi as _crop_center_roi
from align.detection.models import (
    _load_rfdetr, _rfdetr_cache_key, _rfdetr_class_names, _RFDETR_CACHE,
)
from align.detection.onnx import (
    _ONNX_CACHE, _IMAGENET_MEAN, _IMAGENET_STD,
    _onnx_providers_resolve, _load_onnx_session, _onnx_class_names,
)

_PRELOAD_RESULT = None


def _onnx_input_resolution(sess, default: int = 512) -> int:
    """從 session(含 daemon proxy)解析輸入解析度。"""
    try:
        sh = sess.get_inputs()[0].shape
        if sh is not None and len(sh) > 2:
            dim = sh[2]
            if isinstance(dim, int) and dim > 0:
                return dim
    except Exception:
        pass
    meta = getattr(sess, "_meta", None)
    if isinstance(meta, dict):
        ish = meta.get("input_shape")
        if ish and len(ish) > 2 and isinstance(ish[2], int) and ish[2] > 0:
            return ish[2]
    return int(SETTINGS.get("rfdetr_res") or default)


def _skip_infer_on_load() -> bool:
    """UI 載入模型時是否跳過試推論(預設跳過以加快啟動)。"""
    v = os.environ.get("CV5_PRELOAD_INFER", "0").strip().lower()
    return v not in {"1", "true", "yes", "full"}


def _preload_mode() -> str:
    """CV5_PRELOAD_MODEL: 0|weights|session|full (預設 weights)。"""
    v = os.environ.get("CV5_PRELOAD_MODEL", "weights").strip().lower()
    if v in {"0", "false", "no", "off", "none"}:
        return "none"
    if v in {"1", "true", "yes", "full"}:
        return "full"
    if v in {"session", "load"}:
        return "session"
    return "weights"


def check_model_weights(det=None, *, import_ort: bool = True) -> dict:
    """只檢查權重檔;可選是否 import onnxruntime。"""
    import sys
    det = det or SETTINGS.get("detector", "rfdetr_onnx")
    result = {"ok": False, "error": None, "detector": det, "weights_only": True}
    if det == "rfdetr_onnx":
        onnx_path = SETTINGS.get("onnx_path")
        if not onnx_path or not os.path.exists(onnx_path):
            result["error"] = f"ONNX weights missing: {onnx_path}"
            return result
        if import_ort:
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                result["error"] = (
                    f"onnxruntime not installed · Python={sys.executable}\n"
                    "Run: ./run_cv5.sh or scripts/setup_venv.sh")
                return result
        result["onnx_path"] = onnx_path
        result["weight_file"] = os.path.basename(onnx_path)
        mp = SETTINGS.get("model_path")
        if mp and os.path.exists(mp):
            result["model_path"] = mp
            result["weight_file"] = os.path.basename(mp)
        result["ok"] = True
    elif det == "rfdetr":
        mp = SETTINGS.get("model_path")
        if not mp or not os.path.exists(mp):
            result["error"] = f"model_path not found: {mp}"
            return result
        result["model_path"] = mp
        result["weight_file"] = os.path.basename(mp)
        result.update(_read_ckpt_meta(mp))
        result["ok"] = True
    else:
        result["error"] = f"unsupported detector: {det}"
    return result


def _apply_v6_torch_defaults():
    """Force unaccelerated v6 torch flags for verify. Returns saved values to restore."""
    keys = ("rfdetr_fp16", "rfdetr_res", "rfdetr_compile")
    saved = {k: SETTINGS.get(k) for k in keys}
    SETTINGS["rfdetr_fp16"] = False
    SETTINGS["rfdetr_res"] = None
    SETTINGS["rfdetr_compile"] = False
    # predict.py 會讀 RFDETR_RESOLUTION 環境變數覆寫解析度(常見 512);v6 要沿用 ckpt 768
    removed = os.environ.pop("RFDETR_RESOLUTION", None)
    if removed:
        print(f"[RF-DETR] Cleared env RFDETR_RESOLUTION={removed} (v6 uses checkpoint default)")
        saved["_cleared_env_res"] = removed
    return saved


def _restore_v6_torch_defaults(saved):
    if not saved:
        return
    for k, v in saved.items():
        if k == "_cleared_env_res":
            continue   # 不還原,避免又被降成 512
        SETTINGS[k] = v


def _read_ckpt_meta(model_path):
    """從 .pth 讀 encoder / resolution 等,供 UI 顯示與除錯。"""
    meta = {
        "weight_file": os.path.basename(model_path),
        "weight_dataset": os.path.basename(os.path.dirname(model_path)),
    }
    try:
        import torch
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        args = ckpt.get("args") if isinstance(ckpt, dict) else None
        if args is not None and hasattr(args, "__dict__"):
            ad = vars(args)
        elif isinstance(args, dict):
            ad = args
        else:
            ad = {}
        meta["encoder"] = ad.get("encoder")
        meta["ckpt_resolution"] = ad.get("resolution")
    except Exception as e:
        meta["ckpt_read_error"] = str(e)
    return meta


def format_model_info(result, compact=False):
    """Human-readable model summary for UI / terminal."""
    if not result:
        return "Model: (no info)"
    if not result.get("ok"):
        mp = result.get("model_path") or SETTINGS.get("model_path") or "?"
        err = result.get("error") or "unknown"
        if compact:
            return f"FAILED · {os.path.basename(str(mp))} · {err}"
        return f"Model: FAILED\nWeight: {os.path.basename(str(mp))}\nError: {err}"
    if compact:
        res = result.get("resolution") or result.get("ckpt_resolution") or "?"
        load_ms = result.get("load_ms", 0)
        infer_ms = result.get("infer_ms", 0)
        mode = SETTINGS.get("variant") or "v6"
        return (f"{mode} · res={res} · {load_ms:.0f}/{infer_ms:.0f}ms "
                f"(load/infer) · ROI {YELLOW_ROI_W}×{YELLOW_ROI_H}")
    names = result.get("class_names_preview") or []
    name_str = ", ".join(names) if names else "?"
    return (
        f"Model: nmosv8 RF-DETR (DINOv3)\n"
        f"Backend: {result.get('rfdetr_src_short') or ('onnx' if result.get('onnx_path') else 'torch')}\n"
        f"Weight: {result.get('weight_file') or (os.path.basename(result['onnx_path']) if result.get('onnx_path') else '?')}\n"
        f"Encoder: {result.get('encoder') or '?'}\n"
        f"Ckpt res: {result.get('ckpt_resolution') or '?'}  →  runtime: {result.get('resolution') or '?'}\n"
        f"Classes ({result.get('classes') or '?'}): {name_str}\n"
        f"Pipeline: {result.get('predict_py') or result.get('onnx_path') or '?'}"
    )


def preload_rfdetr_before_ui(det=None):
    """在 Tk 主視窗出現前預檢/預載。結果存 _PRELOAD_RESULT。"""
    global _PRELOAD_RESULT
    mode = _preload_mode()
    det = det or SETTINGS.get("detector", "rfdetr_onnx")
    if mode == "none":
        return None
    if mode == "weights":
        print(f"[RF-DETR] Weights check only ({det})…", flush=True)
        t0 = time.time()
        _PRELOAD_RESULT = check_model_weights(det, import_ort=False)
        elapsed = time.time() - t0
        if _PRELOAD_RESULT.get("ok"):
            wt = _PRELOAD_RESULT.get("weight_file") or "?"
            print(f"[RF-DETR] Weights OK ({elapsed:.2f}s): {wt}", flush=True)
        else:
            print(f"[RF-DETR] Weights FAILED ({elapsed:.2f}s): "
                  f"{_PRELOAD_RESULT.get('error')}", flush=True)
        return _PRELOAD_RESULT
    skip_infer = mode != "full"
    print(f"[RF-DETR] Preloading before UI ({det}, ROI {YELLOW_ROI_W}×{YELLOW_ROI_H}"
          f"{', no infer' if skip_infer else ''})…", flush=True)
    t0 = time.time()
    _PRELOAD_RESULT = verify_rfdetr(det, skip_infer=skip_infer or (det == "rfdetr"))
    elapsed = time.time() - t0
    if _PRELOAD_RESULT.get("ok"):
        print(f"[RF-DETR] Preload OK ({elapsed:.1f}s):\n"
              + format_model_info(_PRELOAD_RESULT), flush=True)
    else:
        print(f"[RF-DETR] Preload FAILED ({elapsed:.1f}s): "
              f"{_PRELOAD_RESULT.get('error')}", flush=True)
    return _PRELOAD_RESULT


def verify_rfdetr(det="rfdetr", test_frame_bgr=None, skip_infer=False):
    """Load + one test inference. Returns {ok, error, load_ms, infer_ms, classes, resolution}."""
    import time
    import sys
    result = {"ok": False, "error": None, "load_ms": 0.0, "infer_ms": 0.0,
              "classes": None, "resolution": None, "python": sys.executable}
    try:
        if det == "rfdetr":
            mp = SETTINGS.get("model_path")
            if not mp:
                result["error"] = "model_path not set"
                return result
            if not os.path.exists(mp):
                result["error"] = f"model_path not found: {mp}"
                return result
            # v6 基準(res=None)時清掉環境變數,避免被降成 512;v6.1 等模式保留 SETTINGS
            if SETTINGS.get("rfdetr_res") is None:
                removed = os.environ.pop("RFDETR_RESOLUTION", None)
                if removed:
                    print(f"[RF-DETR] Cleared env RFDETR_RESOLUTION={removed} (use checkpoint default)")
            meta = _read_ckpt_meta(mp)
            t0 = time.time()
            model = _load_rfdetr(
                mp,
                SETTINGS.get("rfdetr_model_type", "small"),
                SETTINGS.get("rfdetr_predict_py"),
                SETTINGS.get("rfdetr_src"),
            )
            result["load_ms"] = (time.time() - t0) * 1000.0
            result.update(meta)
            result["model_path"] = mp
            result["rfdetr_src"] = SETTINGS.get("rfdetr_src")
            result["rfdetr_src_short"] = os.path.basename(SETTINGS.get("rfdetr_src") or "") or "?"
            result["predict_py"] = SETTINGS.get("rfdetr_predict_py")
            ckey = _rfdetr_cache_key(
                mp, SETTINGS.get("rfdetr_model_type", "small"),
                SETTINGS.get("rfdetr_predict_py"), SETTINGS.get("rfdetr_src"))
            names = _rfdetr_class_names(model, ckey)
            result["classes"] = len(names) if names else None
            if names:
                preview = list(names)[:8]
                if len(names) > 8:
                    preview.append(f"+{len(names)-8}")
                result["class_names_preview"] = preview
            result["resolution"] = getattr(getattr(model, "model", None), "resolution", None)
            if test_frame_bgr is None:
                test_frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            if not skip_infer:
                crop, _, _ = _crop_center_roi(test_frame_bgr)
                t1 = time.time()
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                model.predict(rgb, threshold=float(SETTINGS.get("yolo_conf", 0.5)))
                result["infer_ms"] = (time.time() - t1) * 1000.0
            result["ok"] = True
        elif det == "rfdetr_onnx":
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                py = sys.executable
                result["error"] = (
                    f"onnxruntime not installed (Python: {py}). "
                    "Use: conda activate rfdetrv41121 or ./run_cv5.sh")
                return result
            onnx_path = SETTINGS.get("onnx_path")
            if not onnx_path or not os.path.exists(onnx_path):
                result["error"] = f"onnx_path not found: {onnx_path}"
                return result
            t0 = time.time()
            sess = _load_onnx_session(onnx_path, _onnx_providers_resolve())
            result["load_ms"] = (time.time() - t0) * 1000.0
            res = _onnx_input_resolution(sess)
            result["resolution"] = res
            result["onnx_path"] = onnx_path
            result["weight_file"] = os.path.basename(onnx_path)
            mp = SETTINGS.get("model_path")
            if mp and os.path.exists(mp):
                result["model_path"] = mp
                meta = _read_ckpt_meta(mp)
                result.update(meta)
            names = _onnx_class_names()
            if names:
                result["classes"] = len(names)
                preview = list(names)[:8]
                if len(names) > 8:
                    preview.append(f"+{len(names)-8}")
                result["class_names_preview"] = preview
            result["rfdetr_src_short"] = "onnx"
            result["predict_py"] = SETTINGS.get("rfdetr_predict_py")
            if test_frame_bgr is None:
                test_frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            if not skip_infer:
                crop, _, _ = _crop_center_roi(test_frame_bgr)
                fh, fw = crop.shape[:2]
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rs = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_LINEAR)
                rs = (rs - np.array(_IMAGENET_MEAN, np.float32)) / np.array(_IMAGENET_STD, np.float32)
                inp = np.ascontiguousarray(rs.transpose(2, 0, 1)[None])
                iname = sess.get_inputs()[0].name
                onames = [o.name for o in sess.get_outputs()]
                t1 = time.time()
                sess.run(onames, {iname: inp})
                result["infer_ms"] = (time.time() - t1) * 1000.0
            result["provider"] = getattr(sess, "_active_provider", None) or (
                sess.get_providers()[0] if sess.get_providers() else "?")
            result["ok"] = True
        else:
            result["error"] = f"unsupported detector for verify: {det}"
    except Exception as e:
        result["error"] = str(e)
        if "onnxruntime" in str(e).lower() or "No module named" in str(e):
            result["error"] += (
                f" — check conda env rfdetrv41121 (current: {sys.executable})")
    return result


def check_detection_ready(det=None) -> tuple[bool, str]:
    """啟動前快速檢查權重檔(不載入模型)。"""
    r = check_model_weights(det, import_ort=False)
    return r.get("ok", False), r.get("error") or "OK"


def unload_rfdetr(det="rfdetr"):
    """Clear model cache and release GPU memory."""
    try:
        from align.detection.model_client import unload_via_daemon, use_model_daemon
        if use_model_daemon():
            unload_via_daemon()
    except Exception:
        pass
    if det == "rfdetr":
        _RFDETR_CACHE.clear()
        _RFDETR_CLASS_NAMES.clear()
    elif det == "rfdetr_onnx":
        _ONNX_CACHE.clear()
    else:
        _RFDETR_CACHE.clear()
        _ONNX_CACHE.clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
