"""YOLO / RF-DETR 模型載入。"""

import os

from align.config import SETTINGS

_YOLO_CACHE = {}

def _load_yolo(model_path):
    """延遲載入並快取 YOLO 模型。需 pip install ultralytics torch。"""
    if model_path in _YOLO_CACHE:
        return _YOLO_CACHE[model_path]
    from ultralytics import YOLO          # 沒裝時這行會丟 ImportError,由呼叫端處理
    model = YOLO(model_path)
    _YOLO_CACHE[model_path] = model
    return model


# ── RF-DETR 偵測後端(v6 = 使用者既有 nmosv8 / DINOv3 pipeline)─────────────────
#   需在 rfdetrv41121 conda env 執行(已含 torch+cv2+tkinter+pyserial)。
#   ★ 關鍵:權重是 DINOv3(dnv3s, patch16)訓練,必須用「本地 DINOv3 版 rfdetr 原始碼」
#     + 會從 checkpoint args 讀 encoder=dinov3_windowed_small/resolution=768 的 predict.py。
#     若誤用 pip 版 rfdetr(DINOv2/patch14)-> backbone 權重靜默丟棄 -> 信心崩到 ~0.1。
_RFDETR_CACHE = {}
_RFDETR_CLASS_NAMES = {}   # cache_key -> list[str]  (nmosv8 類別名,來自 predict.py)
_PRELOAD_RESULT = None   # launch_in_cv4() 在開 UI 前預載的結果

def _optimize_rfdetr(model):
    """(v6.1)依 SETTINGS 對已載入的 RF-DETR 做 FP16 / 降解析度 提速。
    全程 try/except:任何一步失敗就保持原 fp32/原解析度,不影響可用性。"""
    fp16    = bool(SETTINGS.get("rfdetr_fp16"))
    res     = SETTINGS.get("rfdetr_res")
    compile = bool(SETTINGS.get("rfdetr_compile"))
    if not (fp16 or res or compile):
        return model
    try:
        import torch as _torch
        if res:                                   # 降解析度要在 optimize 之前設好
            try:
                model.model.resolution = int(res)
            except Exception:
                pass
        dtype = _torch.float16 if fp16 else _torch.float32
        model.optimize_for_inference(compile=compile, dtype=dtype)
        _r = getattr(getattr(model, "model", None), "resolution", "?")
        print(f"[RF-DETR] 加速已套用:fp16={fp16} res={_r} compile={compile}")
    except Exception as e:
        print(f"[RF-DETR] 加速套用失敗,退回 fp32/原解析度:{e}")
        try:
            model.remove_optimized_model()
        except Exception:
            pass
    return model


def _rfdetr_cache_key(model_path, model_type, predict_py, rfdetr_src):
    return (model_path, model_type, predict_py, rfdetr_src,
            bool(SETTINGS.get("rfdetr_fp16")), SETTINGS.get("rfdetr_res"),
            bool(SETTINGS.get("rfdetr_compile")))


def _attach_class_names(model, class_names_map, cache_key=None):
    """把 predict.py load_model 回傳的 nmosv8 類別表掛到 model 上供推論用。"""
    if not class_names_map:
        return
    if isinstance(class_names_map, dict):
        max_id = max(class_names_map.keys())
        ordered = [class_names_map.get(i, f"class_{i}") for i in range(max_id + 1)]
    else:
        ordered = list(class_names_map)
    model._wafer_class_names = ordered
    if cache_key is not None:
        _RFDETR_CLASS_NAMES[cache_key] = ordered


def _rfdetr_class_names(model, cache_key=None):
    """取得 nmosv8 類別名 list;優先 predict.py 的 map,不用 COCO 預設 dict。"""
    if cache_key and cache_key in _RFDETR_CLASS_NAMES:
        return _RFDETR_CLASS_NAMES[cache_key]
    names = getattr(model, "_wafer_class_names", None)
    if names:
        return names
    raw = getattr(model, "class_names", None)
    if isinstance(raw, list) and raw and raw[0] in ("nmos", "cccc-cFj4"):
        return raw
    if isinstance(raw, dict) and raw.get(0) == "nmos":
        max_id = max(raw.keys())
        return [raw.get(i, f"class_{i}") for i in range(max_id + 1)]
    return None


def _load_rfdetr(model_path, model_type="small", predict_py=None, rfdetr_src=None):
    """延遲載入並快取 RF-DETR 模型。
    優先重用使用者 predict.py 的 load_model()(正確處理 encoder/resolution/類別數);
    失敗則退回 RFDETR<Type>(pretrain_weights=...)。
    rfdetr_src: 本地 DINOv3 版 rfdetr 套件所在資料夾,會插到 sys.path 最前面,
                確保 `import rfdetr` 取到本地 DINOv3 版而非 pip 的 DINOv2 版。"""
    # 快取鍵含加速參數,改 fp16/res/compile 會重建((2)-2 [OK]套用後生效)
    key = _rfdetr_cache_key(model_path, model_type, predict_py, rfdetr_src)
    if key in _RFDETR_CACHE:
        return _RFDETR_CACHE[key]
    # ★ 先讓本地 DINOv3 rfdetr 蓋過 pip 版(務必在任何 import rfdetr 之前)
    if rfdetr_src and os.path.isdir(rfdetr_src) and rfdetr_src not in sys.path:
        sys.path.insert(0, rfdetr_src)
    model = None
    # (1) 重用使用者 predict.py 的 load_model(最貼近原 pipeline)
    if predict_py and os.path.exists(predict_py):
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_user_rfdetr_predict", predict_py)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)            # __main__ 有 guard,不會跑 argparse
            if hasattr(mod, "load_model"):
                # 先從權重檔讀真實類別數,避免 load_model 預設 16 而把偵測頭重初始化成亂數
                num_classes = None
                try:
                    import torch as _torch
                    ckpt = _torch.load(model_path, map_location="cpu", weights_only=False)
                    sd = mod._get_state_dict_any(ckpt)
                    num_classes = mod._extract_expected_classes(sd, 16) - 1  # 扣背景
                except Exception:
                    num_classes = None
                ret = mod.load_model(model_path, model_type=model_type, num_classes=num_classes)
                if isinstance(ret, (tuple, list)):
                    model = ret[0]
                    cnames = ret[2] if len(ret) >= 3 else None
                    _attach_class_names(model, cnames, cache_key=key)
                else:
                    model = ret
        except Exception:
            model = None                            # 退回 (2)
    # (2) 直接用 rfdetr 套件 API（禁止 pretrain_weights=checkpoint，避免 90 類 COCO 頭被重初始化）
    if model is None:
        from rfdetr import (RFDETRNano, RFDETRSmall, RFDETRBase,
                            RFDETRMedium, RFDETRLarge)
        cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase,
               "medium": RFDETRMedium, "large": RFDETRLarge}.get(model_type, RFDETRSmall)
        import torch as _torch
        ckpt = _torch.load(model_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
        nc = 11
        try:
            if predict_py and os.path.exists(predict_py):
                import importlib.util
                spec = importlib.util.spec_from_file_location("_user_rfdetr_predict2", predict_py)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                nc = mod._extract_expected_classes(sd, 12) - 1
        except Exception:
            pass
        ad = {}
        args = ckpt.get("args") if isinstance(ckpt, dict) else None
        if args is not None:
            ad = vars(args) if hasattr(args, "__dict__") else (args if isinstance(args, dict) else {})
        kw = {}
        if ad.get("encoder"):
            kw["encoder"] = ad["encoder"]
        if ad.get("resolution"):
            kw["resolution"] = ad["resolution"]
        model = cls(num_classes=nc, pretrain_weights=None, **kw)
        if isinstance(sd, dict):
            try:
                model.model.model.load_state_dict(
                    {**model.model.model.state_dict(),
                     **{k: v for k, v in sd.items()
                        if k in model.model.model.state_dict()
                        and v.shape == model.model.model.state_dict()[k].shape}},
                    strict=False)
            except Exception:
                pass
    model = _optimize_rfdetr(model)        # (v6.1)FP16 / 降解析度提速(失敗自動退回)
    _RFDETR_CACHE[key] = model
    return model

