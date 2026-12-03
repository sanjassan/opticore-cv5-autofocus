"""ONNX Runtime 推理 session。"""

import os

from align.config import SETTINGS
from align.logging import det_log as _det_log

# ── ONNX Runtime GPU 後端(v6.2 = detector="rfdetr_onnx")──────────────────────
#   把 RF-DETR 匯出成 ONNX(export_rfdetr_onnx.py),用 onnxruntime-gpu(CUDA EP)跑。
#   實測:同 fp32 精度(top conf 0.975)且比 torch 更快(GB10 上 512:15ms vs 18ms)。
_ONNX_CACHE = {}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)

def _onnx_providers_resolve(spec=None):
    """Resolve onnx_providers setting: None | 'tensorrt' | explicit list."""
    spec = spec or {}
    if os.environ.get("ONNX_FORCE_CPU", "").strip() in {"1", "true", "yes"}:
        return ["CPUExecutionProvider"]
    want = spec.get("onnx_providers") or SETTINGS.get("onnx_providers")
    if isinstance(want, (list, tuple)):
        return list(want)
    import onnxruntime as ort
    avail = ort.get_available_providers()
    out = []
    use_trt = want == "tensorrt" or want is True
    if use_trt and "TensorrtExecutionProvider" in avail:
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "onnx", "trt_cache")
        os.makedirs(cache, exist_ok=True)
        out.append(("TensorrtExecutionProvider", {
            "trt_fp16_enable": True,
            "trt_int8_enable": spec.get("onnx_int8") or SETTINGS.get("onnx_int8", False),
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache,
        }))
    if "CUDAExecutionProvider" in avail:
        out.append(("CUDAExecutionProvider", {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }))
    out.append("CPUExecutionProvider")
    return out


def _onnx_provider_cache_key(providers):
    """Hashable cache key (provider option dicts are not hashable)."""
    if not providers:
        return None
    parts = []
    for p in providers:
        if isinstance(p, tuple):
            parts.append(p[0])
        else:
            parts.append(str(p))
    return tuple(parts)


def _load_onnx_session(onnx_path, providers=None):
    """延遲建立並快取 onnxruntime InferenceSession。
    providers=None -> CUDA(+TensorRT if SETTINGS requests).
    CV5_MODEL_DAEMON=1 時優先連常駐 daemon。"""
    if not providers:
        providers = _onnx_providers_resolve()
    key = (onnx_path, _onnx_provider_cache_key(providers))
    if key in _ONNX_CACHE:
        return _ONNX_CACHE[key]
    try:
        from align.detection.model_client import load_via_daemon, use_model_daemon
        if use_model_daemon():
            proxy = load_via_daemon(onnx_path)
            if proxy is not None:
                _det_log(f"ONNX via daemon provider={proxy._active_provider} "
                         f"path={os.path.basename(onnx_path)}")
                _ONNX_CACHE[key] = proxy
                return proxy
    except Exception as e:
        _det_log(f"ONNX daemon fallback local: {e}")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    try:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    except Exception:
        pass
    try:
        sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
    except Exception as e:
        if any("Tensorrt" in str(p) or (isinstance(p, tuple) and "Tensorrt" in p[0])
               for p in providers):
            _det_log(f"ONNX TensorRT failed ({e}) → fallback CUDA")
            providers = [p for p in providers
                         if p != "TensorrtExecutionProvider"
                         and not (isinstance(p, tuple) and "Tensorrt" in p[0])]
            if "CUDAExecutionProvider" not in providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            sess = ort.InferenceSession(onnx_path, sess_options=so, providers=providers)
        else:
            raise
    ep = sess.get_providers()
    _det_log(f"ONNX session providers={ep[0] if ep else '?'} path={os.path.basename(onnx_path)}")
    _ONNX_CACHE[key] = sess
    sess._active_provider = ep[0] if ep else "?"
    return sess


def _onnx_class_names():
    """ONNX 後端沒載 torch 模型,類別名稱來源:(1)SETTINGS['class_names']
    (2)從 model_path checkpoint 的 args.class_names 讀。讀不到回 None(改用編號字串)。"""
    names = SETTINGS.get("class_names")
    if names:
        return list(names)
    mp = SETTINGS.get("model_path")
    if mp and os.path.exists(mp):
        try:
            import torch as _torch
            a = _torch.load(mp, map_location="cpu", weights_only=False).get("args")
            a = a if isinstance(a, dict) else vars(a)
            cn = a.get("class_names")
            if cn:
                SETTINGS["class_names"] = list(cn)   # 快取回 SETTINGS,免每次讀檔
                return list(cn)
        except Exception:
            pass
    return None
