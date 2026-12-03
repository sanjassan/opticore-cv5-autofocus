"""把 nmosv8/DINOv3 RF-DETR 權重匯出成 ONNX(供 v6.2 用)。
用法:  python export_rfdetr_onnx.py [resolution]   # 預設 512
產出:  ../models/onnx/inference_model.sim.onnx
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa
import models_config as mc

RES = int(sys.argv[1]) if len(sys.argv) > 1 else 512
OUT = mc.ONNX_DIR
W = mc.CHECKPOINT

import torch as _torch
_orig_export = _torch.onnx.export
def _to_cuda(x):
    return x.to("cuda") if isinstance(x, _torch.Tensor) else (
        type(x)(_to_cuda(i) for i in x) if isinstance(x, (tuple, list)) else x)
def _legacy_export(model, args=None, *a, **k):
    k.setdefault("dynamo", False)
    try:
        model = model.to("cuda"); args = _to_cuda(args)
    except Exception:
        pass
    return _orig_export(model, args, *a, **k)
_torch.onnx.export = _legacy_export

mc.apply_hf_env()
wa.SETTINGS.update(
    model_path=W,
    rfdetr_model_type="small",
    rfdetr_predict_py=mc.PREDICT_PY,
    rfdetr_src=mc.RFDETR_SRC,
)
m = wa._load_rfdetr(W, "small", mc.PREDICT_PY, mc.RFDETR_SRC)
m.model.resolution = RES
os.makedirs(OUT, exist_ok=True)
print(f"Exporting at resolution {RES} -> {OUT}")
m.export(output_dir=OUT, simplify=True, opset_version=17)
sim = os.path.join(OUT, "inference_model.sim.onnx")
print("DONE", sim if os.path.exists(sim) else OUT)
