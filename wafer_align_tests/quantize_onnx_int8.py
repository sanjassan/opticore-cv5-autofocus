"""Dynamic INT8 quantization for RF-DETR ONNX (v6.3).
用法:
  python wafer_align_tests/quantize_onnx_int8.py
產出:
  models/onnx/inference_model.int8.onnx
然後在面板 Mode 選「v6.3 · ONNX/INT8」。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models_config as mc

SRC = mc.ONNX_SIM
DST = os.path.join(mc.ONNX_DIR, "inference_model.int8.onnx")

if not os.path.exists(SRC):
    print(f"Missing source ONNX: {SRC}")
    print("Run: python wafer_align_tests/export_rfdetr_onnx.py")
    sys.exit(1)

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError as e:
    print("Need onnxruntime: pip install onnxruntime-gpu")
    raise e

print(f"Quantizing {SRC} -> {DST}")
quantize_dynamic(
    model_input=SRC,
    model_output=DST,
    weight_type=QuantType.QUInt8,
)
print("DONE", DST, f"({os.path.getsize(DST) / 1e6:.1f} MB)")
