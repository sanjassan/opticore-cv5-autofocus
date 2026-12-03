"""
變體 6.2 ─ v6 + ONNX Runtime GPU(CUDA EP)── 同 fp32 精度、最快、不掉信心
═══════════════════════════════════════════════════════════════════════════════
跟 v6 完全一樣的 RF-DETR(nmosv8/DINOv3) 閉環,但「前向推論」改走匯出的 ONNX +
onnxruntime-gpu(CUDA EP)。前處理/後處理用 numpy 複刻原 pipeline,結果與 torch 一致。

★ 實測(GB10,nmosv8 valid 圖,每張平均):
      torch  fp32 / 768(原 v6)     27.0 ms   top conf 0.966
      torch  fp32 / 512(v6.1)      18.1 ms   top conf 0.975
      ONNX   CUDA-EP / 512(本版)   15.2 ms   top conf 0.975   ← 最快、精度不掉 ✅
  (FP16 雖更快,但這顆模型信心會掉到 0.73,所以不用 FP16。)

★ 前置(只需做一次):先把權重匯出成 ONNX
      conda activate rfdetrv41121
      cd "/home/fcu/下載/CV5/wafer_align_tests"
      python export_rfdetr_onnx.py 512        # 產生 onnx_out/inference_model.sim.onnx
      # 想要不同解析度就換數字,例如 768(較準較慢)

★ 然後跑這版:
      conda activate rfdetrv41121
      python v6_2_onnx.py

依賴(已裝):onnxruntime-gpu 1.24.4(CUDA EP)、onnx、onnxsim、onnx_graphsurgeon、onnxscript。
若這台之後想用 TensorRT 引擎再壓低延遲,可用內附的 tensorrt 10.13 Python API 由
這顆 .onnx 編 FP16 engine(再加一版 v6.3);CUDA EP 已是無痛的 GPU 提速。

追蹤規則與 v6 相同:只追 nmos/dienumber、取面積最大、切邊往切邊方向補進。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

_HERE = os.path.dirname(os.path.abspath(__file__))
_M2 = "/home/fcu/projects/wafer_system_clean_0616/backend/modules/m2_roi_detection"
_WEIGHTS = os.path.join(_M2, "output",
    "nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine", "checkpoint_best_ema.pth")
_ONNX = os.path.join(_HERE, "onnx_out", "inference_model.sim.onnx")

# nmosv8 類別順序(由 checkpoint args.class_names 確認;index 0=nmos、10=dienumber)
_CLASS_NAMES = ['nmos', 'nmos_number', 'xerror', 'xline', 'xlinec', 'xlinep',
                'yerror', 'yline', 'ylinec', 'ylinep', 'dienumber']

if not os.path.exists(_ONNX):
    print("⚠️ 找不到 ONNX 檔:", _ONNX)
    print("   請先執行:  python export_rfdetr_onnx.py 512")

wa.SETTINGS.update(
    axis_swap=True,
    closed_loop=True,
    detector="rfdetr_onnx",
    onnx_path=_ONNX if os.path.exists(_ONNX) else None,
    onnx_providers=None,           # None=自動 TensorRT→CUDA→CPU(目前 wheel 有 CUDA)
    onnx_num_select=300,
    model_path=_WEIGHTS if os.path.exists(_WEIGHTS) else None,  # 類別名備援來源
    class_names=_CLASS_NAMES,
    track_classes=["nmos", "dienumber"],
    clip_margin=3,
    clip_push_frac=0.30,
    roi_center=[992, 992],         # 只取中央 992×992 黃框
    yolo_conf=0.5,
    variant="v6.2 RF-DETR ONNX (CUDA EP) closed-loop",
)

if __name__ == "__main__":
    wa.launch_in_cv4()
