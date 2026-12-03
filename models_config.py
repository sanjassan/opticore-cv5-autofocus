"""CV5 本地模型路徑（所有權重/架構/ONNX/HF cache 都在此專案 models/ 下）。"""
import os

CV5_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(CV5_ROOT, "models")
M2_DIR = os.path.join(MODELS_DIR, "m2_roi_detection")
RFDETR_SRC = M2_DIR
PREDICT_PY = os.path.join(M2_DIR, "predict.py")
WEIGHTS_DIR = os.path.join(
    M2_DIR, "output",
    "nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine",
)
CHECKPOINT = os.path.join(WEIGHTS_DIR, "checkpoint_best_ema.pth")
ONNX_DIR = os.path.join(MODELS_DIR, "onnx")
ONNX_SIM = os.path.join(ONNX_DIR, "inference_model.sim.onnx")
HF_HOME = os.path.join(MODELS_DIR, "hf_cache")

# nmosv8 類別（checkpoint args.class_names）
CLASS_NAMES = [
    "nmos", "nmos_number", "xerror", "xline", "xlinec", "xlinep",
    "yerror", "yline", "ylinec", "ylinep", "dienumber",
]
ANCHOR_CLASSES = ("nmos", "dienumber")  # 馬達置中/比例切邊只追這兩類(最大面積)
DESKEW_CLASSES = ("nmos", "nmos_number", "xerror", "yerror", "dienumber")
DESKEW_CLASS_WEIGHTS = {"nmos": 3.0, "dienumber": 3.0,
                        "nmos_number": 1.0, "xerror": 1.0, "yerror": 1.0}
OVERLAY_CLASSES = frozenset(DESKEW_CLASSES)
CENTERLINE_CLASSES = ("xline", "xlinec", "xlinep", "yline", "ylinec", "ylinep")
NMOS_SUB_CLASSES = tuple(c for c in CLASS_NAMES if c not in ANCHOR_CLASSES)


def apply_hf_env():
    """本地推理環境：HF cache + 跳過 backbone 預訓練(HF dinov2)，改由 checkpoint 載入。"""
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["RFDETR_SKIP_BACKBONE_PRETRAIN"] = "1"
    os.environ.setdefault("ORT_LOG_LEVEL", "3")  # 降低 onnxruntime GPU discovery 噪音


def ensure_paths_exist():
    """回傳缺失項目清單（供啟動時檢查）。"""
    missing = []
    for label, path in (
        ("checkpoint", CHECKPOINT),
        ("predict.py", PREDICT_PY),
        ("rfdetr", os.path.join(M2_DIR, "rfdetr")),
    ):
        if not os.path.exists(path):
            missing.append(f"{label}: {path}")
    return missing
