"""
變體 6.1 ─ v6 + 純 torch 提速（中央 ROI + 降解析度)── 零安裝、低風險、不掉精度
═══════════════════════════════════════════════════════════════════════════════
跟 v6 完全一樣的 RF-DETR(nmosv8/DINOv3) 閉環,只多兩個「免裝任何東西」的加速:
  ① 中央 ROI：1920×1080 只取正中央 992×992(你介面上的黃框)送偵測。
     ROI 與整張畫面同心,框中心相對 ROI 中心的偏移 == 相對整張畫面中心的偏移,
     dx/dy 直接可用。只看你關心的中央區、忽略周邊雜訊。
     (註:模型內部一律縮到固定解析度,所以 ROI 主要是「聚焦中央」,不是提速主力。)
  ② 降解析度：768 → 512(這才是提速主力)。

★ 實測(GB10,nmosv8 valid 圖,每張平均):
      fp32 / 768(=v6 原設)      27.0 ms   top conf 0.966   ← 基準
      fp32 / 512(本版預設)      18.1 ms   top conf 0.975   ← 1.5× 快、精度幾乎不變 ✅
      fp16 / 768                16.8 ms   top conf 0.729   ← 快一點但信心大掉 ❌
      fp16 / 512                13.7 ms   top conf 0.813   ← 最快但信心仍掉 ❌
  結論:這顆 DINOv3 對 FP16 敏感(信心 0.97→0.73),所以本版「不開 FP16」,
  改用「fp32 + 降解析度 512」——幾乎不掉精度又快 1.5×。想再快才考慮 FP16。

★ 失敗自動退回:降解析度/FP16 任何一步出錯,會自動退回 fp32/原解析度,照常可用。

★ 用對的 conda env 跑:
      conda activate rfdetrv41121
      cd "/home/fcu/下載/CV5/wafer_align_tests"
      python v6_1_fast.py

調參(在 ②-2 套用後生效,或直接改下面):
  - roi_center=[992,992]  想關掉中央裁切就設 None
  - rfdetr_res=512        要原精度設 None(用權重原 768);要更快可試更低
  - rfdetr_fp16=False     這顆模型開 FP16 信心會掉,預設關;真的要更快才開
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wafer_align as wa

_PROJECT = "/home/fcu/projects/wafer_system_clean_0616"
_M2      = os.path.join(_PROJECT, "backend", "modules", "m2_roi_detection")
_RFDETR_SRC = _M2
_PREDICT_PY = os.path.join(_M2, "predict.py")
_WEIGHTS = os.path.join(
    _M2, "output",
    "nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine",
    "checkpoint_best_ema.pth")

wa.SETTINGS.update(
    axis_swap=True,
    closed_loop=True,
    detector="rfdetr",
    model_path=_WEIGHTS if os.path.exists(_WEIGHTS) else None,
    rfdetr_model_type="small",
    rfdetr_predict_py=_PREDICT_PY if os.path.exists(_PREDICT_PY) else None,
    rfdetr_src=_RFDETR_SRC if os.path.isdir(_RFDETR_SRC) else None,
    track_classes=["nmos", "dienumber"],
    clip_margin=3,
    clip_push_frac=0.30,
    yolo_conf=0.5,
    # ── 提速(失敗自動退回 fp32/原解析度)─────────────────────────────────────
    roi_center=[992, 992],         # 只取中央 992×992 黃框送偵測(聚焦中央)
    rfdetr_fp16=False,            # 這顆 DINOv3 對 FP16 敏感(信心 0.97→0.73),預設關
    rfdetr_res=512,               # 降解析度 768→512(1.5× 快、精度幾乎不變)
    rfdetr_compile=False,         # jit.trace 較易出錯,預設關;穩了想再快可開
    variant="v6.1 RF-DETR fast (ROI992+fp32/512)",
)

if __name__ == "__main__":
    wa.launch_in_cv4()
