import os, sys, traceback
sys.path.insert(0, "/home/fcu/下載/CV5")
import wafer_align as wa
M2="/home/fcu/projects/wafer_system_clean_0616/backend/modules/m2_roi_detection"
W=os.path.join(M2,"output","nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine","checkpoint_best_ema.pth")
wa.SETTINGS.update(detector="rfdetr", model_path=W, rfdetr_model_type="small",
    rfdetr_predict_py=os.path.join(M2,"predict.py"), rfdetr_src=M2)
print("=== calling _load_rfdetr ===", flush=True)
try:
    m = wa._load_rfdetr(W, "small", os.path.join(M2,"predict.py"), M2)
    print("LOADED OK ->", type(m), flush=True)
except Exception as e:
    print("LOAD FAILED:", repr(e), flush=True)
    traceback.print_exc()
print("=== done ===", flush=True)
