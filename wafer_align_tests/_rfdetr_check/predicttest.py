import os, sys, time, traceback
sys.path.insert(0, "/home/fcu/下載/CV5")
import wafer_align as wa
M2="/home/fcu/projects/wafer_system_clean_0616/backend/modules/m2_roi_detection"
W=os.path.join(M2,"output","nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine","checkpoint_best_ema.pth")
wa.SETTINGS.update(detector="rfdetr", model_path=W, rfdetr_model_type="small",
    rfdetr_predict_py=os.path.join(M2,"predict.py"), rfdetr_src=M2)
m = wa._load_rfdetr(W, "small", os.path.join(M2,"predict.py"), M2)
print("LOADED", flush=True)
import numpy as np
img=(np.random.rand(768,768,3)*255).astype('uint8')
for i in range(2):
    t=time.time()
    try:
        det=m.predict(img, threshold=0.3)
        print(f"PREDICT {i} OK in {time.time()-t:.1f}s ->", type(det), flush=True)
    except Exception as e:
        print(f"PREDICT {i} FAILED in {time.time()-t:.1f}s:", repr(e), flush=True)
        traceback.print_exc()
        break
print("=== done ===", flush=True)
