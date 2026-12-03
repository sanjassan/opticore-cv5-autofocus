#!/usr/bin/env python3
"""
獨立 RF-DETR + 相機測試（不開 GUI）
══════════════════════════════════════
用途：確認 nmosv8 / DINOv3 模型能載入、能對「目前接的 USB 相機」推論。

用法（需 rfdetrv41121 env）:
    conda activate rfdetrv41121
    cd "/home/fcu/下載/CV5/wafer_align_tests"
    python test_rfdetr_camera.py
    python test_rfdetr_camera.py --camera /dev/video0 --frames 10
    python test_rfdetr_camera.py --no-camera   # 只用黑圖試推論
    python test_rfdetr_camera.py --video /path/to/0625.mkv --frame 12000

輸出:
    test_rfdetr_out/last_detection.jpg  最後一幀+偵測框
    終端機印出模型資訊、每幀 top 框信心
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import wafer_align as wa
from camera_core import CameraManager, scan_cameras, OUTPUT_DIR

# ── 與 v6_detection.py 相同：nmosv8 / DINOv3 pipeline ───────────────────────
_PROJECT = "/home/fcu/projects/wafer_system_clean_0616"
_M2 = os.path.join(_PROJECT, "backend", "modules", "m2_roi_detection")
_PREDICT_PY = os.path.join(_M2, "predict.py")
_RFDETR_SRC = _M2
_WEIGHTS = os.path.join(
    _M2, "output",
    "nmosv8_mnb_jpg_dnv3s_small_768_bs2_lr1e-4_lossCW_cosine",
    "checkpoint_best_ema.pth")

OUT_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "test_rfdetr_out")


def _apply_v6_settings():
    wa.SETTINGS.update(
        detector="rfdetr",
        model_path=_WEIGHTS if os.path.exists(_WEIGHTS) else None,
        rfdetr_model_type="small",
        rfdetr_predict_py=_PREDICT_PY if os.path.exists(_PREDICT_PY) else None,
        rfdetr_src=_RFDETR_SRC if os.path.isdir(_RFDETR_SRC) else None,
        track_classes=["nmos", "nmos_number", "dienumber"],
        yolo_conf=0.5,
        rfdetr_fp16=False,
        rfdetr_res=None,
        rfdetr_compile=False,
        roi_center=None,
    )


def _draw_match(frame_bgr, match):
    if match is None:
        return frame_bgr
    out = frame_bgr.copy()
    parts = wa._unpack_overlay(match)
    if parts is None:
        return out
    dx, dy, score, label, bbox = parts
    fh, fw = out.shape[:2]
    cx, cy = fw // 2, fh // 2
    if bbox is not None:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    else:
        sx, sy = int(dx), int(dy)
        half = 90
        cv2.rectangle(out, (cx + sx - half, cy + sy - half),
                      (cx + sx + half, cy + sy + half), (0, 255, 0), 2)
    cv2.line(out, (cx - 20, cy), (cx + 20, cy), (0, 220, 255), 1)
    cv2.line(out, (cx, cy - 20), (cx, cy + 20), (0, 220, 255), 1)
    cv2.putText(out, f"{label} {score:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out


def _run_inference_loop(aligner, frames, label="frame"):
    match = None
    for i, f in enumerate(frames):
        t0 = time.time()
        match = aligner._rfdetr_match(f)
        dt = (time.time() - t0) * 1000
        if match is None:
            print(f"  {label} {i+1}: no detection ({dt:.0f} ms)")
        else:
            dx, dy, sc, lbl, bbox = wa._unpack_overlay(match)
            print(f"  {label} {i+1}: {lbl} conf={sc:.3f} offset=({dx:+.0f},{dy:+.0f}) "
                  f"bbox={bbox} ({dt:.0f} ms)")
    return match


def main():
    parser = argparse.ArgumentParser(description="RF-DETR + camera standalone test")
    parser.add_argument("--camera", default="auto", help="Camera source or auto")
    parser.add_argument("--frames", type=int, default=5, help="Inference frames")
    parser.add_argument("--no-camera", action="store_true", help="Skip camera, use black image")
    parser.add_argument("--video", default=None, help="Test with video file (e.g. 0625.mkv)")
    parser.add_argument("--frame", type=int, default=12000,
                        help="Start frame index for --video (default 12000 ≈ L4 region)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    _apply_v6_settings()

    print("=" * 60)
    print("RF-DETR standalone test (nmosv8 / DINOv3)")
    print("=" * 60)
    print(f"Weights: {_WEIGHTS}")
    print(f"Exists:  {os.path.exists(_WEIGHTS)}")
    print(f"predict: {_PREDICT_PY}")
    print(f"rfdetr:  {_RFDETR_SRC}")
    print()

    # Step 1: load + verify
    print("--- Step 1: load + test inference ---")
    r = wa.verify_rfdetr("rfdetr")
    print(wa.format_model_info(r))
    if not r.get("ok"):
        print("\nFAILED:", r.get("error"))
        sys.exit(1)
    print()

    aligner = wa.Aligner(None, lambda: None, {}, {}, log=lambda m: print(m))

    if args.video:
        print(f"--- Step 2: video inference ({args.video}) ---")
        if not os.path.exists(args.video):
            print(f"Video not found: {args.video}")
            sys.exit(5)
        cap = cv2.VideoCapture(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        frames = []
        for _ in range(args.frames):
            ret, f = cap.read()
            if not ret:
                break
            frames.append(f)
        cap.release()
        if not frames:
            print("Failed to read video frames")
            sys.exit(6)
        print(f"Read {len(frames)} frames from index {args.frame}, shape {frames[0].shape}")
        match = _run_inference_loop(aligner, frames, label="video")
        out = _draw_match(frames[-1], match)
        path = os.path.join(OUT_DIR, "last_detection.jpg")
        cv2.imwrite(path, out)
        print(f"\nSaved: {path}")
        if match is None:
            print("WARNING: no detection on 0625 video — check class names / threshold")
            sys.exit(7)
        print("OK — model detects on reference video.")
        return

    if args.no_camera:
        print("--- Step 2: black image inference ---")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        t0 = time.time()
        match = aligner._rfdetr_match(frame)
        dt = (time.time() - t0) * 1000
        print(f"  match={match}  ({dt:.0f} ms)")
        out = _draw_match(frame, match)
        path = os.path.join(OUT_DIR, "last_detection.jpg")
        cv2.imwrite(path, out)
        print(f"Saved: {path}")
        return

    # Step 2: camera
    print("--- Step 2: camera capture + inference ---")
    cams = scan_cameras()
    if not cams:
        print("No camera found. Use --no-camera or connect USB microscope.")
        sys.exit(2)
    if args.camera == "auto":
        src = cams[0][0]
    else:
        src = args.camera
    print(f"Camera: {src}  (found {len(cams)})")

    cam = CameraManager()
    if not cam.start(src):
        print(f"Failed to open camera: {src}")
        sys.exit(3)

    try:
        frame = None
        t_wait = time.time()
        while time.time() - t_wait < 8.0:
            with cam._lock:
                frame = cam.current_frame
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            print("Timeout waiting for camera frame")
            sys.exit(4)

        print(f"Frame shape: {frame.shape}")
        framelist = []
        for i in range(args.frames):
            with cam._lock:
                f = cam.current_frame
            if f is None:
                f = frame
            framelist.append(f)
            time.sleep(0.1)
        match = _run_inference_loop(aligner, framelist, label="camera")
        frame = framelist[-1]

        out = _draw_match(frame, match)
        path = os.path.join(OUT_DIR, "last_detection.jpg")
        cv2.imwrite(path, out)
        print(f"\nSaved: {path}")
        print("OK — model loads and runs on camera frames.")
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
