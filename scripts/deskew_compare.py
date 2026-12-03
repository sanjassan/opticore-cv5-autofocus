#!/usr/bin/env python3
"""
歪斜校正演算法比較 — 對輸入影像或偵測框區域試跑多種角度估計,結果存到 _deskew_tests/

用法:
  python scripts/deskew_compare.py --image path/to/frame.jpg
  python scripts/deskew_compare.py --image path/to/frame.jpg --bbox 400,200,1200,800
  python scripts/deskew_compare.py --latest-snapshot   # 用 output/ 最新快照
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wafer_align import estimate_box_rotation, OUTPUT_DIR

DESKEW_OUT = os.path.join(ROOT, "_deskew_tests")
METHODS = ("minAreaRect", "hough", "pca", "projection")


def _rotate_image(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _draw_result(img: np.ndarray, bbox, angle: float, method: str) -> np.ndarray:
    out = img.copy()
    if bbox:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        est = estimate_box_rotation(img, bbox, method=method)
        if est:
            _, corners = est
            pts = np.array([[int(x), int(y)] for x, y in corners], dtype=np.int32)
            cv2.polylines(out, [pts], True, (0, 255, 255), 2)
    cv2.putText(out, f"{method}: {angle:+.2f} deg",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return out


def _parse_bbox(s: str | None, fw: int, fh: int):
    if not s:
        m = min(fw, fh) // 3
        return (fw // 2 - m, fh // 2 - m, fw // 2 + m, fh // 2 + m)
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be x1,y1,x2,y2")
    return tuple(parts)


def _find_latest_snapshot() -> str | None:
    if not os.path.isdir(OUTPUT_DIR):
        return None
    jpgs = [os.path.join(OUTPUT_DIR, f) for f in os.listdir(OUTPUT_DIR)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    if not jpgs:
        return None
    return max(jpgs, key=os.path.getmtime)


def run_compare(image_path: str, bbox_str: str | None = None) -> str:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    fh, fw = img.shape[:2]
    bbox = _parse_bbox(bbox_str, fw, fh)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(DESKEW_OUT, ts)
    os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, "00_input.jpg"), img)

    report = {
        "timestamp": ts,
        "source": image_path,
        "frame_size": [fw, fh],
        "bbox": list(bbox),
        "methods": {},
    }

    for method in METHODS:
        est = estimate_box_rotation(img, bbox, method=method)
        if est is None:
            report["methods"][method] = {"ok": False}
            continue
        angle, corners = est[0], est[1]
        corrected = _rotate_image(img, angle)
        overlay = _draw_result(img, bbox, angle, method)
        cv2.imwrite(os.path.join(out_dir, f"{method}_overlay.jpg"), overlay)
        cv2.imwrite(os.path.join(out_dir, f"{method}_deskewed.jpg"), corrected)
        report["methods"][method] = {
            "ok": True,
            "angle_deg": round(float(angle), 3),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in corners],
        }

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    summary_lines = [f"# Deskew compare {ts}", f"Source: {image_path}", ""]
    for m, d in report["methods"].items():
        if d.get("ok"):
            summary_lines.append(f"- {m}: {d['angle_deg']:+.2f}°")
        else:
            summary_lines.append(f"- {m}: (failed)")
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"Saved deskew results -> {out_dir}")
    for line in summary_lines:
        print(line)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description="Compare deskew algorithms on an image/ROI")
    ap.add_argument("--image", help="Input image path")
    ap.add_argument("--latest-snapshot", action="store_true",
                    help="Use newest jpg/png in output/")
    ap.add_argument("--bbox", help="x1,y1,x2,y2 (default: center third of frame)")
    args = ap.parse_args()

    if args.latest_snapshot:
        path = _find_latest_snapshot()
        if not path:
            print("No snapshot in output/ — use --image instead")
            sys.exit(1)
    elif args.image:
        path = args.image
    else:
        ap.print_help()
        sys.exit(1)

    run_compare(path, args.bbox)


if __name__ == "__main__":
    main()
