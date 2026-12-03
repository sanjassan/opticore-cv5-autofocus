#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RF-DETR 預測腳本 - 整合預測與比對功能 (支援批次處理)
*** 版本 3.0 (JSON-Only GT) ***

使用訓練好的權重對一個資料夾的圖片進行預測，
並直接從 COCO JSON 檔案讀取 Ground Truth 進行比較。

輸出檔案 (彙總):
- analysis_summary.txt: 整個資料夾的彙總分析報告(Precision/Recall/F1)

輸出檔案 (每張圖片):
- detection_[filename].jpg: 包含標籤的完整比較圖片（GT紅色+預測綠色）
- comparison_[filename].txt: 單張圖片的詳細比較報告
- detection_[filename].txt: YOLO 格式預測結果

使用範例:
    # 使用預設路徑 (dataset/nmosv5_coco/valid/...)
    python predict.py --weights [權重路徑] --model_type [模型類型]

    # 指定資料夾路徑
    python predict.py --image_dir [圖片資料夾] --json_path [COCO JSON路徑] --weights [權重路徑]
"""

import sys
import io
# 設定 stdout 為 UTF-8 編碼以避免 Windows 控制台錯誤
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import supervision as sv
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = [
    'Microsoft JhengHei',  # 微軟正黑體（Windows）
    'Microsoft YaHei',     # 微軟雅黑（Windows）
    'PingFang TC',         # 蘋方（macOS）
    'Noto Sans CJK TC',    # Noto CJK（跨平台）
    'SimSun',              # 宋體（Windows）
    'PMingLiU', 'MingLiU', # 新細明體（Windows）
    'DejaVu Sans'          # 回退
]
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

# 添加 rfdetr 模組路徑
import sys
from pathlib import Path
rfdetr_path = Path(__file__).parent / "rfdetr"
if str(rfdetr_path) not in sys.path:
    sys.path.insert(0, str(rfdetr_path.parent))

# 添加 modules 路徑以便 import draw_center_lines_projection
modules_path = Path(__file__).parent.parent
if str(modules_path) not in sys.path:
    sys.path.insert(0, str(modules_path))

from rfdetr import RFDETRBase, RFDETRSmall, RFDETRMedium, RFDETRLarge, RFDETRNano
import torch
import json
import shutil
from collections import Counter, defaultdict
import cv2
from m3_2_error_measurement import draw_center_lines_projection

# --- 全域類別 ID 映射 (用於 --fix_gt) ---
# --- 全域類別 ID 映射 (用於 --fix_gt) ---
# 修正為正確的目標 ID (nmosv6):
#   xline: 4, xlinep: 6, yline: 8, ylinep: 10
CLASS_ID_MAPPING = {
    3: 4,    # num0 -> xline (原本映射到 11)
    4: 6,    # num1 -> xlinep (原本映射到 12)
    6: 8,    # num3 -> yline (原本映射到 14)
    7: 10,   # num4 -> ylinep (原本映射到 15)
}

# --- 全域類別顏色映射（依 nmosv6_coco / COCO categories 對齊）---
# COCO 定義：
#   0 → ccccc-cFj4
#   1 → nmos
#   2 → nmos_number
#   3 → xerror
#   4 → xline
#   5 → xlinec
#   6 → xlinep
#   7 → yerror
#   8 → yline
#   9 → ylinec
#   10 → ylinep
class_colors = {
    0: (128, 128, 128),   # ccccc-cFj4 / 背景 - 灰色
    1: (255, 0, 0),       # nmos - 紅色
    2: (0, 200, 0),       # nmos_number - 深綠
    3: (255, 140, 0),     # xerror - 橘色
    4: (65, 105, 225),    # xline - 藍色
    5: (138, 43, 226),    # xlinec - 紫色
    6: (255, 215, 0),     # xlinep - 金色
    7: (220, 20, 60),     # yerror - 深紅
    8: (0, 191, 255),     # yline - 天藍
    9: (46, 139, 87),     # ylinec - 綠藍
    10: (199, 21, 133),   # ylinep - 洋紅
}


def load_and_parse_coco_gt(json_path: str, fix_ids: bool = False):
    """
    *** 全新函式：從 COCO JSON 載入並解析所有 Ground Truth 標註 ***
    
    1. 讀取 JSON 檔案
    2. 建立 'image_id' -> (width, height) 的映射
    3. 建立 'image_id' -> 'file_name' 的映射
    4. 讀取所有 'annotations'，並執行：
       a. (可選) 修正 class_id (如果 fix_ids=True)
       b. 將 COCO bbox [x_min, y_min, w, h] 轉換為 YOLO [x_c, y_c, w, h] (歸一化)
       c. 按 'image_id' 組織標註
    5. 建立並返回 'file_name' -> [list of annotations] 的最終字典
    """
    print(f"正在從 {json_path} 載入並解析 Ground Truth...")
    if not os.path.exists(json_path):
        print(f"❌ 錯誤: 找不到 COCO JSON 檔案: {json_path}")
        return {}

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
    except Exception as e:
        print(f"❌ 錯誤: 無法讀取或解析 JSON 檔案: {e}")
        return {}

    # 1. 建立 'image_id' -> (size) 和 'file_name' -> 'image_id' 映射
    image_sizes = {}
    image_name_to_id = {}
    for img in coco_data.get('images', []):
        image_sizes[img['id']] = (img['width'], img['height'])
        image_name_to_id[img['file_name']] = img['id']
    
    print(f"✓ 找到 {len(image_sizes)} 張圖片的資訊。")

    # 2. 處理所有標註，按 'image_id' 組織
    gt_by_image_id = defaultdict(list)
    total_annotations = 0
    fixed_annotations = 0
    
    for i, ann in enumerate(coco_data.get('annotations', [])):
        image_id = ann.get('image_id')
        class_id = ann.get('category_id')
        coco_bbox = ann.get('bbox') # [x_min, y_min, width, height]

        if image_id not in image_sizes:
            continue # 跳過沒有對應圖片的標註

        # 2a. (可選) 修正 Class ID
        if fix_ids and class_id in CLASS_ID_MAPPING:
            # original_id = class_id
            class_id = CLASS_ID_MAPPING[class_id]
            fixed_annotations += 1
            
        # 2b. 座標轉換
        img_w, img_h = image_sizes[image_id]
        if img_w == 0 or img_h == 0:
            continue # 跳過寬高為 0 的圖片

        x_min, y_min, ann_w, ann_h = coco_bbox
        
        x_center = (x_min + ann_w / 2) / img_w
        y_center = (y_min + ann_h / 2) / img_h
        width = ann_w / img_w
        height = ann_h / img_h

        # 2c. 儲存為 YOLO 歸一化格式
        gt_by_image_id[image_id].append({
            'line': i, # 使用標註索引作為唯一 ID
            'class_id': class_id,
            'x_center': x_center,
            'y_center': y_center,
            'width': width,
            'height': height
        })
        total_annotations += 1

    print(f"✓ 處理了 {total_annotations} 個標註。")
    if fix_ids:
        print(f"✓ (已修正 {fixed_annotations} 個標註的 Class ID)")

    # 3. 建立 'file_name' -> [annotations] 的最終字典
    gt_by_filename = {}
    for file_name, image_id in image_name_to_id.items():
        if image_id in gt_by_image_id:
            gt_by_filename[file_name] = gt_by_image_id[image_id]
        else:
            gt_by_filename[file_name] = [] # 即使圖片沒有標註，也給一個空列表

    print(f"✓ GT 標註資料準備完成。")
    return gt_by_filename


def _infer_model_type_from_checkpoint(checkpoint) -> str:
    """從 checkpoint 的 args 或元資料推斷模型型號，失敗則回傳 'small'。"""
    try:
        args_obj = checkpoint.get('args') if isinstance(checkpoint, dict) else None
        if args_obj is not None:
            if isinstance(args_obj, dict) and 'model_type' in args_obj:
                return args_obj.get('model_type', 'small')
            if hasattr(args_obj, 'model_type'):
                return getattr(args_obj, 'model_type', 'small')
    except Exception:
        pass
    return 'small'


def _get_state_dict_any(checkpoint: dict) -> dict:
    """在多種可能鍵位中尋找模型 state_dict。"""
    for key in ['model', 'model_state_dict', 'state_dict']:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    if any(isinstance(v, (list, tuple)) for v in checkpoint.values()):
        return checkpoint
    return {}


def _extract_expected_classes(state_dict: dict, default_num_classes_plus_bg: int) -> int:
    """從 state_dict 嘗試讀出分類頭 bias 以取得 (num_classes+1)。失敗則回退預設。"""
    try:
        for k in ['class_embed.bias', 'module.class_embed.bias']:
            if k in state_dict and hasattr(state_dict[k], 'shape'):
                return int(state_dict[k].shape[0])
    except Exception:
        pass
    return int(default_num_classes_plus_bg)


def _resize_and_filter_state_dict_for_model(model, state_dict: dict) -> dict:
    """將權重字典調整成可安全載入目前模型"""
    import torch
    import math
    import torch.nn.functional as F

    model_dict = model.state_dict()
    pos_keys = [
        'backbone.0.encoder.encoder.embeddings.position_embeddings',
        'module.backbone.0.encoder.encoder.embeddings.position_embeddings',
    ]
    for k in pos_keys:
        if k in state_dict and k in model_dict:
            old_pe, new_pe = state_dict[k], model_dict[k]
            if isinstance(old_pe, torch.Tensor) and isinstance(new_pe, torch.Tensor):
                if old_pe.shape != new_pe.shape and old_pe.dim() == 3 and new_pe.dim() == 3:
                    cls_old, grid_old = old_pe[:, :1, :], old_pe[:, 1:, :]
                    cls_new = new_pe[:, :1, :]
                    N_old, N_new = grid_old.shape[1], new_pe.shape[1] - 1
                    side_old = int(math.sqrt(N_old)) if N_old > 0 else 0
                    side_new = int(math.sqrt(N_new)) if N_new > 0 else 0
                    if side_old * side_old == N_old and side_new * side_new == N_new and grid_old.shape[-1] == new_pe.shape[-1]:
                        grid_old = grid_old.reshape(1, side_old, side_old, -1).permute(0, 3, 1, 2)
                        grid_resized = F.interpolate(grid_old, size=(side_new, side_new), mode='bicubic', align_corners=False)
                        grid_resized = grid_resized.permute(0, 2, 3, 1).reshape(1, N_new, -1)
                        state_dict[k] = torch.cat([cls_new, grid_resized], dim=1)
                    else:
                        state_dict.pop(k)

    filtered = {name: wt for name, wt in state_dict.items() if name in model_dict and hasattr(wt, 'shape') and wt.shape == model_dict[name].shape}
    return filtered


def _load_class_names_from_sources(checkpoint: dict, coco_annotation_path: str) -> dict:
    """
    類別名稱載入順序（v6 專用調整）：
    1) 優先使用 COCO 標註檔的 categories（確保 ID 與 JSON 完全一致）
    2) 若沒有 JSON，再退回 checkpoint 內的 args.class_names
    """
    # 1) COCO 檔案（優先）
    try:
        if coco_annotation_path and os.path.exists(coco_annotation_path):
            with open(coco_annotation_path, 'r', encoding='utf-8') as f:
                coco_data = json.load(f)
            mapping = {cat['id']: cat['name'] for cat in coco_data.get('categories', []) if 'id' in cat and 'name' in cat}
            if 0 not in mapping:
                mapping[0] = 'background'
            print(f"✓ 從 [JSON 檔] ({coco_annotation_path}) 載入 {len(mapping)} 個類別名稱。")
            return mapping
    except Exception as e:
        print(f"⚠️ 讀取 COCO JSON 檔案失敗: {e}，嘗試改用權重檔內名稱。")

    # 2) checkpoint 內的 args.class_names（備援）
    try:
        if 'args' in checkpoint:
            args_obj = checkpoint['args']
            names = None
            if isinstance(args_obj, dict):
                names = args_obj.get('class_names')
            elif hasattr(args_obj, 'class_names'):
                names = getattr(args_obj, 'class_names')
            if names and isinstance(names, (list, tuple)):
                print(f"✓ 從 [權重檔] 載入 {len(names)} 個類別名稱（JSON 缺失時的備援）。")
                return {i: n for i, n in enumerate(names)}
    except Exception:
        pass

    print("⚠️ 找不到 COCO JSON 或權重內類別名稱，將使用空類別映射。")
    return {}


def verify_quantization(model, expected_quantization=None):
    """驗證模型的實際量化狀態"""
    import torch
    weight_dtypes, total_params, total_memory_bytes = [], 0, 0
    for name, param in model.named_parameters():
        weight_dtypes.append(str(param.dtype))
        total_params += param.numel()
        total_memory_bytes += param.numel() * param.element_size()
    
    memory_mb = total_memory_bytes / (1024 * 1024)
    dtype_counts = Counter(weight_dtypes)
    primary_dtype = dtype_counts.most_common(1)[0][0] if dtype_counts else 'unknown'
    
    has_torchao_quantization = False
    quantization_method = "None"
    try:
        for name, module in model.named_modules():
            module_class = str(type(module))
            if 'torchao' in module_class.lower() or 'quantized' in module_class.lower():
                has_torchao_quantization = True
                quantization_method = "torchao (dynamic)"
                break
    except: pass
    
    is_quantized = (
        primary_dtype in ['torch.qint8', 'torch.quint8', 'torch.qint32', 'torch.float16'] or
        'fp8' in primary_dtype.lower() or has_torchao_quantization
    )
    
    matches_expected, verification_note = True, ""
    if expected_quantization:
        if expected_quantization == 'fp16':
            matches_expected = (primary_dtype == 'torch.float16')
            if matches_expected: quantization_method = "FP16 (half precision)"
        elif expected_quantization == 'fp8':
            matches_expected = has_torchao_quantization or 'fp8' in primary_dtype.lower()
            if has_torchao_quantization: verification_note = "torchao dynamic quantization"
            if matches_expected: quantization_method = "FP8"
        elif expected_quantization == 'int8':
            matches_expected = has_torchao_quantization or 'qint8' in primary_dtype
            if has_torchao_quantization: verification_note = "torchao dynamic quantization (parameters remain fp32)"
        elif expected_quantization == 'int4':
            matches_expected = has_torchao_quantization or 'qint4' in primary_dtype
            if has_torchao_quantization: verification_note = "torchao dynamic quantization"
        elif expected_quantization == 'fp32':
            matches_expected = (primary_dtype == 'torch.float32' and not has_torchao_quantization)
    
    return {'dtype': primary_dtype, 'memory_mb': memory_mb, 'is_quantized': is_quantized,
            'matches_expected': matches_expected, 'total_params': total_params,
            'dtype_distribution': dict(dtype_counts), 'quantization_method': quantization_method,
            'verification_note': verification_note}

def load_model(weights_path, model_type='small', quantization=None, num_classes: int = None, coco_json_path: str = None):
    """
    載入 RF-DETR 模型和訓練權重
    """
    print(f"正在載入 {model_type} 模型…")
    if quantization: print(f"📌 量化設定: {quantization.upper()}")
    else: print(f"📌 量化設定: FP32 (標準精度)")

    model_classes = {'nano': RFDETRNano, 'small': RFDETRSmall, 'base': RFDETRBase, 'medium': RFDETRMedium, 'large': RFDETRLarge}
    
    if os.path.exists(weights_path):
        print(f"載入權重檔: {weights_path}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用裝置: {device}")

        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        inferred_model_type = _infer_model_type_from_checkpoint(checkpoint)
        model_type = model_type or inferred_model_type or 'small'
        state_dict = _get_state_dict_any(checkpoint)

        class_embed_bias_shape = _extract_expected_classes(state_dict, 12)
        expected_classes = class_embed_bias_shape
        num_cls = class_embed_bias_shape - 1
        print(f"權重檔類別數(含背景): {class_embed_bias_shape}")
        model_class = model_classes.get(model_type, RFDETRSmall)

        # 關鍵修正：從 checkpoint 的 args 取出 encoder/resolution
        # 否則 RFDETRSmall 預設 encoder=dinov2_windowed_small / resolution=512，但本權重以
        # dinov3_windowed_small / 768 訓練 -> backbone 架構不符、strict=False 靜默丟棄 backbone 權重
        # -> 特徵損壞、nmos/nmos_number 偵測崩潰（recall 0.0/0.07）。對齊後 TOTAL recall 0.56 -> 0.998。
        ckpt_build_kwargs = {}
        try:
            _args = checkpoint.get('args') if isinstance(checkpoint, dict) else None
            _ad = vars(_args) if (_args is not None and hasattr(_args, '__dict__')) else (_args if isinstance(_args, dict) else {})
            _enc = _ad.get('encoder')
            _res = _ad.get('resolution')
            if _enc:
                ckpt_build_kwargs['encoder'] = _enc
            if isinstance(_res, int) and _res > 0:
                ckpt_build_kwargs['resolution'] = _res
            # 解析度掃描用：RFDETR_RESOLUTION 環境變數可覆寫推論解析度（dinov3 RoPE 支援任意
            # 解析度；需可被 patch_size*num_windows 整除，此權重為 16*2=32）。預設沿用 checkpoint 的 768。
            _res_override = os.getenv("RFDETR_RESOLUTION")
            if _res_override:
                try:
                    _ro = int(_res_override)
                    if _ro % 32 != 0:
                        print(f"⚠️ RFDETR_RESOLUTION={_ro} 非 32 的倍數，可能無法建構（block_size=32）")
                    ckpt_build_kwargs['resolution'] = _ro
                    print(f"🔧 RFDETR_RESOLUTION 覆寫推論解析度 -> {_ro}")
                except ValueError:
                    print(f"⚠️ RFDETR_RESOLUTION={_res_override} 非整數，忽略")
            if ckpt_build_kwargs:
                print(f"📐 依 checkpoint args 建構模型: {ckpt_build_kwargs}")
        except Exception as _e:
            print(f"⚠️ 讀取 checkpoint args 失敗，沿用預設 encoder/resolution: {_e}")

        if class_embed_bias_shape != expected_classes:
            print(f"類別數不一致：權重檔 {class_embed_bias_shape}，預期 {expected_classes}。正在重新初始化偵測頭…")
            model = model_class(num_classes=num_cls, pretrain_weights=None, **ckpt_build_kwargs)
            if state_dict:
                import sys, io, contextlib
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        safe_state = _resize_and_filter_state_dict_for_model(model.model.model, state_dict.copy())
                        model.model.model.load_state_dict({**model.model.model.state_dict(), **safe_state}, strict=False)
            if hasattr(model.model.model, 'reinitialize_detection_head'):
                model.model.model.reinitialize_detection_head(expected_classes)
                print(f"✓ 偵測頭已重新初始化為 {expected_classes} 類別（含背景）")
        else:
            print("權重檔類別數正確")
            model = model_class(num_classes=num_cls, pretrain_weights=None, **ckpt_build_kwargs)
            if state_dict:
                import sys, io, contextlib
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        safe_state = _resize_and_filter_state_dict_for_model(model.model.model, state_dict.copy())
                        model.model.model.load_state_dict({**model.model.model.state_dict(), **safe_state}, strict=False)

        class_names_map = {}
        try:
            class_names_map = _load_class_names_from_sources(checkpoint, coco_json_path)
            if class_names_map and hasattr(model.model, 'class_names'):
                max_id = max(class_names_map.keys()) if class_names_map else -1
                ordered = [class_names_map.get(i, f'class_{i}') for i in range(max_id + 1)]
                model.model.class_names = ordered
        except Exception as e:
            print(f"⚠️ 載入類別名稱時發生錯誤: {e}")

        model.model.model.to(device)
        print("✓ 權重載入成功")
    else:
        print(f"Weight file not found, using pretrained {model_type} model")
        model = model_classes.get(model_type, RFDETRSmall)()
        class_names_map = {} 

    model.optimize_for_inference(compile=False)

    if quantization:
        print(f"Applying {quantization} quantization...")
        try:
            import torchao
            from torchao import quantize_
            from torchao.quantization.quant_api import fp8_weight_only, int8_weight_only, int4_weight_only
            
            if quantization == 'fp16':
                model.model.model = model.model.model.half()
                print("✓ FP16 half-precision applied")
            elif quantization == 'fp8':
                if torch.cuda.is_available():
                    try:
                        if torch.cuda.get_device_capability()[0] < 9:
                            print("⚠️ WARNING: FP8 is officially supported on SM 9.0 (H100) GPUs.")
                        quantize_(model.model.model, fp8_weight_only())
                        print("✓ FP8 weight quantization applied")
                    except Exception as e:
                        print(f"⚠️ FP8 quantization failed ({e}). Falling back to FP16.")
                        model.model.model = model.model.model.half()
                else:
                    print("⚠️ FP8 requires CUDA. Falling back to FP16.")
                    model.model.model = model.model.model.half()
            elif quantization == 'int8':
                quantize_(model.model.model, int8_weight_only())
                print("✓ INT8 weight quantization applied")
            elif quantization == 'int4':
                if torch.cuda.is_available():
                    try:
                        quantize_(model.model.model, int4_weight_only())
                        print("✓ INT4 weight quantization applied")
                    except Exception as e:
                        print(f"⚠️ INT4 failed ({e}), falling back to INT8")
                        try:
                            quantize_(model.model.model, int8_weight_only())
                        except Exception as e2:
                            print(f"⚠️ INT8 fallback also failed ({e2}), using FP16")
                            model.model.model = model.model.model.half()
                else:
                    print("⚠️ INT4 requires CUDA, using FP16 on CPU")
                    model.model.model = model.model.model.half()
            elif quantization == 'fp32':
                print("✓ Using FP32 standard precision")
            else:
                print(f"⚠️ Unsupported quantization type: {quantization}")
        except ImportError:
            print("⚠️ torchao not installed, skipping quantization")
        except Exception as e:
            print(f"⚠️ Quantization failed: {e}")

    verification = verify_quantization(model.model.model, quantization)
    print(f"✓ 量化驗證: dtype={verification['dtype']}, memory={verification['memory_mb']:.1f}MB, method={verification['quantization_method']}")
    if verification['verification_note']: print(f"  註記: {verification['verification_note']}")
    if not verification['matches_expected'] and quantization: print(f"⚠️ 量化驗證警告: 預期 {quantization}, 但未檢測到對應的量化標記")

    if 'class_names_map' not in locals():
        try:
            model_names = getattr(model.model, 'class_names', None) if hasattr(model, 'model') else None
            if isinstance(model_names, (list, tuple)):
                class_names_map = {i: n for i, n in enumerate(model_names)}
            elif isinstance(model_names, dict):
                class_names_map = model_names
            else:
                class_names_map = _load_class_names_from_sources(checkpoint if 'checkpoint' in locals() else {}, coco_json_path)
        except Exception:
            class_names_map = _load_class_names_from_sources({}, coco_json_path)

    return model, verification, class_names_map


def predict_and_compare(model, image_path, gt_annotations, confidence_threshold=0.5, quantization_type=None, apply_class_filter=True, iou_threshold=0.5):
    """
    進行預測並與 Ground Truth 比較
    """
    image = Image.open(image_path)
    img_width, img_height = image.size

    import time
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    start_time = time.time()
    detections = model.predict(image_path, threshold=confidence_threshold)
    end_time = time.time()
    inference_time = end_time - start_time
    
    vram_usage_mb = 0
    if torch.cuda.is_available():
        vram_usage_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)


    # v6 / nmosv6_coco:
    # 只允許類別 0-10 通過，過濾掉任何奇怪的類別 (如 11-15)
    valid_classes = set(range(11)) # [0, 1, ..., 10]

    # 過濾有效的預測結果
    valid_predictions = []
    for box, conf, class_id in zip(detections.xyxy, detections.confidence, detections.class_id):
            cid = int(class_id)
            if apply_class_filter and cid not in valid_classes:
                continue
            
            x1, y1, x2, y2 = box
            x_center = (x1 + x2) / 2 / img_width
            y_center = (y1 + y2) / 2 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height

            valid_predictions.append({
                'class_id': cid, 'confidence': float(conf),
                'x_center': x_center, 'y_center': y_center,
                'width': width, 'height': height,
                'bbox': [x1, y1, x2, y2]
            })

    # 過濾有效的 GT 標註
    valid_gt_annotations = []
    if apply_class_filter:
        for gt in gt_annotations:
            if gt['class_id'] in valid_classes:
                valid_gt_annotations.append(gt)
    else:
        valid_gt_annotations = gt_annotations

    # 比較預測結果與 Ground Truth
    comparison_results = compare_predictions(valid_predictions, valid_gt_annotations, iou_threshold)

    image_pixels = img_width * img_height
    estimated_flops = image_pixels * 150  # FLOPS
    gflops = estimated_flops / (inference_time * 1e9) if inference_time > 0 else 0

    # 統計預測和GT的類別分佈
    pred_class_counts = Counter([p['class_id'] for p in valid_predictions])
    gt_class_counts = Counter([gt['class_id'] for gt in valid_gt_annotations])

    matched_by_class = Counter()
    for match in comparison_results['matches']:
        matched_by_class[match['pred']['class_id']] += 1

    expected_counts = {cid: count for cid, count in gt_class_counts.items()}

    class_accuracy_stats = {}
    total_expected, total_predicted, total_iou_matched = 0, 0, 0
    count_match_classes, total_classes = 0, 0

    all_relevant_classes = set(expected_counts.keys()) | set(pred_class_counts.keys())
    
    for class_id in all_relevant_classes:
        gt_count = gt_class_counts.get(class_id, 0)
        pred_count = pred_class_counts.get(class_id, 0)
        iou_matched = matched_by_class.get(class_id, 0)
        
        count_match = False
        if class_id in expected_counts:
            count_match = (pred_count == gt_count)
            total_classes += 1
            if count_match: count_match_classes += 1

        class_accuracy_stats[class_id] = {
            'ground_truth': gt_count, 'predicted': pred_count,
            'iou_matched': iou_matched, 'count_match': count_match,
        }
        total_expected += gt_count
        total_iou_matched += iou_matched

    total_predicted = len(valid_predictions) 

    performance_info = {
        'inference_time': inference_time, 'estimated_gflops': gflops,
        'image_size': f"{img_width}x{img_height}",
        'predictions_count': len(valid_predictions),
        'quantization': quantization_type.upper() if quantization_type else 'FP32',
        'class_accuracy_stats': class_accuracy_stats,
        'summary': {
            'total_expected': total_expected, 'total_predicted': total_predicted,
            'total_iou_matched': total_iou_matched,
            'count_match_classes': count_match_classes, 'total_classes': total_classes, 
            'iou_accuracy': total_iou_matched / total_expected if total_expected > 0 else 0,
            'count_accuracy': count_match_classes / total_classes if total_classes > 0 else 0
        },
        'comparison_results': comparison_results,
        'vram_usage_mb': vram_usage_mb
    }
    return valid_predictions, valid_gt_annotations, comparison_results, performance_info

def calculate_iou(box1, box2):
    """計算兩個bounding box的IoU (YOLO 格式)"""
    x1_1, y1_1 = box1['x_center'] - box1['width'] / 2, box1['y_center'] - box1['height'] / 2
    x2_1, y2_1 = box1['x_center'] + box1['width'] / 2, box1['y_center'] + box1['height'] / 2
    x1_2, y1_2 = box2['x_center'] - box2['width'] / 2, box2['y_center'] - box2['height'] / 2
    x2_2, y2_2 = box2['x_center'] + box2['width'] / 2, box2['y_center'] + box2['height'] / 2

    inter_x1, inter_y1 = max(x1_1, x1_2), max(y1_1, y1_2)
    inter_x2, inter_y2 = min(x2_1, x2_2), min(y2_1, y2_2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0

def compare_predictions(predictions, gt_annotations, iou_threshold=0.5):
    """比較預測結果與 Ground Truth (使用貪婪匹配)"""
    results = {'total_pred': len(predictions), 'total_gt': len(gt_annotations),
               'matches': [], 'false_positives': [], 'false_negatives': []}
    
    sorted_preds = sorted(enumerate(predictions), key=lambda x: x[1]['confidence'], reverse=True)
    gt_matched = [False] * len(gt_annotations)

    for pred_idx, pred in sorted_preds:
        best_iou, best_gt_idx = -1, -1
        for gt_idx, gt in enumerate(gt_annotations):
            if gt_matched[gt_idx] or gt['class_id'] != pred['class_id']:
                continue
            iou = calculate_iou(pred, gt)
            if iou > best_iou:
                best_iou, best_gt_idx = iou, gt_idx
        
        if best_iou >= iou_threshold:
            gt_matched[best_gt_idx] = True
            results['matches'].append({'pred': pred, 'gt': gt_annotations[best_gt_idx], 'iou': best_iou})
        else:
            results['false_positives'].append(pred)

    for gt_idx, gt in enumerate(gt_annotations):
        if not gt_matched[gt_idx]:
            results['false_negatives'].append(gt)
    return results

def save_results(image_path, predictions, comparison_results, gt_annotations, output_dir, class_names, performance_info=None):
    """儲存單張圖片的預測結果 (可視化, .txt)"""
    image = Image.open(image_path)
    img_width, img_height = image.size
    
    if not class_names:
        print("⚠️ 類別名稱為空，標籤將只顯示 ID。")

    annotated_image = image.copy()
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(annotated_image)

    # 載入字體
    font_paths = [
        "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/mingliu.ttc", "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    font = None
    for font_path in font_paths:
        try: font = ImageFont.truetype(font_path, 16); break
        except: continue
    if font is None:
        try: font = ImageFont.load_default(16)
        except: font = ImageFont.load_default()

    # 繪製 Ground Truth (傳入的已是過濾後的 GT)
    for gt in gt_annotations:
        x1 = (gt['x_center'] - gt['width']/2) * img_width
        y1 = (gt['y_center'] - gt['height']/2) * img_height
        x2 = (gt['x_center'] + gt['width']/2) * img_width
        y2 = (gt['y_center'] + gt['height']/2) * img_height

        color = class_colors.get(gt['class_id'], (255, 0, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        class_name = class_names.get(gt['class_id'], f"Class_{gt['class_id']}")
        label = f"GT: {class_name}"
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            bg_y1 = max(0, y1 - text_height - 8)
            draw.rectangle([x1, bg_y1, x1 + text_width + 8, bg_y1 + text_height + 6], fill=(255, 255, 255))
            draw.text((x1 + 4, bg_y1 + 2), label, fill=color, font=font)
        except Exception:
            draw.text((x1, y1 - 18), label, fill=color, font=font, background=(255,255,255))

    # 繪製預測結果 (傳入的已是過濾後的 Pred)
    for pred in predictions:
        x1, y1, x2, y2 = pred['bbox']
        color = class_colors.get(pred['class_id'], (0, 255, 0))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        class_name = class_names.get(pred['class_id'], f"Class_{pred['class_id']}")
        label = f"{class_name} ({pred['confidence']:.2f})"
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            text_y_pos = y1 - text_height - 8
            if text_y_pos < 20: text_y_pos = y1 + 4 # 避免標籤重疊
            bg_y1 = text_y_pos
            draw.rectangle([x1, bg_y1, x1 + text_width + 8, bg_y1 + text_height + 6], fill=(255, 255, 255))
            draw.text((x1 + 4, bg_y1 + 2), label, fill=color, font=font)
        except Exception:
             draw.text((x1, y1 + 4), label, fill=color, font=font, background=(255,255,255))

    # 建立側邊欄
    legend_margin = 180
    canvas_height = max(img_height, (len(class_colors) + 2) * 20)
    canvas = Image.new('RGB', (img_width + legend_margin, canvas_height), (255, 255, 255))
    canvas.paste(annotated_image, (legend_margin, 0))
    canvas_draw = ImageDraw.Draw(canvas)

    legend_x, legend_y, legend_spacing = 8, 8, 20
    canvas_draw.text((legend_x, legend_y), "Class Legend:", fill=(0, 0, 0), font=font)
    current_y = legend_y + legend_spacing
    for class_id in sorted(class_colors.keys()):
        color = class_colors[class_id]
        class_name = class_names.get(class_id, f"Class_{class_id}")
        canvas_draw.rectangle([legend_x, current_y, legend_x + 15, current_y + 15], fill=color, outline=(0, 0, 0))
        canvas_draw.text((legend_x + 20, current_y - 2), f"{class_name} (ID:{class_id})", fill=(0, 0, 0), font=font)
        current_y += legend_spacing
        
    # --- 統一整理輸出目錄結構 ---
    images_dir = os.path.join(output_dir, "images")
    preds_dir = os.path.join(output_dir, "predictions")
    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    detection_image_path = os.path.join(images_dir, f"detection_{Path(image_path).stem}.jpg")
    canvas.save(detection_image_path)
    
    # ========== 中心線繪製邏輯 ==========
    # 準備裁剪區域字典
    cropped_regions = {}
    relevant_classes = ['xline', 'xlinep', 'yline', 'ylinep', 'xlinec', 'ylinec']
    
    # 將 PIL Image 轉換為 OpenCV 格式
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    for pred in predictions:
        class_id = pred['class_id']
        class_name = class_names.get(class_id, f"Class_{class_id}")
        
        # 只處理相關類別
        if class_name.lower() not in relevant_classes:
            continue
            
        # 獲取邊界框座標
        x1, y1, x2, y2 = [int(coord) for coord in pred['bbox']]
        
        # 確保座標在圖像範圍內
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width))
        y2 = max(0, min(y2, img_height))
        
        # 裁剪物件區域
        cropped_obj = img_cv[y1:y2, x1:x2].copy()
        
        # 初始化類別列表
        if class_name.lower() not in cropped_regions:
            cropped_regions[class_name.lower()] = []
        
        # 添加到字典
        cropped_regions[class_name.lower()].append({
            'coords': (x1, y1, x2, y2),
            'image': cropped_obj,
            'confidence': pred['confidence']
        })
    
    # 調用中心線繪製函數
    centerline_offsets = {
        'x_axis_error': None,
        'y_axis_error': None,
        'xline_centers': [],
        'xlinep_centers': [],
        'yline_centers': [],
        'ylinep_centers': []
    }
    
    if cropped_regions:
        try:
            result_img_cv, all_centers = draw_center_lines_projection.draw_center_lines_on_image(
                img_cv, cropped_regions
            )
            
            # 儲存中心點資訊
            centerline_offsets['xline_centers'] = all_centers.get('xline', [])
            centerline_offsets['xlinep_centers'] = all_centers.get('xlinep', [])
            centerline_offsets['yline_centers'] = all_centers.get('yline', [])
            centerline_offsets['ylinep_centers'] = all_centers.get('ylinep', [])
            centerline_offsets['xlinec_centers'] = all_centers.get('xlinec', [])
            centerline_offsets['ylinec_centers'] = all_centers.get('ylinec', [])
            
            # 計算偏移量
            # X 軸偏移：xline 和 xlinep 的 Y 座標差異
            if centerline_offsets['xline_centers'] and centerline_offsets['xlinep_centers']:
                xline_avg = np.mean(centerline_offsets['xline_centers'])
                xlinep_avg = np.mean(centerline_offsets['xlinep_centers'])
                centerline_offsets['x_axis_error'] = abs(xline_avg - xlinep_avg)
                print(f"   📏 X-axis error: {centerline_offsets['x_axis_error']:.3f} pixels")
            
            # Y 軸偏移：yline 和 ylinep 的 X 座標差異
            if centerline_offsets['yline_centers'] and centerline_offsets['ylinep_centers']:
                yline_avg = np.mean(centerline_offsets['yline_centers'])
                ylinep_avg = np.mean(centerline_offsets['ylinep_centers'])
                centerline_offsets['y_axis_error'] = abs(yline_avg - ylinep_avg)
                print(f"   📏 Y-axis error: {centerline_offsets['y_axis_error']:.3f} pixels")
            
            # ========== 對齊檢查：xlinec vs xlinep ==========
            alignment_threshold = 3.0  # 容許誤差：3 pixels
            centerline_offsets['xlinec_xlinep_alignment'] = []
            centerline_offsets['ylinec_ylinep_alignment'] = []
            
            # 檢查 xlinec 和 xlinep 的對齊（比較 Y 座標）
            if centerline_offsets['xlinec_centers'] and centerline_offsets['xlinep_centers']:
                xlinec_centers = centerline_offsets['xlinec_centers']
                xlinep_centers = centerline_offsets['xlinep_centers']
                
                print(f"\n   🔍 檢查 xlinec vs xlinep 對齊:")
                for i, (xlinec_y, xlinep_y) in enumerate(zip(xlinec_centers, xlinep_centers)):
                    diff = abs(xlinec_y - xlinep_y)
                    is_aligned = 1 if diff <= alignment_threshold else 0
                    centerline_offsets['xlinec_xlinep_alignment'].append({
                        'pair_index': i,
                        'xlinec_y': xlinec_y,
                        'xlinep_y': xlinep_y,
                        'difference': diff,
                        'aligned': is_aligned
                    })
                    status = "✅ 對齊" if is_aligned else "❌ 未對齊"
                    print(f"      配對 {i+1}: xlinec_y={xlinec_y:.2f}, xlinep_y={xlinep_y:.2f}, diff={diff:.2f}px {status}")
            
            # 檢查 ylinec 和 ylinep 的對齊（比較 X 座標）
            if centerline_offsets['ylinec_centers'] and centerline_offsets['ylinep_centers']:
                ylinec_centers = centerline_offsets['ylinec_centers']
                ylinep_centers = centerline_offsets['ylinep_centers']
                
                print(f"\n   🔍 檢查 ylinec vs ylinep 對齊:")
                for i, (ylinec_x, ylinep_x) in enumerate(zip(ylinec_centers, ylinep_centers)):
                    diff = abs(ylinec_x - ylinep_x)
                    is_aligned = 1 if diff <= alignment_threshold else 0
                    centerline_offsets['ylinec_ylinep_alignment'].append({
                        'pair_index': i,
                        'ylinec_x': ylinec_x,
                        'ylinep_x': ylinep_x,
                        'difference': diff,
                        'aligned': is_aligned
                    })
                    status = "✅ 對齊" if is_aligned else "❌ 未對齊"
                    print(f"      配對 {i+1}: ylinec_x={ylinec_x:.2f}, ylinep_x={ylinep_x:.2f}, diff={diff:.2f}px {status}")
            
            # 將 OpenCV 圖像轉換回 PIL 並儲存
            result_img_pil = Image.fromarray(cv2.cvtColor(result_img_cv, cv2.COLOR_BGR2RGB))
            centerline_image_path = os.path.join(images_dir, f"centerline_{Path(image_path).stem}.jpg")
            result_img_pil.save(centerline_image_path)
            print(f"   ✅ 中心線圖像已儲存: {centerline_image_path}")
            
        except Exception as e:
            print(f"   ⚠️ 中心線繪製失敗: {e}")
    
    # 將偏移量資訊添加到 performance_info
    if performance_info is not None:
        performance_info['centerline_offsets'] = centerline_offsets

    # Save YOLO format predictions
    pred_txt_path = os.path.join(preds_dir, f"detection_{Path(image_path).stem}.txt")
    with open(pred_txt_path, 'w') as f:
        for pred in predictions:
            f.write(f"{pred['class_id']} {pred['x_center']:.6f} {pred['y_center']:.6f} {pred['width']:.6f} {pred['height']:.6f}\n")

    # Save comparison results
    comparison_txt_path = os.path.join(reports_dir, f"comparison_{Path(image_path).stem}.txt")
    with open(comparison_txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Prediction Comparison Report for {Path(image_path).name}\n")
        f.write("="*50 + "\n\n")

        if performance_info:
            f.write("Performance Info:\n")
            f.write(f"  Quantization: {performance_info.get('quantization', 'FP32')}\n")
            if 'quantization_verification' in performance_info:
                ver = performance_info['quantization_verification']
                f.write(f"  Quantization Verified: dtype={ver['dtype']}, memory={ver['memory_mb']:.1f}MB\n")
            f.write(f"  Inference time: {performance_info['inference_time']:.3f} seconds\n")
            f.write(f"  Peak VRAM:      {performance_info.get('vram_usage_mb', 0):.2f} MB\n")
            f.write(f"  Predicted objects: {performance_info['predictions_count']}\n\n")

        f.write("[Section 1] IoU-Based Matching Statistics (物件級別評估):\n")
        f.write(f"  Total GT objects: {comparison_results['total_gt']}\n")
        f.write(f"  Total predicted: {comparison_results['total_pred']}\n")
        f.write(f"  IoU matched: {len(comparison_results['matches'])}\n")
        f.write(f"  False Positives: {len(comparison_results['false_positives'])}\n")
        f.write(f"  False Negatives: {len(comparison_results['false_negatives'])}\n\n")

        precision = len(comparison_results['matches']) / comparison_results['total_pred'] if comparison_results['total_pred'] > 0 else 0
        recall = len(comparison_results['matches']) / comparison_results['total_gt'] if comparison_results['total_gt'] > 0 else 0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        f.write("  Metrics:\n")
        f.write(f"    Precision: {precision:.3f}\n")
        f.write(f"    Recall: {recall:.3f}\n")
        f.write(f"    F1-Score: {f1_score:.3f}\n\n")

        if 'class_accuracy_stats' in performance_info:
            f.write("[Section 2] Count-Based Statistics (類別數量評估):\n")
            stats = performance_info['class_accuracy_stats']
            f.write("  Per-class counts:\n")
            for class_id in sorted(stats.keys()):
                stat = stats[class_id]
                class_name = class_names.get(class_id, f"Class_{class_id}")
                count_status = "OK" if stat['count_match'] else "FAIL"
                f.write(f"    {class_name} (ID:{class_id}): GT={stat['ground_truth']}, Pred={stat['predicted']}, IoU_matched={stat['iou_matched']}, Count_match={count_status}\n")
        
        # 添加中心線偏移量資訊
        if 'centerline_offsets' in performance_info:
            f.write("\n[Section 3] Centerline Offset Analysis (中心線偏移量分析):\n")
            offsets = performance_info['centerline_offsets']
            
            if offsets['x_axis_error'] is not None:
                f.write(f"  X-axis error (xline vs xlinep): {offsets['x_axis_error']:.3f} pixels\n")
                f.write(f"    xline centers: {offsets['xline_centers']}\n")
                f.write(f"    xlinep centers: {offsets['xlinep_centers']}\n")
            else:
                f.write("  X-axis error: N/A (insufficient detections)\n")
            
            if offsets['y_axis_error'] is not None:
                f.write(f"  Y-axis error (yline vs ylinep): {offsets['y_axis_error']:.3f} pixels\n")
                f.write(f"    yline centers: {offsets['yline_centers']}\n")
                f.write(f"    ylinep centers: {offsets['ylinep_centers']}\n")
            else:
                f.write("  Y-axis error: N/A (insufficient detections)\n")
            
            # 添加對齊檢查結果
            f.write("\n[Section 4] Centerline Alignment Check (中心線對齊檢查):\n")
            f.write("  Alignment threshold: 3.0 pixels\n\n")
            
            # xlinec vs xlinep 對齊
            if 'xlinec_xlinep_alignment' in offsets and offsets['xlinec_xlinep_alignment']:
                f.write("  xlinec vs xlinep alignment:\n")
                for pair in offsets['xlinec_xlinep_alignment']:
                    status = "ALIGNED (1)" if pair['aligned'] == 1 else "NOT ALIGNED (0)"
                    f.write(f"    Pair {pair['pair_index']+1}: xlinec_y={pair['xlinec_y']:.2f}, xlinep_y={pair['xlinep_y']:.2f}, "
                           f"diff={pair['difference']:.2f}px -> {status}\n")
            else:
                f.write("  xlinec vs xlinep alignment: N/A (insufficient detections)\n")
            
            # ylinec vs ylinep 對齊
            if 'ylinec_ylinep_alignment' in offsets and offsets['ylinec_ylinep_alignment']:
                f.write("\n  ylinec vs ylinep alignment:\n")
                for pair in offsets['ylinec_ylinep_alignment']:
                    status = "ALIGNED (1)" if pair['aligned'] == 1 else "NOT ALIGNED (0)"
                    f.write(f"    Pair {pair['pair_index']+1}: ylinec_x={pair['ylinec_x']:.2f}, ylinep_x={pair['ylinep_x']:.2f}, "
                           f"diff={pair['difference']:.2f}px -> {status}\n")
            else:
                f.write("\n  ylinec vs ylinep alignment: N/A (insufficient detections)\n")

    return class_names


def generate_aggregated_summary(all_performance_info, class_names, output_dir):
    """
    生成彙總報告
    """
    if not all_performance_info:
        print("⚠️ No performance info collected, skipping aggregated summary.")
        return

    print("\n" + "="*60)
    print("📊 正在生成彙總分析報告...")
    print("="*60)

    agg_gt, agg_pred, agg_iou_matched = Counter(), Counter(), Counter()
    agg_count_match, total_classes_processed = Counter(), Counter()
    
    total_gt_all, total_pred_all, total_iou_matched_all = 0, 0, 0
    total_inference_time = 0
    total_images = len(all_performance_info)

    for perf_info in all_performance_info:
        total_gt_all += perf_info['summary']['total_expected']
        total_pred_all += perf_info['summary']['total_predicted']
        total_iou_matched_all += perf_info['summary']['total_iou_matched']
        total_inference_time += perf_info['inference_time']

        for class_id, stats in perf_info.get('class_accuracy_stats', {}).items():
            agg_gt[class_id] += stats['ground_truth']
            agg_pred[class_id] += stats['predicted']
            agg_iou_matched[class_id] += stats['iou_matched']
            
            if stats['ground_truth'] > 0:
                total_classes_processed[class_id] += 1 
                if stats['count_match']:
                    agg_count_match[class_id] += 1

    all_class_ids = set(agg_gt.keys()) | set(agg_pred.keys())
    if not all_class_ids and class_names:
         all_class_ids = set(class_names.keys())
         all_class_ids.discard(0) 

    precision_all = total_iou_matched_all / total_pred_all if total_pred_all > 0 else 0
    recall_all = total_iou_matched_all / total_gt_all if total_gt_all > 0 else 0
    f1_all = 2 * (precision_all * recall_all) / (precision_all + recall_all) if (precision_all + recall_all) > 0 else 0
    avg_inference_time = total_inference_time / total_images if total_images > 0 else 0
    fps = total_images / total_inference_time if total_inference_time > 0 else 0
    
    # Calculate Average VRAM
    total_vram = sum(p.get('vram_usage_mb', 0) for p in all_performance_info)
    avg_vram = total_vram / total_images if total_images > 0 else 0

    summary_path = os.path.join(output_dir, "analysis_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("Aggregated Object Detection Analysis Summary Report\n")
        f.write("="*50 + "\n\n")
        f.write(f"Processed {total_images} images.\n\n")
        
        f.write("[Overall IoU-Based Metrics (All Classes)]\n")
        f.write(f"  Total GT Objects:     {total_gt_all}\n")
        f.write(f"  Total Predictions:  {total_pred_all}\n")
        f.write(f"  Total IoU Matched:  {total_iou_matched_all}\n")
        f.write(f"  ------------------------------\n")
        f.write(f"  Overall Precision:  {precision_all:.4f}\n")
        f.write(f"  Overall Recall:     {recall_all:.4f}\n")
        f.write(f"  Overall F1-Score:   {f1_all:.4f}\n\n")
        
        f.write("[Performance Metrics]\n")
        f.write(f"  Quantization:           {all_performance_info[0].get('quantization', 'N/A')}\n")
        f.write(f"  Avg. Inference Time:  {avg_inference_time:.3f} seconds/image\n")
        f.write(f"  Avg. Peak VRAM Usage: {avg_vram:.2f} MB\n")
        f.write(f"  Frames Per Second (FPS): {fps:.2f}\n")
        f.write(f"  Total Inference Time:   {total_inference_time:.3f} seconds\n\n")

        f.write("[Detailed Per-Class Statistics]\n")
        f.write("Class Name   | GT   | Pred | IoU Matched | Count Match % | Precision | Recall | F1-Score\n")
        f.write("-" * 80 + "\n")

        for class_id in sorted(all_class_ids):
            if class_id == 0: continue 
            
            name = class_names.get(class_id, f"Class_{class_id}")
            gt_count = agg_gt.get(class_id, 0)
            pred_count = agg_pred.get(class_id, 0)
            matched_count = agg_iou_matched.get(class_id, 0)
            
            p = matched_count / pred_count if pred_count > 0 else 0
            r = matched_count / gt_count if gt_count > 0 else 0
            f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
            
            total_imgs_for_class = total_classes_processed.get(class_id, 0)
            count_acc_val = (agg_count_match.get(class_id, 0) / total_imgs_for_class * 100) if total_imgs_for_class > 0 else 0
            count_acc_str = f"{count_acc_val:.1f}% ({agg_count_match.get(class_id, 0)}/{total_imgs_for_class})"

            f.write(f"{name:<12} | {gt_count:<4} | {pred_count:<4} | {matched_count:<11} | {count_acc_str:>13} | {p:>9.3f} | {r:>6.3f} | {f1:>8.3f}\n")
    
    print(f"✓ 彙總分析報告已儲存至: {summary_path}")

def main():
    parser = argparse.ArgumentParser(description='RF-DETR 預測腳本 - 整合預測與比對功能 (支援批次處理 - JSON GT)')

    # *** 單張圖片路徑 (可選) ***
    parser.add_argument('--image_path', type=str, default=None,
                       help='單張輸入圖片路徑；若提供此參數，將只針對該圖片做預測')

    # *** 預設資料夾路徑：改為 v6 / nmosv6_coco/valid ***
    parser.add_argument('--image_dir', type=str, default='dataset/nmosv6_coco/valid',
                       help='輸入圖片資料夾路徑 (預設: dataset/nmosv6_coco/valid)')
    
    # *** 移除 --label_dir ***
    
    # *** --json_path 現在是 GT 的來源 (預設指向 v6 / nmosv6_coco) ***
    parser.add_argument('--json_path', type=str, 
                       default='dataset/nmosv6_coco/valid/_annotations.coco.json',
                       help='COCO JSON 註釋檔案的路徑 (預設: dataset/nmosv6_coco/valid/_annotations.coco.json，用於載入類別名稱和 GT 標註)')

    # 模型參數
    parser.add_argument('--weights', type=str, default='output/best_output',
                       help='訓練權重檔案路徑或目錄 (預設: output/best_output)')
    parser.add_argument('--model_type', type=str, default=None, choices=['nano', 'small', 'base', 'medium', 'large'],
                       help='模型類型 (預設: None, 將嘗試自動推斷)')
    parser.add_argument('--num_classes', type=int, default=None,
                       help='資料集類別數（不含背景）。若權重無法推斷時作為回退。')

    # 預測參數
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='信心閾值 (0-1, 預設: 0.5)')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                       help='IoU 閾值用於比較 (預設: 0.5)')
    parser.add_argument('--no_class_filter', action='store_true', default=False,
                       help='不過濾數字/錯誤類別（預設過濾）。用於偵錯類別對不上問題')

    # 量化參數
    parser.add_argument('--precision', type=str, default=None,
                       choices=['fp32', 'fp16', 'fp8', 'int8', 'int4'],
                       help='模型精度量化 (fp32: 標準精度, fp16: 半精度, fp8: 8位浮點, int8: 8位整數, int4: 4位整數)')

    # 輸出參數
    parser.add_argument('--output_dir', type=str, default=None,
                       help='輸出目錄 (預設: 自動建立時間戳目錄)')
    parser.add_argument('--no_display', action='store_true', default=False,
                       help='不顯示預測結果圖片 (預設: False)')
    
    parser.add_argument('--fix_gt', action='store_true', default=False,
                       help='(批次) 在載入 JSON 時, 修正錯誤的類別 ID (例如 num0 -> xline)')
    parser.add_argument('--skip_gt', action='store_true', default=False,
                       help='跳過讀取 Ground Truth，僅使用權重進行預測並輸出類別統計')

    args = parser.parse_args()

    # 檢查輸入來源：單張圖片或資料夾
    if args.image_path is not None:
        if not os.path.isfile(args.image_path):
            print(f"❌ 找不到輸入圖片檔案: {args.image_path}")
            return
        # 若指定單張圖片，image_dir 只用來推斷檔名與路徑，不再檢查其是否存在
        image_dir_for_listing = os.path.dirname(args.image_path) or '.'
    else:
        if not os.path.isdir(args.image_dir):
            print(f"❌ 找不到輸入圖片資料夾: {args.image_dir}")
            return
        image_dir_for_listing = args.image_dir

    if not args.skip_gt:
        # *** 修改：只檢查 json_path ***
        if not args.json_path or not os.path.exists(args.json_path):
             print(f"❌ 找不到 COCO JSON 檔案: {args.json_path}。這是載入 GT 標註所必需的。")
             return

    # *** 修改：在這裡一次性載入所有 GT 標註 ***
    all_gt_data = {}
    if not args.skip_gt:
        all_gt_data = load_and_parse_coco_gt(args.json_path, args.fix_gt)
    
    # 取得圖片列表
    image_files = []
    supported_exts = ['.png', '.jpg', '.jpeg', '.bmp', '.webp']

    if args.image_path is not None:
        # 只處理單張圖片
        stem = os.path.basename(args.image_path)
        if not any(stem.lower().endswith(ext) for ext in supported_exts):
            print(f"❌ 指定的檔案副檔名不在支援清單內: {stem}")
            return
        image_files.append(stem)
        args.image_dir = image_dir_for_listing  # 後面組合路徑時仍使用 image_dir
        print(f"✓ 單張圖片模式: {args.image_path}")
    else:
        for f in os.listdir(image_dir_for_listing):
            if any(f.lower().endswith(ext) for ext in supported_exts):
                image_files.append(f)
    
    if not image_files:
        print(f"❌ 在 {args.image_dir} 中找不到任何圖片檔案。")
        return

    print(f"✓ 找到 {len(image_files)} 張圖片。")

    # 檢查權重檔案或目錄 (處理批次權重)
    if not args.weights:
        print("❌ 找不到訓練權重檔案，請使用 --weights 指定有效路徑。")
        return

    weights_list = []
    if os.path.isdir(args.weights):
        print(f"📂 偵測到權重目錄: {args.weights}")
        # 遞迴搜尋所有 .pth 檔案
        for root, dirs, files in os.walk(args.weights):
            for file in files:
                if file.endswith('.pth') and 'checkpoint' in file: # 簡單過濾 checkpoint 檔案
                    weights_list.append(os.path.join(root, file))
        
        # 如果沒找到含有 checkpoint 的，就找所有 .pth
        if not weights_list:
             for root, dirs, files in os.walk(args.weights):
                for file in files:
                    if file.endswith('.pth'):
                        weights_list.append(os.path.join(root, file))
        
        print(f"✓ 在目錄中找到 {len(weights_list)} 個權重檔案。")
    else:
        if os.path.exists(args.weights):
            weights_list.append(args.weights)
        else:
             print(f"❌ 找不到訓練權重檔案: {args.weights}")
             return

    # *** 權重批次處理迴圈 ***
    original_output_dir = args.output_dir # 記錄原始指令的 output_dir

    for w_idx, weight_path in enumerate(weights_list):
        print("\n" + "#"*80)
        print(f"🚀 [權重 {w_idx+1}/{len(weights_list)}] 正在處理: {weight_path}")
        print("#"*80)

        # 決定當次輸出的目錄
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        weight_parent_name = Path(weight_path).parent.name
        
        # 嘗試從目錄名稱推斷 model_type
        current_model_type = args.model_type
        if current_model_type is None:
            # 簡單推斷邏輯
            lower_name = weight_parent_name.lower()
            if 'nano' in lower_name: current_model_type = 'nano'
            elif 'small' in lower_name: current_model_type = 'small'
            elif 'medium' in lower_name: current_model_type = 'medium'
            elif 'large' in lower_name: current_model_type = 'large'
            elif 'base' in lower_name: current_model_type = 'base'
            else: current_model_type = 'small' # 回退預設
            print(f"🔍 從目錄名稱自動推斷模型類型: {current_model_type}")

        # 如果使用者有指定 output_dir，則在其下建立子目錄；否則使用 result/
        if original_output_dir:
             current_output_dir = os.path.join(original_output_dir, f"{weight_parent_name}")
        else:
             current_output_dir = f"result/{timestamp}_{weight_parent_name}"
        
        os.makedirs(current_output_dir, exist_ok=True)
        print(f"✓ 本次輸出目錄: {current_output_dir}")

        # 載入模型
        print("正在載入模型...")
        try:
            model, quant_verification, class_names = load_model(
                weight_path, current_model_type, args.precision, 
                num_classes=args.num_classes, 
                coco_json_path=args.json_path 
            )
        except Exception as e:
            print(f"❌ 模型載入失敗，跳過此權重: {e}")
            continue

        print(f"✓ 模型載入完畢。偵測到 {len(class_names)} 個類別。")
        
        all_performance_info = []

        # *** 圖片預測迴圈 ***
        for i, image_name in enumerate(image_files):
            print("\n" + "-"*60)
            print(f"處理中 ({i+1}/{len(image_files)}): {image_name}")
            print("-"*60)
            
            image_path = os.path.join(args.image_dir, image_name)
            
            # 取得 GT
            gt_annotations = []
            if not args.skip_gt:
                gt_annotations = all_gt_data.get(image_name)
                if gt_annotations is None:
                    # print(f"⚠️ 在 {args.json_path} 中找不到圖片 {image_name} 的標註。跳過此圖片的 GT 比對。")
                    gt_annotations = [] 
                else:
                    print(f"✓ 載入 {len(gt_annotations)} 個 GT 標註。")

            predictions, filtered_gt, comparison_results, performance_info = predict_and_compare(
                model, image_path, gt_annotations, args.confidence, 
                quantization_type=args.precision,
                apply_class_filter=(not args.no_class_filter),
                iou_threshold=args.iou_threshold
            )
            
            performance_info['quantization_verification'] = quant_verification
            
            # 注意：這裡 class_names 可能會被 update，但通常應該不變
            class_names = save_results(image_path, predictions, comparison_results, filtered_gt, 
                                    current_output_dir, class_names, performance_info)

            img_stem = Path(image_path).stem
            # print(f"  處理完畢: {image_name}, Time: {performance_info['inference_time']:.3f}s")

            all_performance_info.append(performance_info)

        # *** 生成該權重的彙總報告 ***
        if not args.skip_gt:
            generate_aggregated_summary(all_performance_info, class_names, current_output_dir)
        else:
            print(f"\n⚙️ (已跳過 GT) 完成。")
            # 簡易統計
            total_time = sum(p['inference_time'] for p in all_performance_info)
            avg_vram = sum(p.get('vram_usage_mb', 0) for p in all_performance_info) / len(all_performance_info) if all_performance_info else 0
            if len(all_performance_info) > 0:
                print(f"平均 VRAM: {avg_vram:.2f} MB")
                print(f"總時間: {total_time:.3f} s")

        # 生成顏色參考圖
        try:
            color_ref_width = 600
            color_ref_height = max(400, (len(class_colors) + 3) * 20)
            color_ref_image = Image.new('RGB', (color_ref_width, color_ref_height), (255, 255, 255))
            color_draw = ImageDraw.Draw(color_ref_image)
            color_font_paths = [
                "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc", 
                "C:/Windows/Fonts/mingliu.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
            color_font = None
            for cfp in color_font_paths:
                try: color_font = ImageFont.truetype(cfp, 14); break
                except: continue
            if color_font is None: 
                try: color_font = ImageFont.load_default(14)
                except: color_font = ImageFont.load_default()

            color_draw.text((20, 20), "Class Color Reference", fill=(0, 0, 0), font=color_font)
            x, y = 20, 60
            box_size, spacing = 30, 40
            for class_id in sorted(class_colors.keys()):
                color = class_colors[class_id]
                class_name = class_names.get(class_id, f"Class_{class_id}")
                color_draw.rectangle([x, y, x + box_size, y + box_size], fill=color, outline=(0, 0, 0))
                color_draw.text((x + box_size + 10, y + 5), f"{class_name} (ID:{class_id})", fill=(0, 0, 0), font=color_font)
                y += spacing
                if y > color_ref_height - 60:
                    x += 250; y = 60
            color_ref_path = os.path.join(current_output_dir, "color_reference.jpg")
            color_ref_image.save(color_ref_path)
            print(f"✓ 類別顏色參考圖已儲存: {color_ref_path}")
        except Exception as e:
            print(f"⚠️ 無法生成顏色參考圖: {e}")

    print(f"\n所有權重處理完成！")

if __name__ == '__main__':
    main()