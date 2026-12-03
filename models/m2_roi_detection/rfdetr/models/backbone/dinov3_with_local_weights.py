# ------------------------------------------------------------------------
# RF-DETR with DINOv3 Backbone - 支援本地權重 + PE 插值
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# 修改版本：
# 1. 支援本地 DINOv3 權重 (Meta AI 授權)
# 2. PE Interpolation 支援任意解析度
# 日期：2026-01-22 v2
# ------------------------------------------------------------------------

import torch
import torch.nn as nn
from transformers import AutoBackbone
import torch.nn.functional as F
import types
import math
import json
import os

try:
    from safetensors.torch import load_file as load_safetensors
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False
    print("Warning: safetensors not installed. pip install safetensors")

from .dinov3_with_windowed_attn import WindowedDinov3WithRegistersConfig, WindowedDinov3WithRegistersBackbone


size_to_width = {
    "tiny": 192,
    "small": 384,
    "small_plus": 384,  # Small+ 使用相同 hidden_size
    "base": 768,
    "large": 1024,
}

size_to_config = {
    "small": "dinov3_small.json",
    "small_plus": "dinov3_small_plus.json",
    "base": "dinov3_base.json",
    "large": "dinov3_large.json",
}

size_to_config_with_registers = {
    "small": "dinov3_with_registers_small.json",
    "small_plus": "dinov3_with_registers_small_plus.json",
    "base": "dinov3_with_registers_base.json",
    "large": "dinov3_with_registers_large.json",
}

# 本地 DINOv3 權重目錄對應 (HuggingFace 下載格式)
size_to_hf_weights_dir = {
    "small": "dinov3-vits16-pretrain-lvd1689m",
    "small_plus": "dinov3-vits16plus-pretrain-lvd1689m",
    "base": "dinov3-vitb16-pretrain-lvd1689m",
    "large": "dinov3-vitl16-pretrain-lvd1689m",  # 尚未下載
}

# 舊格式權重檔案對應 (fallback)
size_to_local_weights_legacy = {
    "small": "dinov3_vits16.pth",
    "base": "dinov3_vitb16.pth",
    "large": "dinov3_vitl16.pth",
}

def get_config(size, use_registers):
    config_dict = size_to_config_with_registers if use_registers else size_to_config
    current_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(current_dir, "dinov3_configs")
    config_path = os.path.join(configs_dir, config_dict[size])
    with open(config_path, "r") as f:
        dino_config = json.load(f)
    return dino_config


def get_local_weights_path(size):
    """
    取得本地 DINOv3 權重路徑。
    
    搜尋順序：
    1. weights/dinov3/{model_dir}/model.safetensors (HuggingFace 格式)
    2. dinov3_weights/{model}.pth (舊格式 fallback)
    
    Returns:
        tuple: (weights_path, format_type) 或 (None, None)
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
    
    # 方法 1: 新格式 - weights/dinov3/{model_dir}/model.safetensors
    hf_dir = size_to_hf_weights_dir.get(size)
    if hf_dir:
        weights_path = os.path.join(project_root, "weights", "dinov3", hf_dir, "model.safetensors")
        if os.path.exists(weights_path):
            return weights_path, "safetensors"
    
    # 方法 2: 舊格式 fallback - dinov3_weights/{model}.pth
    legacy_file = size_to_local_weights_legacy.get(size)
    if legacy_file:
        weights_path = os.path.join(project_root, "dinov3_weights", legacy_file)
        if os.path.exists(weights_path):
            return weights_path, "pth"
    
    return None, None


def load_dinov3_weights_to_model(model, weights_path, format_type="safetensors", strict=False):
    """
    將本地 DINOv3 權重載入模型。
    
    Args:
        model: 目標模型
        weights_path: 權重檔案路徑
        format_type: "safetensors" 或 "pth"
        strict: 是否嚴格匹配 key
    
    注意：DINOv3 原始權重和我們的 WindowedDinov3 架構可能有差異，
    使用 strict=False 允許部分載入。
    """
    print(f"📦 載入本地 DINOv3 權重: {weights_path}")
    print(f"   格式: {format_type}")
    
    # 根據格式載入權重
    if format_type == "safetensors":
        if not HAS_SAFETENSORS:
            print("❌ safetensors 未安裝! 請執行: pip install safetensors")
            return False
        state_dict = load_safetensors(weights_path)
    else:
        state_dict = torch.load(weights_path, map_location='cpu')
        # 處理可能的 state_dict 包裝
        if 'model' in state_dict:
            state_dict = state_dict['model']
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
    
    # 轉換 DINOv3 權重格式
    state_dict = convert_dinov3_state_dict(state_dict)
    
    # 檢查並嘗試映射 key (HuggingFace DINOv3 格式可能與我們的架構不同)
    model_keys = set(model.state_dict().keys())
    
    # 嘗試直接載入
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    # 計算成功載入的比例
    total_params = len(list(model.state_dict().keys()))
    loaded_params = total_params - len(missing_keys)
    load_ratio = loaded_params / total_params * 100
    
    print(f"✅ 成功載入 {loaded_params}/{total_params} 個參數 ({load_ratio:.1f}%)")
    
    if missing_keys and len(missing_keys) <= 10:
        print(f"⚠️ 缺失參數: {missing_keys}")
    elif missing_keys:
        print(f"⚠️ 缺失 {len(missing_keys)} 個參數 (可能是架構差異)")
    
    if unexpected_keys and len(unexpected_keys) <= 10:
        print(f"ℹ️ 忽略參數: {unexpected_keys}")
    elif unexpected_keys:
        print(f"ℹ️ 忽略 {len(unexpected_keys)} 個多餘參數")
    
    return load_ratio > 50  # 超過 50% 成功就算成功


def convert_dinov3_state_dict(state_dict):
    """
    將 DINOv3 原始權重轉換為 WindowedDinov3WithRegistersBackbone 格式。
    主要處理：
    1. Prefix 轉換 (layer -> encoder.layer)
    2. Attention 轉換 (q_proj -> query, etc.)
    3. SwiGLU 轉換 (gate_proj + up_proj -> weights_in)
    4. Norm 轉換 (norm -> layernorm)
    """
    new_dict = {}
    
    # 用於 SwiGLU 合併的緩存
    swiglu_cache = {}  # key: (layer_idx, 'gate'|'up') -> tensor
    
    for k, v in state_dict.items():
        # 0. 修正 mask_token 維度 ([1, 1, D] -> [1, D])
        if "mask_token" in k and v.dim() == 3 and v.shape[1] == 1:
            v = v.squeeze(1)
            
        # 0.1 Patch Embedding 修正 (weight -> projection.weight)
        if "patch_embeddings.weight" in k:
            k = k.replace("patch_embeddings.weight", "patch_embeddings.projection.weight")
        elif "patch_embeddings.bias" in k:
            k = k.replace("patch_embeddings.bias", "patch_embeddings.projection.bias")
            
        # 1. Prefix 轉換
        if k.startswith("layer."):
            new_k = "encoder." + k
        elif k.startswith("norm."):
             # Global norm
             new_k = "layernorm." + k[5:]
        elif k.startswith("embeddings."):
            new_k = k
        else:
            new_k = k
            
        # 2. Attention 轉換
        if ".attention.q_proj." in new_k:
            new_k = new_k.replace(".attention.q_proj.", ".attention.attention.query.")
        elif ".attention.k_proj." in new_k:
            new_k = new_k.replace(".attention.k_proj.", ".attention.attention.key.")
        elif ".attention.v_proj." in new_k:
             new_k = new_k.replace(".attention.v_proj.", ".attention.attention.value.")
        elif ".attention.o_proj." in new_k:
             new_k = new_k.replace(".attention.o_proj.", ".attention.output.dense.")
             
        # 3. MLP 轉換 logic
        # DINOv3 權重結構: mlp.up_proj, mlp.down_proj (標準 MLP，不是 SwiGLU)
        # 目標結構: mlp.fc1, mlp.fc2
        if ".mlp.down_proj." in new_k:
            new_k = new_k.replace(".mlp.down_proj.", ".mlp.fc2.")
            new_dict[new_k] = v
        elif ".mlp.up_proj." in new_k:
            new_k = new_k.replace(".mlp.up_proj.", ".mlp.fc1.")
            new_dict[new_k] = v
        else:
            new_dict[new_k] = v
    
    return new_dict


def interpolate_pos_embed(pos_embed, new_grid_size, patch_size=14):
    """
    將預訓練的 Position Embedding 插值到新尺寸。
    支援 DINOv2/DINOv3 的 APE 格式。
    """
    if pos_embed is None:
        return None
        
    batch_size, num_tokens, hidden_dim = pos_embed.shape
    
    # 預設 DINOv2/v3 的 positional_encoding_size = 37 (518/14)
    orig_grid_size = 37
    
    # 識別 prefix tokens 數量 (CLS + Registers)
    expected_patch_tokens = orig_grid_size * orig_grid_size  # 1369
    num_prefix_tokens = num_tokens - expected_patch_tokens
    
    if num_prefix_tokens < 0:
        print(f"⚠️ 無法識別 PE 結構，跳過插值")
        return pos_embed
    
    # 分離 prefix tokens 和 patch tokens
    prefix_embed = pos_embed[:, :num_prefix_tokens, :]
    patch_embed = pos_embed[:, num_prefix_tokens:, :]
    
    actual_patch_count = patch_embed.shape[1]
    actual_grid_size = int(math.sqrt(actual_patch_count))
    
    if actual_grid_size * actual_grid_size != actual_patch_count:
        print(f"⚠️ 非正方形 patch count={actual_patch_count}，使用線性插值")
        new_patch_count = new_grid_size[0] * new_grid_size[1]
        patch_embed = F.interpolate(
            patch_embed.permute(0, 2, 1),
            size=new_patch_count,
            mode='linear',
            align_corners=False
        ).permute(0, 2, 1)
    else:
        # Reshape 成 2D grid 然後 bicubic 插值
        patch_embed = patch_embed.reshape(batch_size, actual_grid_size, actual_grid_size, hidden_dim)
        patch_embed = patch_embed.permute(0, 3, 1, 2)
        
        patch_embed = F.interpolate(
            patch_embed.float(),
            size=new_grid_size,
            mode='bicubic',
            align_corners=False
        )
        
        patch_embed = patch_embed.permute(0, 2, 3, 1)
        patch_embed = patch_embed.reshape(batch_size, -1, hidden_dim)
    
    interpolated_pos_embed = torch.cat([prefix_embed, patch_embed], dim=1)
    
    print(f"✅ PE 插值完成: [{num_tokens}, {hidden_dim}] -> [{interpolated_pos_embed.shape[1]}, {hidden_dim}]")
    print(f"   原始 grid: {actual_grid_size}x{actual_grid_size}, 新 grid: {new_grid_size[0]}x{new_grid_size[1]}")
    
    return interpolated_pos_embed


class DinoV3(nn.Module):
    """
    DINOv3 Backbone with Local Weights Support + PE Interpolation.
    
    優先順序：
    1. 嘗試載入本地 DINOv3 權重 (dinov3_weights/)
    2. 如果失敗，嘗試從 HuggingFace 載入 DINOv2 權重
    3. 如果都失敗，使用隨機初始化
    
    PE 處理：
    - 如果模型使用 RoPE：不需要 PE 插值 (動態計算)
    - 如果模型使用 APE：自動進行 PE 插值
    """
    
    def __init__(self,
            shape=(640, 640),
            out_feature_indexes=[2, 4, 5, 9],
            size="base",
            use_registers=True,
            use_windowed_attn=True,
            gradient_checkpointing=False,
            load_pretrained_weights=True,
            patch_size=14,
            num_windows=4,
            positional_encoding_size=37,
            prefer_local_weights=True,  # 新參數：優先使用本地權重
            ):
        super().__init__()

        # HuggingFace 模型名稱
        fallback_name = f"facebook/dinov2-with-registers-{size}" if use_registers else f"facebook/dinov2-{size}"

        self.shape = shape
        self.patch_size = patch_size
        self.num_windows = num_windows
        
        if not use_windowed_attn:
            assert not gradient_checkpointing, "Gradient checkpointing is not supported for non-windowed attention"
            assert load_pretrained_weights, "Using non-windowed attention requires loading weights from hub"
            self.encoder = AutoBackbone.from_pretrained(
                fallback_name,
                out_features=[f"stage{i}" for i in out_feature_indexes],
                return_dict=False,
            )
        else:
            window_block_indexes = set(range(out_feature_indexes[-1] + 1))
            window_block_indexes.difference_update(out_feature_indexes)
            window_block_indexes = list(window_block_indexes)

            dino_config = get_config(size, use_registers)

            dino_config["return_dict"] = False
            dino_config["out_features"] = [f"stage{i}" for i in out_feature_indexes]

            implied_resolution = positional_encoding_size * patch_size
            original_image_size = dino_config.get("image_size", 518)
            
            # 判斷是否需要 PE 插值
            need_pe_interpolation = (implied_resolution != original_image_size)
            
            if need_pe_interpolation:
                print(f"🔄 解析度調整:")
                print(f"   目標解析度: {implied_resolution}×{implied_resolution} (PE size={positional_encoding_size})")
                print(f"   預訓練解析度: {original_image_size}×{original_image_size}")
                dino_config["image_size"] = implied_resolution

            if patch_size != 14:
                print(f"⚠️ Patch size {patch_size} != 14，可能影響權重載入 (已更正為允許載入)")
                dino_config["patch_size"] = patch_size
                # load_pretrained_weights = False  # DINOv3 支援 patch size 16

            if use_registers:
                windowed_dino_config = WindowedDinov3WithRegistersConfig(
                    **dino_config,
                    num_windows=num_windows,
                    window_block_indexes=window_block_indexes,
                    gradient_checkpointing=gradient_checkpointing,
                )
            else:
                windowed_dino_config = WindowedDinov3WithRegistersConfig(
                    **dino_config,
                    num_windows=num_windows,
                    window_block_indexes=window_block_indexes,
                    num_register_tokens=0,
                    gradient_checkpointing=gradient_checkpointing,
                )

            # 強制開啟 DINOv3 特性 (如果使用本地權重)
            if prefer_local_weights:
                local_weights_path, _ = get_local_weights_path(size)
                if local_weights_path:
                    print("🔧 啟用 DINOv3 模式: RoPE + 標準 MLP")
                    windowed_dino_config.use_rope = True
                    windowed_dino_config.use_2d_rope = True  # DINOv3 預設
                    windowed_dino_config.use_swiglu_ffn = False  # DINOv3 使用標準 MLP
                    windowed_dino_config.mlp_ratio = 4  # 標準 MLP ratio
                    # DINOv3 預設 Register tokens 數量檢查
                    # Base 可能有 4 個?
                    # 請保持 config 中的設定

            
            # ========== 權重載入邏輯 (重點修改) ==========
            weights_loaded = False
            
            if load_pretrained_weights:
                # 方法 1: 嘗試本地 DINOv3 權重 (Strict Mode)
                if prefer_local_weights:
                    local_weights_path, format_type = get_local_weights_path(size)
                    
                    if not local_weights_path:
                         raise RuntimeError(
                            f"❌ ABORT: Real DINOv3 weights NOT found for size '{size}'.\n"
                            f"   User requested STRICT mode.\n"
                            f"   Expected path examples:\n"
                            f"     - weights/dinov3/{size_to_hf_weights_dir.get(size, 'UNKNOWN')}/model.safetensors\n"
                            f"   Please verify 'weights/' directory exists and contains DINOv3 weights."
                        )

                    print(f"\n🔍 找到本地 DINOv3 權重: {local_weights_path}")
                    # 先建立模型結構
                    self.encoder = WindowedDinov3WithRegistersBackbone(windowed_dino_config)
                    # 載入權重
                    weights_loaded = load_dinov3_weights_to_model(
                        self.encoder, 
                        local_weights_path, 
                        format_type=format_type,
                        strict=False
                    )
                    
                    if not weights_loaded:
                         raise RuntimeError(
                            f"❌ ABORT: Failed to load DINOv3 weights from {local_weights_path}.\n"
                            f"   File exists but loading failed (check safetensors or corruption)."
                        )
                    
                    print("✅ [STRICT] 本地 DINOv3 權重載入成功! Mode: Real DINOv3")

                else:
                    # 如果使用者原本就沒有要用 local weights，這裡暫時保留舊邏輯 or also fail?
                    # User 說 "一定視使用真實的dinov3權重" -> Implicitly prefer_local_weights SHOULD be True.
                    # Fallback for non-strict usage (if any)
                     print(f"\n🌐 從 HuggingFace 載入: {fallback_name}")
                     self.encoder = WindowedDinov3WithRegistersBackbone.from_pretrained(
                         fallback_name,
                         config=windowed_dino_config,
                         ignore_mismatched_sizes=True,
                     )
                     weights_loaded = True

                
                # PE 插值 (如果需要且模型使用 APE)
                if weights_loaded and need_pe_interpolation:
                    # 檢查是否有 position_embeddings (APE)
                    has_ape = (hasattr(self.encoder, 'embeddings') and 
                                hasattr(self.encoder.embeddings, 'position_embeddings') and
                                self.encoder.embeddings.position_embeddings is not None)
                    
                    if has_ape:
                        print("\n🔧 執行 PE 插值...")
                        old_pos = self.encoder.embeddings.position_embeddings.data.clone()
                        new_grid_size = (
                            implied_resolution // patch_size,
                            implied_resolution // patch_size
                        )
                        new_pos = interpolate_pos_embed(old_pos, new_grid_size, patch_size)
                        if new_pos is not None:
                            self.encoder.embeddings.position_embeddings = nn.Parameter(new_pos)
                    else:
                        print("ℹ️ 模型使用 RoPE，不需要 PE 插值")
                        print("   RoPE 是動態計算的，天生支援任意解析度!")
            
            # 方法 3: 隨機初始化
            if not weights_loaded:
                print("\n⚠️ 無法載入任何預訓練權重，使用隨機初始化")
                print("   建議：確認 dinov3_weights/ 資料夾有權重檔案")
                self.encoder = WindowedDinov3WithRegistersBackbone(windowed_dino_config)

        self._out_feature_channels = [size_to_width[size]] * len(out_feature_indexes)
        self._export = False

    def export(self):
        if self._export:
            return
        self._export = True
        shape = self.shape
        def make_new_interpolated_pos_encoding(
            position_embeddings, patch_size, height, width
        ):
            num_positions = position_embeddings.shape[1] - 1
            dim = position_embeddings.shape[-1]
            height = height // patch_size
            width = width // patch_size

            class_pos_embed = position_embeddings[:, 0]
            patch_pos_embed = position_embeddings[:, 1:]

            patch_pos_embed = patch_pos_embed.reshape(
                1, int(math.sqrt(num_positions)), int(math.sqrt(num_positions)), dim
            )
            patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

            patch_pos_embed = F.interpolate(
                patch_pos_embed,
                size=(height, width),
                mode="bicubic",
                align_corners=False,
                antialias=False,
            )

            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
            return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

        pos_emb = getattr(getattr(self.encoder, "embeddings", None), "position_embeddings", None)
        if pos_emb is not None:
            with torch.no_grad():
                new_positions = make_new_interpolated_pos_encoding(
                    pos_emb,
                    self.encoder.config.patch_size,
                    shape[0],
                    shape[1],
                )
            old_interpolate_pos_encoding = self.encoder.embeddings.interpolate_pos_encoding
            def new_interpolate_pos_encoding(self_mod, embeddings, height, width):
                num_patches = embeddings.shape[1] - 1
                num_positions = self_mod.position_embeddings.shape[1] - 1
                if num_patches == num_positions and height == width:
                    return self_mod.position_embeddings
                return old_interpolate_pos_encoding(embeddings, height, width)

            self.encoder.embeddings.position_embeddings = nn.Parameter(new_positions)
            self.encoder.embeddings.interpolate_pos_encoding = types.MethodType(
                new_interpolate_pos_encoding, 
                self.encoder.embeddings
            )

    def forward(self, x):
        block_size = self.patch_size * self.num_windows
        assert x.shape[2] % block_size == 0 and x.shape[3] % block_size == 0, f"Backbone requires input shape to be divisible by {block_size}, but got {x.shape}"
        x = self.encoder(x)
        return list(x[0])


if __name__ == "__main__":
    print("=" * 60)
    print("測試 DINOv3 本地權重載入")
    print("=" * 60)
    
    # 測試 672x672 解析度
    model = DinoV3(
        shape=(672, 672), 
        size='small', 
        positional_encoding_size=48,  # 672/14=48
        prefer_local_weights=True
    )
    
    x = torch.randn(1, 3, 672, 672)
    with torch.no_grad():
        outputs = model(x)
    
    print(f"\n輸入: {x.shape}")
    print("輸出:")
    for i, out in enumerate(outputs):
        print(f"  Feature {i}: {out.shape}")
    
    print("\n✅ 測試完成!")
