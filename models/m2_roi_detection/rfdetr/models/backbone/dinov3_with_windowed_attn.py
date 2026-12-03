# ------------------------------------------------------------------------
# RF-DETR with DINOv3 Backbone
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# DINOv3 Implementation with RoPE (Rotary Position Embedding)
# Key Innovation: RoPE replaces learned absolute position embeddings
# Reference: DINOv3 Paper (Meta AI, 2025)
# ------------------------------------------------------------------------

import collections.abc
import math
from typing import Dict, List, Optional, Set, Tuple, Union

import torch
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
import torch.nn.functional as F

from transformers.activations import ACT2FN
from transformers.modeling_outputs import BackboneOutput, BaseModelOutput, BaseModelOutputWithPooling, ImageClassifierOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer
from transformers.utils import (
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    logging,
    replace_return_docstrings,
    torch_int,
)
from transformers.utils.backbone_utils import BackboneMixin

from transformers.configuration_utils import PretrainedConfig
from transformers.utils.backbone_utils import BackboneConfigMixin, get_aligned_output_features_output_indices


logger = logging.get_logger(__name__)

# Base docstring
_CHECKPOINT_FOR_DOC = "facebook/dinov3_with_registers-base"
_CONFIG_FOR_DOC = "WindowedDinov3WithRegistersConfig"


# ============================================================================
# RoPE (Rotary Position Embedding) Implementation
# DINOv3 Key Innovation #1: Replace learned absolute PE with RoPE
# Benefits: Better length generalization, relative position awareness
# ============================================================================

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for DINOv3.
    
    RoPE encodes position information directly into Q and K vectors through rotation,
    enabling the model to capture relative positions more effectively than absolute PE.
    
    Mathematical formulation:
    - For position m, apply rotation to each pair of dimensions:
      [q_2i, q_2i+1] = R(m*θ_i) @ [q_2i, q_2i+1]
    - Where θ_i = 10000^(-2i/d) is the frequency for dimension i
    - R(θ) is a 2D rotation matrix
    
    For 2D images, we use separate frequencies for height and width dimensions.
    """
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Compute inverse frequencies: θ_i = base^(-2i/d)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # Cache for sin/cos values
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None
        
    def _update_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """Update cached sin/cos values if sequence length changed."""
        if seq_len > self._seq_len_cached:
            self._seq_len_cached = seq_len
            t = torch.arange(seq_len, device=device, dtype=dtype)
            freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=dtype))
            # Shape: [seq_len, dim/2] -> [seq_len, dim] by concatenating
            emb = torch.cat([freqs, freqs], dim=-1)
            self._cos_cached = emb.cos()
            self._sin_cached = emb.sin()
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding to query and key tensors.
        
        Args:
            q: Query tensor of shape [batch, heads, seq_len, head_dim]
            k: Key tensor of shape [batch, heads, seq_len, head_dim]
            seq_len: Sequence length
            
        Returns:
            Tuple of rotated (q, k) tensors
        """
        self._update_cos_sin_cache(seq_len, q.device, q.dtype)
        
        cos = self._cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim]
        sin = self._sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        
        q_rotated = self._apply_rotary_emb(q, cos, sin)
        k_rotated = self._apply_rotary_emb(k, cos, sin)
        
        return q_rotated, k_rotated
    
    def _apply_rotary_emb(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary embedding to a single tensor."""
        # Avoid "Inference tensors cannot be saved for backward" error
        if cos.is_inference():
            cos = cos.clone()
        if sin.is_inference():
            sin = sin.clone()

        # Split into pairs and rotate
        x1, x2 = x[..., ::2], x[..., 1::2]
        
        # Apply rotation: [x1, x2] @ [[cos, -sin], [sin, cos]]
        # Equivalent to: x1_new = x1*cos - x2*sin, x2_new = x1*sin + x2*cos
        cos = cos[..., ::2]
        sin = sin[..., ::2]
        
        x_rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1).flatten(-2)
        
        return x_rotated


class RotaryPositionEmbedding2D(nn.Module):
    """
    2D Rotary Position Embedding for Vision Transformers.
    
    Extends RoPE to 2D by applying separate rotations for height and width dimensions.
    This is crucial for maintaining spatial structure in image patches.
    
    DINOv3 Innovation: Uses 2D RoPE to better capture spatial relationships
    between image patches compared to 1D absolute positional embeddings.
    """
    
    def __init__(self, dim: int, max_height: int = 64, max_width: int = 64, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_height = max_height
        self.max_width = max_width
        
        # Split dimension for height and width
        half_dim = dim // 2
        
        # Inverse frequencies for height and width
        inv_freq_h = 1.0 / (base ** (torch.arange(0, half_dim, 2).float() / half_dim))
        inv_freq_w = 1.0 / (base ** (torch.arange(0, half_dim, 2).float() / half_dim))
        
        self.register_buffer("inv_freq_h", inv_freq_h, persistent=False)
        self.register_buffer("inv_freq_w", inv_freq_w, persistent=False)
        
        # Cache
        self._cache_built = False
        self._cos_cached = None
        self._sin_cached = None
        self._cached_h = 0
        self._cached_w = 0
        
    def _build_cache(self, height: int, width: int, device: torch.device, dtype: torch.dtype):
        """Build position encoding cache for given dimensions."""
        if self._cache_built and height == self._cached_h and width == self._cached_w:
            return
            
        self._cached_h = height
        self._cached_w = width
        
        # Create position indices
        pos_h = torch.arange(height, device=device, dtype=dtype)
        pos_w = torch.arange(width, device=device, dtype=dtype)
        
        # Compute frequencies
        freqs_h = torch.outer(pos_h, self.inv_freq_h.to(device=device, dtype=dtype))
        freqs_w = torch.outer(pos_w, self.inv_freq_w.to(device=device, dtype=dtype))
        
        # Create 2D grid of frequencies
        # Shape: [height, width, dim/4] for each
        freqs_h = freqs_h.unsqueeze(1).expand(-1, width, -1)  # [H, W, dim/4]
        freqs_w = freqs_w.unsqueeze(0).expand(height, -1, -1)  # [H, W, dim/4]
        
        # Combine and flatten to [H*W, dim/2]
        freqs = torch.cat([freqs_h, freqs_w], dim=-1).reshape(height * width, -1)
        
        # Double for full dimension
        freqs = torch.cat([freqs, freqs], dim=-1)
        
        self._cos_cached = freqs.cos()
        self._sin_cached = freqs.sin()
        self._cache_built = True
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, height: int, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply 2D rotary position embedding.
        
        Args:
            q: Query tensor [batch, heads, seq_len, head_dim]
            k: Key tensor [batch, heads, seq_len, head_dim]  
            height: Number of patches in height
            width: Number of patches in width
            
        Returns:
            Tuple of rotated (q, k) tensors
        """
        self._build_cache(height, width, q.device, q.dtype)
        
        seq_len = height * width
        cos = self._cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self._sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        
        # Handle CLS token and register tokens (they don't get position encoding)
        # Only apply RoPE to patch tokens
        q_cls = q[:, :, :1, :]  # CLS token
        k_cls = k[:, :, :1, :]
        
        q_patches = q[:, :, 1:, :]
        k_patches = k[:, :, 1:, :]
        
        # Apply rotation to patches only
        q_patches_rotated = self._apply_rotary_emb(q_patches, cos, sin)
        k_patches_rotated = self._apply_rotary_emb(k_patches, cos, sin)
        
        # Concatenate back
        q_rotated = torch.cat([q_cls, q_patches_rotated], dim=2)
        k_rotated = torch.cat([k_cls, k_patches_rotated], dim=2)
        
        return q_rotated, k_rotated
    
    def _apply_rotary_emb(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary embedding."""
        # Avoid "Inference tensors cannot be saved for backward" error
        if cos.is_inference():
            cos = cos.clone()
        if sin.is_inference():
            sin = sin.clone()

        x1, x2 = x[..., ::2], x[..., 1::2]
        cos = cos[..., ::2]
        sin = sin[..., ::2]
        
        x_rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1).flatten(-2)
        
        return x_rotated


# ============================================================================
# DINOv3 Configuration
# ============================================================================

class WindowedDinov3WithRegistersConfig(BackboneConfigMixin, PretrainedConfig):
    r"""
    Configuration for DINOv3 with Registers and RoPE.
    
    DINOv3 Key Innovations:
    1. RoPE (Rotary Position Embedding) - replaces learned absolute PE
    2. Storage Tokens (similar to Register Tokens) - for artifact reduction
    3. Gram Anchoring Regularization (training only) - prevents feature collapse
    4. Trained on 1.7B images (vs 142M for DINOv2)
    """

    model_type = "dinov3_with_registers"

    def __init__(
        self,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        mlp_ratio=4,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        initializer_range=0.02,
        layer_norm_eps=1e-6,
        image_size=224,
        patch_size=16,
        num_channels=3,
        qkv_bias=True,
        layerscale_value=1.0,
        drop_path_rate=0.0,
        use_swiglu_ffn=False,
        num_register_tokens=4,  # Called "storage_tokens" in DINOv3 paper
        out_features=None,
        out_indices=None,
        apply_layernorm=True,
        reshape_hidden_states=True,
        num_windows=1,
        window_block_indexes=None,
        gradient_checkpointing=False,
        # DINOv3 specific
        use_rope=True,  # Enable RoPE by default for DINOv3
        rope_base=10000.0,
        use_2d_rope=True,  # Use 2D RoPE for better spatial awareness
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.mlp_ratio = mlp_ratio
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.qkv_bias = qkv_bias
        self.layerscale_value = layerscale_value
        self.drop_path_rate = drop_path_rate
        self.use_swiglu_ffn = use_swiglu_ffn
        self.num_register_tokens = num_register_tokens  # Storage tokens in DINOv3
        self.stage_names = ["stem"] + [f"stage{idx}" for idx in range(1, num_hidden_layers + 1)]
        self._out_features, self._out_indices = get_aligned_output_features_output_indices(
            out_features=out_features, out_indices=out_indices, stage_names=self.stage_names
        )
        self.apply_layernorm = apply_layernorm
        self.reshape_hidden_states = reshape_hidden_states
        self.num_windows = num_windows
        self.window_block_indexes = list(range(num_hidden_layers)) if window_block_indexes is None else window_block_indexes
        self.gradient_checkpointing = gradient_checkpointing
        
        # DINOv3 specific
        self.use_rope = use_rope
        self.rope_base = rope_base
        self.use_2d_rope = use_2d_rope


# ============================================================================
# DINOv3 Patch Embeddings
# ============================================================================

class Dinov3WithRegistersPatchEmbeddings(nn.Module):
    """
    Patch Embedding layer for DINOv3.
    
    Converts image into patch tokens:
    Input: [B, 3, H, W] -> Output: [B, num_patches, hidden_size]
    
    For 1024x768 image with patch_size=14:
    - num_patches = (1024/14) * (768/14) = 73 * 54 = 3942 patches
    """

    def __init__(self, config):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_channels, hidden_size = config.num_channels, config.hidden_size

        image_size = image_size if isinstance(image_size, collections.abc.Iterable) else (image_size, image_size)
        patch_size = patch_size if isinstance(patch_size, collections.abc.Iterable) else (patch_size, patch_size)
        num_patches = (image_size[1] // patch_size[1]) * (image_size[0] // patch_size[0])
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_patches = num_patches

        # Conv2D projection: [B, 3, H, W] -> [B, hidden_size, H/patch, W/patch]
        self.projection = nn.Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        num_channels = pixel_values.shape[1]
        if num_channels != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} channels but got {num_channels}."
            )
        # [B, 3, H, W] -> [B, hidden_size, H/p, W/p] -> [B, num_patches, hidden_size]
        embeddings = self.projection(pixel_values).clone().flatten(2).transpose(1, 2)
        return embeddings


# ============================================================================
# DINOv3 Embeddings (with optional RoPE preparation)
# ============================================================================

class WindowedDinov3WithRegistersEmbeddings(nn.Module):
    """
    DINOv3 Embeddings layer.
    
    Key difference from DINOv2:
    - DINOv2: Uses learned absolute position embeddings
    - DINOv3: Uses RoPE (applied in attention layer, not here)
    
    This layer prepares:
    - CLS token
    - Patch embeddings
    - Storage tokens (register tokens)
    - Fallback position embeddings (for compatibility)
    """

    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.mask_token = nn.Parameter(torch.zeros(1, config.hidden_size))
        
        # Storage tokens (called register_tokens for compatibility)
        self.register_tokens = nn.Parameter(
            torch.zeros(1, config.num_register_tokens, config.hidden_size)
        ) if config.num_register_tokens > 0 else None
        
        self.patch_embeddings = Dinov3WithRegistersPatchEmbeddings(config)
        num_patches = self.patch_embeddings.num_patches
        
        # Fallback position embeddings (used only if RoPE is disabled)
        # DINOv3 primarily uses RoPE, but we keep this for compatibility
        if not config.use_rope:
            self.position_embeddings = nn.Parameter(torch.randn(1, num_patches + 1, config.hidden_size))
        else:
            self.position_embeddings = None
            
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.patch_size = config.patch_size
        self.config = config

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Interpolate position encodings for different resolutions (fallback mode only)."""
        if self.position_embeddings is None:
            return torch.zeros_like(embeddings[:, :1, :]).expand_as(embeddings)
            
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1

        if not torch.jit.is_tracing() and num_patches == num_positions and height == width:
            return self.position_embeddings

        class_pos_embed = self.position_embeddings[:, 0]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]

        height = height // self.config.patch_size
        width = width // self.config.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_positions, sqrt_num_positions, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        target_dtype = patch_pos_embed.dtype
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.to(dtype=torch.float32),
            size=(torch_int(height), torch_int(width)),
            mode="bicubic",
            align_corners=False,
            antialias=False,  # ONNX 不支援 antialias=True 的 bicubic
        ).to(dtype=target_dtype)

        if not torch.jit.is_tracing():
            if int(height) != patch_pos_embed.shape[-2] or int(width) != patch_pos_embed.shape[-1]:
                raise ValueError("Width or height does not match with the interpolated position embeddings")

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    def forward(self, pixel_values: torch.Tensor, bool_masked_pos: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, int, int]:
        """
        Forward pass.
        
        Returns:
            embeddings: Token embeddings [B, seq_len, hidden_size]
            num_h_patches: Number of patches in height dimension
            num_w_patches: Number of patches in width dimension
        """
        batch_size, _, height, width = pixel_values.shape
        target_dtype = self.patch_embeddings.projection.weight.dtype
        embeddings = self.patch_embeddings(pixel_values.to(dtype=target_dtype).clone())
        
        # Calculate patch dimensions for RoPE
        num_h_patches = height // self.config.patch_size
        num_w_patches = width // self.config.patch_size

        if bool_masked_pos is not None:
            embeddings = torch.where(
                bool_masked_pos.unsqueeze(-1), self.mask_token.to(embeddings.dtype).unsqueeze(0), embeddings
            )

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        # Add position embeddings only if NOT using RoPE
        if not self.config.use_rope and self.position_embeddings is not None:
            embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)

        # Handle windowed attention
        if self.config.num_windows > 1:
            cls_token_embed = embeddings[:, :1]
            pixel_tokens = embeddings[:, 1:]
            pixel_tokens = pixel_tokens.view(batch_size, num_h_patches, num_w_patches, -1)
            
            num_w_patches_per_window = num_w_patches // self.config.num_windows
            num_h_patches_per_window = num_h_patches // self.config.num_windows
            num_windows = self.config.num_windows
            
            windowed_pixel_tokens = pixel_tokens.view(
                batch_size, num_windows, num_h_patches_per_window, 
                num_windows, num_h_patches_per_window, -1
            )
            windowed_pixel_tokens = windowed_pixel_tokens.permute(0, 1, 3, 2, 4, 5)
            windowed_pixel_tokens = windowed_pixel_tokens.reshape(
                batch_size * num_windows ** 2, 
                num_h_patches_per_window * num_w_patches_per_window, -1
            )
            windowed_cls_token = cls_token_embed.repeat(num_windows ** 2, 1, 1)
            embeddings = torch.cat((windowed_cls_token, windowed_pixel_tokens), dim=1)

        # Add storage/register tokens
        if self.config.num_register_tokens > 0:
            embeddings = torch.cat(
                (embeddings[:, :1], self.register_tokens.expand(embeddings.shape[0], -1, -1), embeddings[:, 1:]), 
                dim=1
            )

        embeddings = self.dropout(embeddings)

        return embeddings, num_h_patches, num_w_patches


# ============================================================================
# DINOv3 Self-Attention with RoPE
# Key Innovation: Rotary Position Embedding integrated into attention
# ============================================================================

class Dinov3WithRegistersSelfAttention(nn.Module):
    """
    DINOv3 Self-Attention with optional RoPE.
    
    Key difference from DINOv2:
    - DINOv2: Standard attention with absolute position embeddings added to input
    - DINOv3: RoPE applied to Q and K vectors directly
    
    Attention computation:
    1. Compute Q, K, V from input
    2. If RoPE enabled: Apply rotary embedding to Q and K
    3. Compute attention: softmax(Q @ K^T / sqrt(d)) @ V
    """
    
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError(
                f"The hidden size {config.hidden_size,} is not a multiple of the number of attention "
                f"heads {config.num_attention_heads}."
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)
        self.key = nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)
        self.value = nn.Linear(config.hidden_size, self.all_head_size, bias=config.qkv_bias)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        
        # RoPE for DINOv3
        self.use_rope = config.use_rope
        if self.use_rope:
            if config.use_2d_rope:
                max_patches = (config.image_size // config.patch_size) * 2  # Allow 2x for flexibility
                self.rope = RotaryPositionEmbedding2D(
                    dim=self.attention_head_size,
                    max_height=max_patches,
                    max_width=max_patches,
                    base=config.rope_base
                )
            else:
                self.rope = RotaryPositionEmbedding(
                    dim=self.attention_head_size,
                    max_seq_len=config.image_size * config.image_size // (config.patch_size ** 2) + 100,
                    base=config.rope_base
                )
        else:
            self.rope = None
            
        self.config = config

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_x_shape)
        return x.permute(0, 2, 1, 3)

    def _get_windowed_rope(self, num_h_patches, num_w_patches, device, dtype, batch_size):
        """
        Helper to get RoPE embeddings correctly handled for Windowed Attention.
        It generates global RoPE grid and then slices/permutes it to match windowed tokens.
        """
        # 1. Build Global Cache
        self.rope._build_cache(num_h_patches, num_w_patches, device, dtype)
        
        # 2. Extract global cos/sin [1, 1, H*W, D] -> [H, W, D]
        # Note: _cos_cached is [H*W, D] (or doubled). self.rope._cos_cached
        # The 2D rope cache implementation stores flattened [H*W, D].
        
        # Access cached buffers directly
        cos_global = self.rope._cos_cached[:num_h_patches * num_w_patches] # [H*W, D]
        sin_global = self.rope._sin_cached[:num_h_patches * num_w_patches] # [H*W, D]
        
        dim = cos_global.shape[-1]
        
        # Reshape to [H, W, D]
        cos_2d = cos_global.view(num_h_patches, num_w_patches, dim)
        sin_2d = sin_global.view(num_h_patches, num_w_patches, dim)
        
        # 3. Windowize
        num_windows = self.config.num_windows
        h_win = num_h_patches // num_windows
        w_win = num_w_patches // num_windows
        
        # [NumWin, H_win, NumWin, W_win, D]
        cos_win = cos_2d.view(num_windows, h_win, num_windows, w_win, dim)
        sin_win = sin_2d.view(num_windows, h_win, num_windows, w_win, dim)
        
        # Permute to [NumWin, NumWin, H_win, W_win, D]
        cos_win = cos_win.permute(0, 2, 1, 3, 4).reshape(num_windows * num_windows, h_win * w_win, dim)
        sin_win = sin_win.permute(0, 2, 1, 3, 4).reshape(num_windows * num_windows, h_win * w_win, dim)
        
        # 4. Prepare for broadcasting [Win^2, 1, SeqLen, D]
        cos_win = cos_win.unsqueeze(1)
        sin_win = sin_win.unsqueeze(1)
        
        # 5. Repeat for Batch size
        # Input 'batch_size' here is the ORIGINAL batch size (before windowing), 
        # or we need to derive it.
        # Callers passed 'hidden_states' which is [B_total, ...]. B_total = B_orig * Win^2.
        # Use simple repeat calculation:
        # We need cos to be [B_total, 1, Seq, D].
        # Since B_total is multiple of Win^2, we repeat (B_total // Win^2).
        
        b_total = batch_size # batch_size passed in is essentially hidden_states.shape[0]
        num_repeats = b_total // (num_windows ** 2)
        
        cos_final = cos_win.repeat(num_repeats, 1, 1, 1) # [B_total, 1, Seq, D]
        sin_final = sin_win.repeat(num_repeats, 1, 1, 1) # [B_total, 1, Seq, D]
        
        return cos_final, sin_final

    def forward(
        self, 
        hidden_states: torch.Tensor, 
        head_mask: Optional[torch.Tensor] = None, 
        output_attentions: bool = False,
        num_h_patches: int = 0,
        num_w_patches: int = 0,
        is_windowed: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor]]:
        """
        Forward pass with optional RoPE.
        """
        mixed_query_layer = self.query(hidden_states)

        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        query_layer = self.transpose_for_scores(mixed_query_layer)

        # Apply RoPE to Q and K (DINOv3 Innovation)
        if self.use_rope and self.rope is not None:
            if isinstance(self.rope, RotaryPositionEmbedding2D) and num_h_patches > 0 and num_w_patches > 0:
                # Handle register tokens: they are at positions [1:num_reg+1]
                num_reg = self.config.num_register_tokens
                
                # Split: CLS [0], Register [1:1+num_reg], Patches [1+num_reg:]
                q_cls = query_layer[:, :, :1, :]
                k_cls = key_layer[:, :, :1, :]
                
                if num_reg > 0:
                    q_reg = query_layer[:, :, 1:1+num_reg, :]
                    k_reg = key_layer[:, :, 1:1+num_reg, :]
                    q_patches = query_layer[:, :, 1+num_reg:, :]
                    k_patches = key_layer[:, :, 1+num_reg:, :]
                else:
                    q_reg = None
                    k_reg = None
                    q_patches = query_layer[:, :, 1:, :]
                    k_patches = key_layer[:, :, 1:, :]
                
                # Check for Windowed Attention
                if self.config.num_windows > 1 and is_windowed:
                    cos, sin = self._get_windowed_rope(
                        num_h_patches, num_w_patches, q_patches.device, q_patches.dtype, q_patches.shape[0]
                    )
                else:
                    # Original logic for non-windowed
                    self.rope._build_cache(num_h_patches, num_w_patches, q_patches.device, q_patches.dtype)
                    cos = self.rope._cos_cached[:num_h_patches * num_w_patches].unsqueeze(0).unsqueeze(0)
                    sin = self.rope._sin_cached[:num_h_patches * num_w_patches].unsqueeze(0).unsqueeze(0)
                
                q_patches = self.rope._apply_rotary_emb(q_patches, cos, sin)
                k_patches = self.rope._apply_rotary_emb(k_patches, cos, sin)
                
                # Reassemble
                if num_reg > 0:
                    query_layer = torch.cat([q_cls, q_reg, q_patches], dim=2)
                    key_layer = torch.cat([k_cls, k_reg, k_patches], dim=2)
                else:
                    query_layer = torch.cat([q_cls, q_patches], dim=2)
                    key_layer = torch.cat([k_cls, k_patches], dim=2)
            else:
                # 1D RoPE fallback
                seq_len = hidden_states.shape[1]
                query_layer, key_layer = self.rope(query_layer, key_layer, seq_len)

        # Standard attention computation
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        return outputs


class Dinov3WithRegistersSdpaSelfAttention(Dinov3WithRegistersSelfAttention):
    """SDPA-optimized version of DINOv3 attention with RoPE."""
    
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__(config)
        self.attention_probs_dropout_prob = config.attention_probs_dropout_prob

    def forward(
        self, 
        hidden_states: torch.Tensor, 
        head_mask: Optional[torch.Tensor] = None, 
        output_attentions: bool = False,
        num_h_patches: int = 0,
        num_w_patches: int = 0,
        is_windowed: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor]]:
        if output_attentions:
            logger.warning_once(
                "SDPA does not support output_attentions=True. Falling back to manual attention."
            )
            return super().forward(
                hidden_states=hidden_states, 
                head_mask=head_mask, 
                output_attentions=output_attentions,
                num_h_patches=num_h_patches,
                num_w_patches=num_w_patches,
                is_windowed=is_windowed
            )

        mixed_query_layer = self.query(hidden_states)

        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        query_layer = self.transpose_for_scores(mixed_query_layer)

        # Apply RoPE (same as parent class)
        if self.use_rope and self.rope is not None:
            if isinstance(self.rope, RotaryPositionEmbedding2D) and num_h_patches > 0 and num_w_patches > 0:
                num_reg = self.config.num_register_tokens
                q_cls = query_layer[:, :, :1, :]
                k_cls = key_layer[:, :, :1, :]
                
                if num_reg > 0:
                    q_reg = query_layer[:, :, 1:1+num_reg, :]
                    k_reg = key_layer[:, :, 1:1+num_reg, :]
                    q_patches = query_layer[:, :, 1+num_reg:, :]
                    k_patches = key_layer[:, :, 1+num_reg:, :]
                else:
                    q_reg = None
                    k_reg = None
                    q_patches = query_layer[:, :, 1:, :]
                    k_patches = key_layer[:, :, 1:, :]
                
                # Check for Windowed Attention
                if self.config.num_windows > 1 and is_windowed:
                    cos, sin = self._get_windowed_rope(
                        num_h_patches, num_w_patches, q_patches.device, q_patches.dtype, q_patches.shape[0]
                    )
                else:
                    self.rope._build_cache(num_h_patches, num_w_patches, q_patches.device, q_patches.dtype)
                    cos = self.rope._cos_cached[:num_h_patches * num_w_patches].unsqueeze(0).unsqueeze(0)
                    sin = self.rope._sin_cached[:num_h_patches * num_w_patches].unsqueeze(0).unsqueeze(0)
                
                q_patches = self.rope._apply_rotary_emb(q_patches, cos, sin)
                k_patches = self.rope._apply_rotary_emb(k_patches, cos, sin)
                
                if num_reg > 0:
                    query_layer = torch.cat([q_cls, q_reg, q_patches], dim=2)
                    key_layer = torch.cat([k_cls, k_reg, k_patches], dim=2)
                else:
                    query_layer = torch.cat([q_cls, q_patches], dim=2)
                    key_layer = torch.cat([k_cls, k_patches], dim=2)
            else:
                seq_len = hidden_states.shape[1]
                query_layer, key_layer = self.rope(query_layer, key_layer, seq_len)

        # Use SDPA for efficient attention
        context_layer = torch.nn.functional.scaled_dot_product_attention(
            query_layer,
            key_layer,
            value_layer,
            head_mask,
            self.attention_probs_dropout_prob if self.training else 0.0,
            is_causal=False,
            scale=None,
        )


        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        return context_layer, None


# ============================================================================
# DINOv3 Layers and Blocks
# ============================================================================

class Dinov3WithRegistersSelfOutput(nn.Module):
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class Dinov3WithRegistersAttention(nn.Module):
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()
        self.attention = Dinov3WithRegistersSelfAttention(config)
        self.output = Dinov3WithRegistersSelfOutput(config)
        self.pruned_heads = set()

    def prune_heads(self, heads: Set[int]) -> None:
        if len(heads) == 0:
            return
        heads, index = find_pruneable_heads_and_indices(
            heads, self.attention.num_attention_heads, self.attention.attention_head_size, self.pruned_heads
        )
        self.attention.query = prune_linear_layer(self.attention.query, index)
        self.attention.key = prune_linear_layer(self.attention.key, index)
        self.attention.value = prune_linear_layer(self.attention.value, index)
        self.output.dense = prune_linear_layer(self.output.dense, index, dim=1)
        self.attention.num_attention_heads = self.attention.num_attention_heads - len(heads)
        self.attention.all_head_size = self.attention.attention_head_size * self.attention.num_attention_heads
        self.pruned_heads = self.pruned_heads.union(heads)

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        num_h_patches: int = 0,
        num_w_patches: int = 0,
        is_windowed: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor]]:
        self_outputs = self.attention(
            hidden_states, head_mask, output_attentions, 
            num_h_patches=num_h_patches, num_w_patches=num_w_patches,
            is_windowed=is_windowed
        )
        attention_output = self.output(self_outputs[0], hidden_states)
        outputs = (attention_output,) + self_outputs[1:]
        return outputs


class Dinov3WithRegistersSdpaAttention(Dinov3WithRegistersAttention):
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__(config)
        self.attention = Dinov3WithRegistersSdpaSelfAttention(config)


class Dinov3WithRegistersLayerScale(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(config.layerscale_value * torch.ones(config.hidden_size))

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return hidden_state * self.lambda1


def drop_path(input: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return input
    keep_prob = 1 - drop_prob
    shape = (input.shape[0],) + (1,) * (input.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=input.dtype, device=input.device)
    random_tensor.floor_()
    output = input.div(keep_prob) * random_tensor
    return output


class Dinov3WithRegistersDropPath(nn.Module):
    def __init__(self, drop_prob: Optional[float] = None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return drop_path(hidden_states, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return "p={}".format(self.drop_prob)


class Dinov3WithRegistersMLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        in_features = out_features = config.hidden_size
        hidden_features = int(config.hidden_size * config.mlp_ratio)
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        if isinstance(config.hidden_act, str):
            self.activation = ACT2FN[config.hidden_act]
        else:
            self.activation = config.hidden_act
        self.fc2 = nn.Linear(hidden_features, out_features, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.fc1(hidden_state)
        hidden_state = self.activation(hidden_state)
        hidden_state = self.fc2(hidden_state)
        return hidden_state


class Dinov3WithRegistersSwiGLUFFN(nn.Module):
    """SwiGLU FFN - alternative to standard MLP."""
    def __init__(self, config) -> None:
        super().__init__()
        in_features = out_features = config.hidden_size
        hidden_features = int(config.hidden_size * config.mlp_ratio)
        hidden_features = (int(hidden_features * 2 / 3) + 7) // 8 * 8

        self.weights_in = nn.Linear(in_features, 2 * hidden_features, bias=True)
        self.weights_out = nn.Linear(hidden_features, out_features, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.weights_in(hidden_state)
        x1, x2 = hidden_state.chunk(2, dim=-1)
        hidden = nn.functional.silu(x1) * x2
        return self.weights_out(hidden)


DINOV3_WITH_REGISTERS_ATTENTION_CLASSES = {
    "eager": Dinov3WithRegistersAttention,
    "sdpa": Dinov3WithRegistersSdpaAttention,
}


class WindowedDinov3WithRegistersLayer(nn.Module):
    """Single Transformer block for DINOv3."""

    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()
        self.num_windows = config.num_windows
        self.num_register_tokens = config.num_register_tokens
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = DINOV3_WITH_REGISTERS_ATTENTION_CLASSES[config._attn_implementation](config)
        self.layer_scale1 = Dinov3WithRegistersLayerScale(config)
        self.drop_path = (
            Dinov3WithRegistersDropPath(config.drop_path_rate) if config.drop_path_rate > 0.0 else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        if config.use_swiglu_ffn:
            self.mlp = Dinov3WithRegistersSwiGLUFFN(config)
        else:
            self.mlp = Dinov3WithRegistersMLP(config)
        self.layer_scale2 = Dinov3WithRegistersLayerScale(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        run_full_attention: bool = False,
        num_h_patches: int = 0,
        num_w_patches: int = 0,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor]]:
        assert head_mask is None, "head_mask is not supported for windowed attention"
        assert not output_attentions, "output_attentions is not supported for windowed attention"
        
        shortcut = hidden_states
        
        # Handle Full Attention (De-windowing)
        if run_full_attention:
            # hidden_states: [B*Win^2, SeqLen_win, C]
            # SeqLen_win = 1 (CLS) + NumReg + H_win*W_win
            B_win, SeqLen_win, C = hidden_states.shape
            num_windows = self.num_windows
            num_windows_squared = num_windows ** 2
            B = B_win // num_windows_squared
            
            num_tokens = 1 + self.num_register_tokens
            
            # Split tokens and patches
            tokens = hidden_states[:, :num_tokens, :] # [B*Win^2, NumTokens, C]
            patches = hidden_states[:, num_tokens:, :] # [B*Win^2, Patches_win, C]
            
            # Un-window patches
            # 1. View as [B, WinH, WinW, H_win, W_win, C]
            # Assumes num_windows is for both dims (e.g. 2x2)
            # We need H_win and W_win.
            Patches_win = patches.shape[1]
            # Assuming square patches per window roughly, or we can deduce if we knew H/W.
            # But we don't know global H/W easily here without passing it?
            # Wait, num_h_patches and num_w_patches are GLOBAL.
            
            H_global = num_h_patches
            W_global = num_w_patches
            H_win = H_global // num_windows
            W_win = W_global // num_windows
            
            patches = patches.view(B, num_windows, num_windows, H_win, W_win, C)
            # 2. Permute to Global Grid [B, WinH, H_win, WinW, W_win, C] -> fail
            # Correct: [B, WinH, WinW, H_win, W_win, C] -> [B, WinH, H_win, WinW, W_win, C]
            patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(B, H_global * W_global, C)
            
            # Reduce tokens (take first window's tokens since they are duplicated)
            # tokens: [B, Win^2, NumTokens, C]
            tokens = tokens.view(B, num_windows_squared, num_tokens, C)
            tokens = tokens[:, 0, :, :] # [B, NumTokens, C]
            
            # Concatenate
            hidden_states = torch.cat([tokens, patches], dim=1)

        self_attention_outputs = self.attention(
            self.norm1(hidden_states),
            head_mask,
            output_attentions=output_attentions,
            num_h_patches=num_h_patches,
            num_w_patches=num_w_patches,
            is_windowed=not run_full_attention
        )
        attention_output = self_attention_outputs[0]

        # Re-windowing
        if run_full_attention:
            # attention_output: [B, GlobalSeqLen, C]
            num_tokens = 1 + self.num_register_tokens
            tokens = attention_output[:, :num_tokens, :]
            patches = attention_output[:, num_tokens:, :]
            
            B, GlobalPatches, C = patches.shape
            H_global = num_h_patches
            W_global = num_w_patches
            num_windows = self.num_windows
            H_win = H_global // num_windows
            W_win = W_global // num_windows
            
            # Re-window patches
            # [B, H*W, C] -> [B, WinH, H_win, WinW, W_win, C]
            patches = patches.view(B, num_windows, H_win, num_windows, W_win, C)
            # Permute to [B, WinH, WinW, H_win, W_win, C]
            patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows**2, H_win * W_win, C)
            
            # Duplicate tokens
            tokens = tokens.unsqueeze(1).expand(-1, num_windows**2, -1, -1).reshape(B * num_windows**2, num_tokens, C)
            
            attention_output = torch.cat([tokens, patches], dim=1)

        attention_output = self.layer_scale1(attention_output)
        outputs = self_attention_outputs[1:]

        hidden_states = self.drop_path(attention_output) + shortcut
        layer_output = self.norm2(hidden_states)
        layer_output = self.mlp(layer_output)
        layer_output = self.layer_scale2(layer_output)
        layer_output = self.drop_path(layer_output) + hidden_states

        outputs = (layer_output,) + outputs
        return outputs


class WindowedDinov3WithRegistersEncoder(nn.Module):
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__()
        self.config = config
        self.layer = nn.ModuleList([WindowedDinov3WithRegistersLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        num_h_patches: int = 0,
        num_w_patches: int = 0,
    ) -> Union[tuple, BaseModelOutput]:
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            
            if i > int(self.config.out_features[-1][5:]):
                break
            
            run_full_attention = i not in self.config.window_block_indexes
            layer_head_mask = head_mask[i] if head_mask is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer_module.__call__,
                    hidden_states,
                    layer_head_mask,
                    output_attentions,
                    run_full_attention,
                    num_h_patches,
                    num_w_patches,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states, layer_head_mask, output_attentions, run_full_attention,
                    num_h_patches=num_h_patches, num_w_patches=num_w_patches
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, all_hidden_states, all_self_attentions] if v is not None)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


# ============================================================================
# DINOv3 Pre-trained Model Base
# ============================================================================

class WindowedDinov3WithRegistersPreTrainedModel(PreTrainedModel):
    config_class = WindowedDinov3WithRegistersConfig
    base_model_prefix = "dinov3_with_registers"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dinov3WithRegistersSwiGLUFFN"]
    _supports_sdpa = True

    def _init_weights(self, module: Union[nn.Linear, nn.Conv2d, nn.LayerNorm]) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data = nn.init.trunc_normal_(
                module.weight.data.to(torch.float32), mean=0.0, std=self.config.initializer_range
            ).to(module.weight.dtype)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, WindowedDinov3WithRegistersEmbeddings):
            if module.position_embeddings is not None:
                module.position_embeddings.data = nn.init.trunc_normal_(
                    module.position_embeddings.data.to(torch.float32),
                    mean=0.0,
                    std=self.config.initializer_range,
                ).to(module.position_embeddings.dtype)
            module.cls_token.data = nn.init.trunc_normal_(
                module.cls_token.data.to(torch.float32),
                mean=0.0,
                std=self.config.initializer_range,
            ).to(module.cls_token.dtype)


# ============================================================================
# DINOv3 Backbone for Object Detection (RF-DETR integration)
# ============================================================================

DINOV3_WITH_REGISTERS_START_DOCSTRING = r"""
    DINOv3 Vision Transformer with RoPE and Storage Tokens.
    
    Key innovations over DINOv2:
    1. RoPE (Rotary Position Embedding) for better spatial awareness
    2. Storage Tokens for artifact reduction
    3. Trained on 1.7B images (12x more than DINOv2)
    4. Gram Anchoring regularization during training
"""

DINOV3_WITH_REGISTERS_INPUTS_DOCSTRING = r"""
    Args:
        pixel_values: Input images [B, 3, H, W]
        output_hidden_states: Whether to return all hidden states
        output_attentions: Whether to return attention weights
        return_dict: Whether to return a ModelOutput
"""


@add_start_docstrings(
    "DINOv3 backbone for object detection frameworks like RF-DETR.",
    DINOV3_WITH_REGISTERS_START_DOCSTRING,
)
class WindowedDinov3WithRegistersBackbone(WindowedDinov3WithRegistersPreTrainedModel, BackboneMixin):
    def __init__(self, config: WindowedDinov3WithRegistersConfig):
        super().__init__(config)
        super()._init_backbone(config)
        self.num_features = [config.hidden_size for _ in range(config.num_hidden_layers + 1)]
        self.embeddings = WindowedDinov3WithRegistersEmbeddings(config)
        self.encoder = WindowedDinov3WithRegistersEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.num_register_tokens = config.num_register_tokens
        self.post_init()

    def get_input_embeddings(self) -> Dinov3WithRegistersPatchEmbeddings:
        return self.embeddings.patch_embeddings

    @add_start_docstrings_to_model_forward(DINOV3_WITH_REGISTERS_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=BackboneOutput, config_class=_CONFIG_FOR_DOC)
    def forward(
        self,
        pixel_values: torch.Tensor,
        output_hidden_states: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> BackboneOutput:
        """
        Forward pass for DINOv3 backbone.
        
        For 1024x768 input with patch_size=14:
        - Input: [B, 3, 1024, 768]
        - Patches: 73 x 54 = 3942 patches
        - Sequence: [B, 3942 + 1(CLS) + 4(Storage), 384/768/1024]
        - Output feature maps at multiple scales
        
        Returns:
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions

        # Get embeddings and patch dimensions for RoPE
        embedding_output, num_h_patches, num_w_patches = self.embeddings(pixel_values)

        outputs = self.encoder(
            embedding_output, 
            output_hidden_states=True, 
            output_attentions=output_attentions, 
            return_dict=return_dict,
            num_h_patches=num_h_patches,
            num_w_patches=num_w_patches,
        )

        hidden_states = outputs.hidden_states if return_dict else outputs[1]

        feature_maps = ()
        for stage, hidden_state in zip(self.stage_names, hidden_states):
            if stage in self.out_features:
                if self.config.apply_layernorm:
                    hidden_state = self.layernorm(hidden_state)
                if self.config.reshape_hidden_states:
                    hidden_state = hidden_state[:, self.num_register_tokens + 1:]
                    batch_size, _, height, width = pixel_values.shape
                    patch_size = self.config.patch_size

                    num_h_patches = height // patch_size
                    num_w_patches = width // patch_size
                    
                    if self.config.num_windows > 1:
                        num_windows_squared = self.config.num_windows ** 2
                        B, HW, C = hidden_state.shape
                        num_h_patches_per_window = num_h_patches // self.config.num_windows
                        num_w_patches_per_window = num_w_patches // self.config.num_windows
                        hidden_state = hidden_state.reshape(B // num_windows_squared, num_windows_squared * HW, C)
                        hidden_state = hidden_state.view(
                            B // num_windows_squared, self.config.num_windows, self.config.num_windows, 
                            num_h_patches_per_window, num_w_patches_per_window, C
                        )
                        hidden_state = hidden_state.permute(0, 1, 3, 2, 4, 5)

                    hidden_state = hidden_state.reshape(batch_size, num_h_patches, num_w_patches, -1)
                    hidden_state = hidden_state.permute(0, 3, 1, 2).contiguous()
                
                feature_maps += (hidden_state,)

        if not return_dict:
            if output_hidden_states:
                output = (feature_maps,) + outputs[1:]
            else:
                output = (feature_maps,) + outputs[2:]
            return output

        return BackboneOutput(
            feature_maps=feature_maps,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions if output_attentions else None,
        )


# ============================================================================
# DINOv3 Full Model (for pre-training or classification)
# ============================================================================

class WindowedDinov3WithRegistersModel(WindowedDinov3WithRegistersPreTrainedModel):
    def __init__(self, config: WindowedDinov3WithRegistersConfig):
        super().__init__(config)
        self.config = config
        self.embeddings = WindowedDinov3WithRegistersEmbeddings(config)
        self.encoder = WindowedDinov3WithRegistersEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self) -> Dinov3WithRegistersPatchEmbeddings:
        return self.embeddings.patch_embeddings

    def _prune_heads(self, heads_to_prune: Dict[int, List[int]]) -> None:
        for layer, heads in heads_to_prune.items():
            self.encoder.layer[layer].attention.prune_heads(heads)

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        bool_masked_pos: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        embedding_output, num_h_patches, num_w_patches = self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos)

        encoder_outputs = self.encoder(
            embedding_output,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            num_h_patches=num_h_patches,
            num_w_patches=num_w_patches,
        )
        sequence_output = encoder_outputs[0]
        sequence_output = self.layernorm(sequence_output)
        pooled_output = sequence_output[:, 0, :]

        if not return_dict:
            head_outputs = (sequence_output, pooled_output)
            return head_outputs + encoder_outputs[1:]

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class WindowedDinov3WithRegistersForImageClassification(WindowedDinov3WithRegistersPreTrainedModel):
    def __init__(self, config: WindowedDinov3WithRegistersConfig) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.dinov3_with_registers = WindowedDinov3WithRegistersModel(config)
        self.classifier = (
            nn.Linear(config.hidden_size * 2, config.num_labels) if config.num_labels > 0 else nn.Identity()
        )
        self.post_init()

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[tuple, ImageClassifierOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.dinov3_with_registers(
            pixel_values,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = outputs[0]
        cls_token = sequence_output[:, 0]
        patch_tokens = sequence_output[:, 1:]
        linear_input = torch.cat([cls_token, patch_tokens.mean(dim=1)], dim=1)
        logits = self.classifier(linear_input)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return ImageClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "WindowedDinov3WithRegistersConfig",
    "WindowedDinov3WithRegistersPreTrainedModel",
    "WindowedDinov3WithRegistersModel",
    "WindowedDinov3WithRegistersForImageClassification",
    "WindowedDinov3WithRegistersBackbone",
    "RotaryPositionEmbedding",
    "RotaryPositionEmbedding2D",
]
