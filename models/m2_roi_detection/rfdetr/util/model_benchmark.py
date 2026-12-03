#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型基準測試工具 (Model Benchmark Utility)

提供訓練前的模型性能評估：
- 參數量 (Parameters)
- 計算量 (GFLOPs)
- VRAM 使用量
- 推論時間 (Inference Time)

使用範例:
    from rfdetr.util.model_benchmark import ModelBenchmark
    
    benchmark = ModelBenchmark(model, resolution=560, device='cuda')
    results = benchmark.run_full_benchmark()
    benchmark.save_to_file(output_dir)
    benchmark.log_to_wandb()
"""

import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ModelBenchmark:
    """模型基準測試工具類別"""
    
    def __init__(
        self,
        model: nn.Module,
        resolution: int,
        device: str = 'cuda',
        model_type: str = 'unknown',
        encoder: str = 'unknown'
    ):
        """
        初始化基準測試工具
        
        Args:
            model: PyTorch 模型
            resolution: 輸入解析度 (正方形)
            device: 裝置 ('cuda' 或 'cpu')
            model_type: 模型類型 (nano/small/base/medium/large)
            encoder: Encoder 名稱
        """
        self.model = model
        self.original_resolution = resolution
        self.device = device
        self.model_type = model_type.lower() if model_type else 'unknown'
        self.encoder = encoder if encoder else 'unknown'
        self.results: Dict[str, Any] = {}
        
        # 判斷是否為 DINOv3
        encoder_lower = self.encoder.lower() if self.encoder else ''
        self.is_dinov3 = 'dinov3' in encoder_lower
        
        # 優先從模型配置獲取 patch_size 和 num_windows
        if hasattr(model, 'model_config'):
            self.patch_size = getattr(model.model_config, 'patch_size', 14)
            self.num_windows = getattr(model.model_config, 'num_windows', 4)
            self.block_size = self.patch_size * self.num_windows
        else:
            # 根據模型類型決定 block_size (Fallback)
            # nano/small/medium: patch_size=16, num_windows=2 → block_size=32
            # base/large: patch_size=14, num_windows=4 → block_size=56
            if self.model_type in ['nano', 'small', 'medium']:
                self.patch_size = 16
                self.num_windows = 2
                self.block_size = 32
            else:  # base, large, unknown
                self.patch_size = 14
                self.num_windows = 4
                self.block_size = 56
        
        logger.info(f"📋 ModelBenchmark 初始化: encoder='{self.encoder}', model_type='{self.model_type}', "
                    f"原始解析度={resolution}, block_size={self.block_size} (patch={self.patch_size}×win={self.num_windows})")
        
        # Windowed Attention 需要輸入尺寸能被 block_size 整除
        if self.is_dinov3 and resolution % self.block_size != 0:
            # 找到最接近的 block_size 的倍數
            lower = (resolution // self.block_size) * self.block_size
            upper = lower + self.block_size
            adjusted_resolution = lower if (resolution - lower) <= (upper - resolution) else upper
            if adjusted_resolution == 0:
                adjusted_resolution = self.block_size
            logger.info(f"🔧 DINOv3 偵測到：調整 benchmark 解析度 {resolution} → {adjusted_resolution} "
                        f"(需為 {self.block_size} 的倍數)")
            self.resolution = adjusted_resolution
        else:
            self.resolution = resolution
            if self.is_dinov3:
                logger.info(f"✅ DINOv3: 解析度 {resolution} 已是 {self.block_size} 的倍數，無需調整")
        
        # 確保模型在正確的裝置上
        self.model = self.model.to(device)
        self.model.eval()
        
        # 建立 dummy 輸入（使用調整後的解析度）
        self.dummy_input = torch.randn(1, 3, self.resolution, self.resolution).to(device)
        logger.info(f"📐 Benchmark 將使用 dummy_input shape = {self.dummy_input.shape}")
    
    def measure_parameters(self) -> Dict[str, Any]:
        """
        精確計算模型參數量
        
        Returns:
            包含參數統計的字典
        """
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        result = {
            'total': total,
            'total_m': round(total / 1e6, 2),
            'trainable': trainable,
            'trainable_m': round(trainable / 1e6, 2)
        }
        
        logger.info(f"📊 參數量: {result['total_m']}M (可訓練: {result['trainable_m']}M)")
        return result
    
    def measure_gflops(self) -> Dict[str, Any]:
        """
        計算模型計算量 (GFLOPs)
        
        使用 thop 庫進行計算。對於 Transformer 模型，部分動態操作可能未被計入。
        
        重要：為了避免 thop 的 hooks 影響後續訓練，這裡會使用模型的深度複製
        來進行計算。原始模型不會被 thop 修改。
        
        Returns:
            包含 GFLOPs 統計的字典
        """
        result = {
            'value': 0.0,
            'macs_g': 0.0,
            'note': 'Transformer dynamic ops may be undercounted'
        }
        
        try:
            from thop import profile
            import copy
            
            # 使用深度複製來避免 thop 污染原始模型
            # thop 會在模型上註冊 forward hooks，這些 hooks 不容易清除
            # 且會在後續訓練時導致錯誤
            try:
                # 嘗試深度複製模型（移動到 CPU 以節省顯存）
                model_copy = copy.deepcopy(self.model).cpu()
                dummy_input_cpu = self.dummy_input.cpu()
                
                model_copy.eval()
                with torch.no_grad():
                    macs, params = profile(model_copy, inputs=(dummy_input_cpu,), verbose=False)
                
                # 清理複製的模型（釋放記憶體）
                del model_copy
                del dummy_input_cpu
                
            except Exception as copy_err:
                # 如果深度複製失敗，跳過 GFLOPs 計算
                logger.warning(f"⚠️ 無法複製模型進行 GFLOPs 計算: {copy_err}")
                result['note'] = f'model copy failed: {str(copy_err)}'
                return result
            
            gflops = (macs * 2) / 1e9  # 1 MAC = 2 FLOPs
            result['value'] = round(gflops, 2)
            result['macs_g'] = round(macs / 1e9, 2)
            
            logger.info(f"⚡ 計算量: {result['value']} GFLOPs (MACs: {result['macs_g']}G)")
            
        except ImportError:
            logger.warning("⚠️ 未安裝 thop，無法計算 GFLOPs。請執行: pip install thop")
            result['note'] = 'thop not installed'
        except Exception as e:
            logger.warning(f"⚠️ 計算 GFLOPs 失敗: {e}")
            result['note'] = f'calculation failed: {str(e)}'
        
        return result
    
    def measure_vram(self, measure_runs: int = 10) -> Dict[str, Any]:
        """
        測量 VRAM 使用量
        
        執行多次推論測量 VRAM，取得 min/mean/max 統計。
        
        Args:
            measure_runs: 測量次數
        
        Returns:
            包含 VRAM 統計的字典 (MB)
        """
        result = {
            'mean_mb': 0.0,
            'min_mb': 0.0,
            'max_mb': 0.0,
            'peak_mb': 0.0,
            'note': 'Single image inference; training uses more VRAM'
        }
        
        if not torch.cuda.is_available():
            result['note'] = 'CUDA not available'
            logger.warning("⚠️ CUDA 不可用，跳過 VRAM 測量")
            return result
        
        try:
            vram_measurements = []
            
            for _ in range(measure_runs):
                # 清理 CUDA 快取並重置統計
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                
                # 執行推論
                with torch.no_grad():
                    _ = self.model(self.dummy_input)
                torch.cuda.synchronize()
                
                # 取得峰值記憶體
                peak_bytes = torch.cuda.max_memory_allocated()
                vram_mb = peak_bytes / 1024 / 1024
                vram_measurements.append(vram_mb)
            
            vram_array = np.array(vram_measurements)
            result['mean_mb'] = round(float(np.mean(vram_array)), 2)
            result['min_mb'] = round(float(np.min(vram_array)), 2)
            result['max_mb'] = round(float(np.max(vram_array)), 2)
            result['peak_mb'] = result['max_mb']  # 保持向後兼容
            result['inference_peak_mb'] = result['max_mb']  # 向後兼容舊欄位名
            
            logger.info(f"💾 VRAM: mean={result['mean_mb']}MB, min={result['min_mb']}MB, max={result['max_mb']}MB")
            
        except Exception as e:
            logger.warning(f"⚠️ 測量 VRAM 失敗: {e}")
            import traceback
            traceback.print_exc()
            result['note'] = f'measurement failed: {str(e)}'
        
        return result

    
    def measure_inference_time(
        self,
        warmup_runs: int = 10,
        measure_runs: int = 50
    ) -> Dict[str, Any]:
        """
        測量推論時間
        
        多次執行取統計，包含 warmup 階段。
        
        Args:
            warmup_runs: 預熱次數
            measure_runs: 測量次數
        
        Returns:
            包含推論時間統計的字典 (ms)
        """
        result = {
            'mean_ms': 0.0,
            'min_ms': 0.0,
            'max_ms': 0.0,
            'std_ms': 0.0,
            'fps': 0.0,
            'warmup_runs': warmup_runs,
            'measure_runs': measure_runs
        }
        
        try:
            # Warmup
            for _ in range(warmup_runs):
                with torch.no_grad():
                    _ = self.model(self.dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            # Measure
            times = []
            for _ in range(measure_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                with torch.no_grad():
                    _ = self.model(self.dummy_input)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                elapsed = (time.perf_counter() - start) * 1000  # ms
                times.append(elapsed)
            
            times_array = np.array(times)
            result['mean_ms'] = round(float(np.mean(times_array)), 2)
            result['min_ms'] = round(float(np.min(times_array)), 2)
            result['max_ms'] = round(float(np.max(times_array)), 2)
            result['std_ms'] = round(float(np.std(times_array)), 2)
            result['fps'] = round(1000 / result['mean_ms'], 1) if result['mean_ms'] > 0 else 0.0
            
            logger.info(f"⏱️ 推論時間: {result['mean_ms']} ms (±{result['std_ms']}), FPS: {result['fps']}")
            
        except Exception as e:
            logger.warning(f"⚠️ 測量推論時間失敗: {e}")
            import traceback
            traceback.print_exc()
        
        return result
    
    def validate_results(self, results: Dict[str, Any]) -> bool:
        """
        驗證結果的邏輯合理性
        
        Args:
            results: 測量結果字典
        
        Returns:
            驗證是否通過
        
        Raises:
            ValueError: 如果結果不合理
        """
        def check_positive(d: dict, path: str = ""):
            """遞迴檢查所有數值是否為正"""
            for key, val in d.items():
                current_path = f"{path}.{key}" if path else key
                if isinstance(val, dict):
                    check_positive(val, current_path)
                elif isinstance(val, (int, float)):
                    # 跳過允許為零的欄位
                    if 'note' in key or 'runs' in key:
                        continue
                    if val < 0:
                        raise ValueError(f"❌ {current_path} 不應為負數: {val}")
        
        check_positive(results)
        
        # 檢查參數量是否合理 (大於 0)
        if 'parameters' in results:
            params = results['parameters'].get('total', 0)
            if params <= 0:
                raise ValueError(f"❌ 參數量必須為正數: {params}")
        
        logger.info("✅ 結果驗證通過")
        return True
    
    def run_full_benchmark(self) -> Dict[str, Any]:
        """
        執行完整基準測試
        
        Returns:
            完整的測試結果字典
        """
        logger.info("=" * 60)
        logger.info("🔬 開始模型基準測試...")
        logger.info("=" * 60)
        
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'model_type': self.model_type,
            'encoder': self.encoder,
            'resolution': self.resolution,
            'original_resolution': self.original_resolution,
            'resolution_adjusted': self.resolution != self.original_resolution,
            'device': self.device,
            'parameters': self.measure_parameters(),
            'gflops': self.measure_gflops(),
            'vram_mb': self.measure_vram(),
            'inference_time': self.measure_inference_time()
        }
        
        # 如果解析度有調整，添加說明
        if self.results['resolution_adjusted']:
            self.results['resolution_note'] = f"DINOv3 需要輸入尺寸為 56 的倍數，已從 {self.original_resolution} 調整為 {self.resolution}"
        
        # 驗證結果
        try:
            self.validate_results(self.results)
        except ValueError as e:
            logger.error(f"結果驗證失敗: {e}")
            self.results['validation_error'] = str(e)
        
        logger.info("=" * 60)
        logger.info("🔬 基準測試完成")
        logger.info("=" * 60)
        
        return self.results
    
    def save_to_file(self, output_dir: Union[str, Path]) -> Path:
        """
        儲存結果到 JSON 檔案
        
        Args:
            output_dir: 輸出目錄
        
        Returns:
            儲存的檔案路徑
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        filepath = output_path / 'model_benchmark.json'
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"📁 基準測試結果已儲存: {filepath}")
        return filepath
    
    def log_to_wandb(self) -> bool:
        """
        上傳結果到 WandB
        
        Returns:
            是否成功上傳
        """
        try:
            import wandb
            
            if wandb.run is None:
                logger.warning("⚠️ WandB 尚未初始化，跳過上傳")
                return False
            
            # 扁平化結果以便 WandB 記錄
            flat_config = {
                'benchmark/model_type': self.model_type,
                'benchmark/encoder': self.encoder,
                'benchmark/resolution': self.resolution,
                'benchmark/params_total': self.results.get('parameters', {}).get('total', 0),
                'benchmark/params_m': self.results.get('parameters', {}).get('total_m', 0),
                'benchmark/gflops': self.results.get('gflops', {}).get('value', 0),
                'benchmark/vram_peak_mb': self.results.get('vram_mb', {}).get('inference_peak_mb', 0),
                'benchmark/inference_mean_ms': self.results.get('inference_time', {}).get('mean_ms', 0),
                'benchmark/inference_min_ms': self.results.get('inference_time', {}).get('min_ms', 0),
                'benchmark/inference_max_ms': self.results.get('inference_time', {}).get('max_ms', 0),
                'benchmark/fps': self.results.get('inference_time', {}).get('fps', 0),
            }
            
            wandb.config.update(flat_config, allow_val_change=True)
            logger.info("☁️ 基準測試結果已上傳至 WandB")
            return True
            
        except ImportError:
            logger.warning("⚠️ 未安裝 wandb，跳過上傳")
            return False
        except Exception as e:
            logger.warning(f"⚠️ 上傳至 WandB 失敗: {e}")
            return False
    
    def get_wandb_config(self) -> Dict[str, Any]:
        """
        取得用於 WandB 配置的字典
        
        Returns:
            扁平化的配置字典
        """
        return {
            'model_params': self.results.get('parameters', {}).get('total', 0),
            'model_params_m': self.results.get('parameters', {}).get('total_m', 0),
            'model_gflops': self.results.get('gflops', {}).get('value', 0),
            'model_vram_peak_mb': self.results.get('vram_mb', {}).get('inference_peak_mb', 0),
            'model_inference_ms': self.results.get('inference_time', {}).get('mean_ms', 0),
            'model_fps': self.results.get('inference_time', {}).get('fps', 0),
        }

