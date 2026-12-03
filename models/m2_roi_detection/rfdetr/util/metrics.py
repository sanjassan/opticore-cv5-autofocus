from typing import Optional
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None

try:
    import wandb
except ModuleNotFoundError:
    wandb = None

plt.ioff()

PLOT_FILE_NAME = "metrics_plot.png"


def safe_index(arr, idx):
    return arr[idx] if 0 <= idx < len(arr) else None


class MetricsPlotSink:
    """
    The MetricsPlotSink class records training metrics and saves them to a plot.

    Args:
        output_dir (str): Directory where the plot will be saved.
    """

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.history = []

    def update(self, values: dict):
        self.history.append(values)

    def save(self):
        if not self.history:
            print("No data to plot.")
            return

        # 創建 metrics 資料夾
        metrics_dir = Path(self.output_dir) / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        def get_array(key):
            return np.array([h[key] for h in self.history if key in h])

        epochs = get_array('epoch')
        train_loss = get_array('train_loss')
        test_loss = get_array('test_loss')
        test_coco_eval = [h['test_coco_eval_bbox'] for h in self.history if 'test_coco_eval_bbox' in h]
        ap50_90 = np.array([safe_index(x, 0) for x in test_coco_eval if x is not None], dtype=np.float32)
        ap50 = np.array([safe_index(x, 1) for x in test_coco_eval if x is not None], dtype=np.float32)
        ar50_90 = np.array([safe_index(x, 8) for x in test_coco_eval if x is not None], dtype=np.float32)

        ema_coco_eval = [h['ema_test_coco_eval_bbox'] for h in self.history if 'ema_test_coco_eval_bbox' in h]
        ema_ap50_90 = np.array([safe_index(x, 0) for x in ema_coco_eval if x is not None], dtype=np.float32)
        ema_ap50 = np.array([safe_index(x, 1) for x in ema_coco_eval if x is not None], dtype=np.float32)
        ema_ar50_90 = np.array([safe_index(x, 8) for x in ema_coco_eval if x is not None], dtype=np.float32)

        # 保存總體指標圖表
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))

        # Subplot (0,0): Training and Validation Loss
        if len(epochs) > 0:
            if len(train_loss):
                axes[0][0].plot(epochs, train_loss, label='Training Loss', marker='o', linestyle='-')
            if len(test_loss):
                axes[0][0].plot(epochs, test_loss, label='Validation Loss', marker='o', linestyle='--')
            axes[0][0].set_title('Training and Validation Loss')
            axes[0][0].set_xlabel('Epoch Number')
            axes[0][0].set_ylabel('Loss Value')
            axes[0][0].legend()
            axes[0][0].grid(True)

        # Subplot (0,1): Average Precision @0.50
        if ap50.size > 0 or ema_ap50.size > 0:
            if ap50.size > 0:
                axes[0][1].plot(epochs[:len(ap50)], ap50, marker='o', linestyle='-', label='Base Model')
            if ema_ap50.size > 0:
                axes[0][1].plot(epochs[:len(ema_ap50)], ema_ap50, marker='o', linestyle='--', label='EMA Model')
            axes[0][1].set_title('Average Precision @0.50')
            axes[0][1].set_xlabel('Epoch Number')
            axes[0][1].set_ylabel('AP50')
            axes[0][1].legend()
            axes[0][1].grid(True)

        # Subplot (1,0): Average Precision @0.50:0.95
        if ap50_90.size > 0 or ema_ap50_90.size > 0:
            if ap50_90.size > 0:
                axes[1][0].plot(epochs[:len(ap50_90)], ap50_90, marker='o', linestyle='-', label='Base Model')
            if ema_ap50_90.size > 0:
                axes[1][0].plot(epochs[:len(ema_ap50_90)], ema_ap50_90, marker='o', linestyle='--', label='EMA Model')
            axes[1][0].set_title('Average Precision @0.50:0.95')
            axes[1][0].set_xlabel('Epoch Number')
            axes[1][0].set_ylabel('AP')
            axes[1][0].legend()
            axes[1][0].grid(True)

        # Subplot (1,1): Average Recall @0.50:0.95
        if ar50_90.size > 0 or ema_ar50_90.size > 0:
            if ar50_90.size > 0:
                axes[1][1].plot(epochs[:len(ar50_90)], ar50_90, marker='o', linestyle='-', label='Base Model')
            if ema_ar50_90.size > 0:
                axes[1][1].plot(epochs[:len(ema_ar50_90)], ema_ar50_90, marker='o', linestyle='--', label='EMA Model')
            axes[1][1].set_title('Average Recall @0.50:0.95')
            axes[1][1].set_xlabel('Epoch Number')
            axes[1][1].set_ylabel('AR')
            axes[1][1].legend()
            axes[1][1].grid(True)

        plt.tight_layout()
        plot_path = metrics_dir / PLOT_FILE_NAME
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"總體指標圖表已保存: {plot_path}")

        # 保存各類別的曲線圖
        self._save_per_class_plots(metrics_dir, epochs)

    def _save_per_class_plots(self, metrics_dir: Path, epochs: np.ndarray):
        """保存每個類別的 AP 和 AR 曲線圖"""
        # 收集所有類別的數據
        class_data_base = {}  # {class_name: {metric_name: [values]}}
        class_data_ema = {}    # {class_name: {metric_name: [values]}}

        for h in self.history:
            epoch = h.get('epoch', 0)
            
            # Base Model 的類別數據
            if 'test_results_json' in h:
                results_json = h['test_results_json']
                if isinstance(results_json, dict) and 'class_map' in results_json:
                    class_map = results_json['class_map']
                    if isinstance(class_map, list):
                        for class_info in class_map:
                            if isinstance(class_info, dict) and 'class' in class_info:
                                class_name = class_info['class']
                                if class_name == 'all':
                                    continue
                                
                                if class_name not in class_data_base:
                                    class_data_base[class_name] = {
                                        'ap50_90': [], 'ap50': [], 'ar': [], 'epochs': []
                                    }
                                
                                if 'map@50:95' in class_info:
                                    val = class_info['map@50:95']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_base[class_name]['ap50_90'].append(val)
                                    else:
                                        class_data_base[class_name]['ap50_90'].append(np.nan)
                                else:
                                    class_data_base[class_name]['ap50_90'].append(np.nan)
                                
                                if 'map@50' in class_info:
                                    val = class_info['map@50']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_base[class_name]['ap50'].append(val)
                                    else:
                                        class_data_base[class_name]['ap50'].append(np.nan)
                                else:
                                    class_data_base[class_name]['ap50'].append(np.nan)
                                
                                if 'recall' in class_info:
                                    val = class_info['recall']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_base[class_name]['ar'].append(val)
                                    else:
                                        class_data_base[class_name]['ar'].append(np.nan)
                                else:
                                    class_data_base[class_name]['ar'].append(np.nan)
                                
                                class_data_base[class_name]['epochs'].append(epoch)

            # EMA Model 的類別數據
            if 'ema_test_results_json' in h:
                ema_results_json = h['ema_test_results_json']
                if isinstance(ema_results_json, dict) and 'class_map' in ema_results_json:
                    ema_class_map = ema_results_json['class_map']
                    if isinstance(ema_class_map, list):
                        for class_info in ema_class_map:
                            if isinstance(class_info, dict) and 'class' in class_info:
                                class_name = class_info['class']
                                if class_name == 'all':
                                    continue
                                
                                if class_name not in class_data_ema:
                                    class_data_ema[class_name] = {
                                        'ap50_90': [], 'ap50': [], 'ar': [], 'epochs': []
                                    }
                                
                                if 'map@50:95' in class_info:
                                    val = class_info['map@50:95']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_ema[class_name]['ap50_90'].append(val)
                                    else:
                                        class_data_ema[class_name]['ap50_90'].append(np.nan)
                                else:
                                    class_data_ema[class_name]['ap50_90'].append(np.nan)
                                
                                if 'map@50' in class_info:
                                    val = class_info['map@50']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_ema[class_name]['ap50'].append(val)
                                    else:
                                        class_data_ema[class_name]['ap50'].append(np.nan)
                                else:
                                    class_data_ema[class_name]['ap50'].append(np.nan)
                                
                                if 'recall' in class_info:
                                    val = class_info['recall']
                                    if val is not None and not (isinstance(val, float) and (val != val)):
                                        class_data_ema[class_name]['ar'].append(val)
                                    else:
                                        class_data_ema[class_name]['ar'].append(np.nan)
                                else:
                                    class_data_ema[class_name]['ar'].append(np.nan)
                                
                                class_data_ema[class_name]['epochs'].append(epoch)

        # 為每個類別創建圖表
        all_classes = set(list(class_data_base.keys()) + list(class_data_ema.keys()))
        
        for class_name in all_classes:
            # 清理類別名稱以用於檔案名
            safe_class_name = class_name.replace('/', '_').replace('\\', '_').replace(' ', '_')
            
            # 創建圖表
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            base_epochs = class_data_base.get(class_name, {}).get('epochs', [])
            ema_epochs = class_data_ema.get(class_name, {}).get('epochs', [])
            
            # AP50:90
            if class_name in class_data_base and len(base_epochs) > 0:
                base_ap50_90 = np.array(class_data_base[class_name]['ap50_90'])
                axes[0].plot(base_epochs, base_ap50_90, marker='o', linestyle='-', label='Base Model', linewidth=2)
            if class_name in class_data_ema and len(ema_epochs) > 0:
                ema_ap50_90 = np.array(class_data_ema[class_name]['ap50_90'])
                axes[0].plot(ema_epochs, ema_ap50_90, marker='s', linestyle='--', label='EMA Model', linewidth=2)
            axes[0].set_title(f'{class_name} - AP@50:95')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('AP@50:95')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # AP50
            if class_name in class_data_base and len(base_epochs) > 0:
                base_ap50 = np.array(class_data_base[class_name]['ap50'])
                axes[1].plot(base_epochs, base_ap50, marker='o', linestyle='-', label='Base Model', linewidth=2)
            if class_name in class_data_ema and len(ema_epochs) > 0:
                ema_ap50 = np.array(class_data_ema[class_name]['ap50'])
                axes[1].plot(ema_epochs, ema_ap50, marker='s', linestyle='--', label='EMA Model', linewidth=2)
            axes[1].set_title(f'{class_name} - AP@50')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('AP@50')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # AR
            if class_name in class_data_base and len(base_epochs) > 0:
                base_ar = np.array(class_data_base[class_name]['ar'])
                axes[2].plot(base_epochs, base_ar, marker='o', linestyle='-', label='Base Model', linewidth=2)
            if class_name in class_data_ema and len(ema_epochs) > 0:
                ema_ar = np.array(class_data_ema[class_name]['ar'])
                axes[2].plot(ema_epochs, ema_ar, marker='s', linestyle='--', label='EMA Model', linewidth=2)
            axes[2].set_title(f'{class_name} - AR')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('AR')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            class_plot_path = metrics_dir / f"per_class_{safe_class_name}.png"
            plt.savefig(class_plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        if all_classes:
            print(f"已保存 {len(all_classes)} 個類別的曲線圖到: {metrics_dir}")


class MetricsTensorBoardSink:
    """
    Training metrics via TensorBoard.

    Args:
        output_dir (str): Directory where TensorBoard logs will be written.
    """

    def __init__(self, output_dir: str):
        if SummaryWriter:
            self.writer = SummaryWriter(log_dir=output_dir)
            print(f"TensorBoard logging initialized. To monitor logs, use 'tensorboard --logdir {output_dir}' and open http://localhost:6006/ in browser.")
        else:
            self.writer = None
            print("Unable to initialize TensorBoard. Logging is turned off for this session.  Run 'pip install tensorboard' to enable logging.")

    def update(self, values: dict):
        if not self.writer:
            return

        epoch = values['epoch']

        if 'train_loss' in values:
            self.writer.add_scalar("Loss/Train", values['train_loss'], epoch)
        if 'test_loss' in values:
            self.writer.add_scalar("Loss/Test", values['test_loss'], epoch)

        if 'test_coco_eval_bbox' in values:
            coco_eval = values['test_coco_eval_bbox']
            ap50_90 = safe_index(coco_eval, 0)
            ap50 = safe_index(coco_eval, 1)
            ar50_90 = safe_index(coco_eval, 8)
            if ap50_90 is not None:
                self.writer.add_scalar("Metrics/Base/AP50_90", ap50_90, epoch)
            if ap50 is not None:
                self.writer.add_scalar("Metrics/Base/AP50", ap50, epoch)
            if ar50_90 is not None:
                self.writer.add_scalar("Metrics/Base/AR50_90", ar50_90, epoch)

        if 'ema_test_coco_eval_bbox' in values:
            ema_coco_eval = values['ema_test_coco_eval_bbox']
            ema_ap50_90 = safe_index(ema_coco_eval, 0)
            ema_ap50 = safe_index(ema_coco_eval, 1)
            ema_ar50_90 = safe_index(ema_coco_eval, 8)
            if ema_ap50_90 is not None:
                self.writer.add_scalar("Metrics/EMA/AP50_90", ema_ap50_90, epoch)
            if ema_ap50 is not None:
                self.writer.add_scalar("Metrics/EMA/AP50", ema_ap50, epoch)
            if ema_ar50_90 is not None:
                self.writer.add_scalar("Metrics/EMA/AR50_90", ema_ar50_90, epoch)

        self.writer.flush()

    def close(self):
        if not self.writer:
            return
        
        self.writer.close()

class MetricsWandBSink:
    """
    Training metrics via W&B.

    Args:
        output_dir (str): Directory where W&B logs will be written locally.
        project (str, optional): Associate this training run with a W&B project. If None, W&B will generate a name based on the git repo name.
        run (str, optional): W&B run name. If None, W&B will generate a random name.
        config (dict, optional): Input parameters, like hyperparameters or data preprocessing settings for the run for later comparison.
    """

    def __init__(self, output_dir: str, project: Optional[str] = None, run: Optional[str] = None, config: Optional[dict] = None):
        self.output_dir = output_dir
        # 初始化最佳指標追蹤
        self.best_metrics = {
            'base_ar50': 0.0, 'base_ap50': 0.0, 'base_ar50_90': 0.0, 'base_ap50_90': 0.0,
            'ema_ar50': 0.0, 'ema_ap50': 0.0, 'ema_ar50_90': 0.0, 'ema_ap50_90': 0.0,
        }
        if wandb:
            try:
                self.run = wandb.init(
                    project=project,
                    name=run,
                    config=config,
                    dir=output_dir
                )
                print(f"W&B logging initialized. To monitor logs, open {wandb.run.url}.")
            except Exception as e:
                # WandB 是必需的，如果初始化失敗則拋出錯誤
                error_msg = f"無法初始化 W&B: {e}"
                print("=" * 80)
                print(f"❌ 錯誤: {error_msg}")
                print("=" * 80)
                print("WandB 是必需的，請確保：")
                print("  1. 已安裝 wandb: pip install wandb")
                print("  2. 已登入 WandB: wandb login")
                print("  3. 網路連線正常（如果需要上傳到雲端）")
                print("=" * 80)
                raise RuntimeError(f"WandB 初始化失敗: {e}")
        else:
            # WandB 未安裝，這是錯誤
            print("=" * 80)
            print("❌ 錯誤: WandB 未安裝！")
            print("=" * 80)
            print("WandB 是必需的，請執行以下命令安裝：")
            print("  pip install wandb")
            print("")
            print("安裝後，請登入 WandB：")
            print("  wandb login")
            print("=" * 80)
            raise RuntimeError("WandB 未安裝。請執行 'pip install wandb' 並確保已登入。")

    def _update_best_metrics(self, model_type: str, ar50, ap50, ar50_90, ap50_90, epoch: int = None):
        """更新最佳指標到 WandB summary 和 time series"""
        if not wandb or not self.run:
            return
        
        prefix = model_type.lower()  # 'base' or 'ema'
        
        if ar50 is not None and ar50 > self.best_metrics[f'{prefix}_ar50']:
            self.best_metrics[f'{prefix}_ar50'] = ar50
        if ap50 is not None and ap50 > self.best_metrics[f'{prefix}_ap50']:
            self.best_metrics[f'{prefix}_ap50'] = ap50
        if ar50_90 is not None and ar50_90 > self.best_metrics[f'{prefix}_ar50_90']:
            self.best_metrics[f'{prefix}_ar50_90'] = ar50_90
        if ap50_90 is not None and ap50_90 > self.best_metrics[f'{prefix}_ap50_90']:
            self.best_metrics[f'{prefix}_ap50_90'] = ap50_90
        
        # 更新到 wandb summary（這會在 runs 表格中顯示）
        wandb.run.summary[f'Best/{prefix.upper()}/AR50'] = self.best_metrics[f'{prefix}_ar50']
        wandb.run.summary[f'Best/{prefix.upper()}/AP50'] = self.best_metrics[f'{prefix}_ap50']
        wandb.run.summary[f'Best/{prefix.upper()}/AR50_90'] = self.best_metrics[f'{prefix}_ar50_90']
        wandb.run.summary[f'Best/{prefix.upper()}/AP50_90'] = self.best_metrics[f'{prefix}_ap50_90']
        
        # 同時記錄為 time series（這樣可以在 dashboard 顯示曲線圖）
        best_log = {
            f"Best/{prefix.upper()}/AR50": self.best_metrics[f'{prefix}_ar50'],
            f"Best/{prefix.upper()}/AP50": self.best_metrics[f'{prefix}_ap50'],
            f"Best/{prefix.upper()}/AR50_90": self.best_metrics[f'{prefix}_ar50_90'],
            f"Best/{prefix.upper()}/AP50_90": self.best_metrics[f'{prefix}_ap50_90'],
        }
        if epoch is not None:
            best_log["epoch"] = epoch
        wandb.log(best_log)


    def log_confusion_matrix(self, cm_image_path: str, epoch: int):
        """上傳混淆矩陣圖片到 WandB"""
        if not wandb or not self.run:
            return
        
        try:
            wandb.log({
                "Confusion_Matrix": wandb.Image(cm_image_path, caption=f"Epoch {epoch}"),
                "epoch": epoch
            })
        except Exception as e:
            print(f"⚠️ 上傳混淆矩陣到 WandB 失敗: {e}")



    def update(self, values: dict):
        if not wandb or not self.run:
            return

        epoch = values['epoch']
        
        # 使用 OrderedDict 確保 WandB 表格欄位順序
        # 優先順序: AR50 → AP50 → AR50_90 → AP50_90
        log_dict = {"epoch": epoch}

        if 'train_loss' in values:
            log_dict["Loss/Train"] = values['train_loss']
        if 'test_loss' in values:
            log_dict["Loss/Test"] = values['test_loss']

        # --- Base Model Metrics (優先順序排列) ---
        if 'test_coco_eval_bbox' in values:
            coco_eval = values['test_coco_eval_bbox']
            ap50_90 = safe_index(coco_eval, 0)
            ap50 = safe_index(coco_eval, 1)
            ar50_90 = safe_index(coco_eval, 8)
            
            # 從 results_json 中獲取真正的 AR@0.5
            ar50 = None
            if 'test_results_json' in values:
                results_json = values['test_results_json']
                if isinstance(results_json, dict) and 'ar_50' in results_json:
                    ar50 = results_json['ar_50']
            # 如果無法取得，使用 AR50_90 作為後備
            if ar50 is None:
                ar50 = ar50_90
            
            # 優先順序排列
            if ar50 is not None:
                log_dict["Metrics/Base/AR50"] = ar50
            if ap50 is not None:
                log_dict["Metrics/Base/AP50"] = ap50
            if ar50_90 is not None:
                log_dict["Metrics/Base/AR50_90"] = ar50_90
            if ap50_90 is not None:
                log_dict["Metrics/Base/AP50_90"] = ap50_90
            
            # 更新最佳指標到 wandb summary
            self._update_best_metrics('base', ar50, ap50, ar50_90, ap50_90, epoch)

        # --- EMA Model Metrics (優先順序排列) ---
        if 'ema_test_coco_eval_bbox' in values:
            ema_coco_eval = values['ema_test_coco_eval_bbox']
            ema_ap50_90 = safe_index(ema_coco_eval, 0)
            ema_ap50 = safe_index(ema_coco_eval, 1)
            ema_ar50_90 = safe_index(ema_coco_eval, 8)
            
            # 從 ema_results_json 中獲取真正的 AR@0.5
            ema_ar50 = None
            if 'ema_test_results_json' in values:
                ema_results_json = values['ema_test_results_json']
                if isinstance(ema_results_json, dict) and 'ar_50' in ema_results_json:
                    ema_ar50 = ema_results_json['ar_50']
            # 如果無法取得，使用 AR50_90 作為後備
            if ema_ar50 is None:
                ema_ar50 = ema_ar50_90
            
            # 優先順序排列
            if ema_ar50 is not None:
                log_dict["Metrics/EMA/AR50"] = ema_ar50
            if ema_ap50 is not None:
                log_dict["Metrics/EMA/AP50"] = ema_ap50
            if ema_ar50_90 is not None:
                log_dict["Metrics/EMA/AR50_90"] = ema_ar50_90
            if ema_ap50_90 is not None:
                log_dict["Metrics/EMA/AP50_90"] = ema_ap50_90
            
            # 更新最佳指標到 wandb summary
            self._update_best_metrics('ema', ema_ar50, ema_ap50, ema_ar50_90, ema_ap50_90, epoch)

        # 記錄每個類別的 AP 和 AR（Base Model）
        if 'test_results_json' in values:
            results_json = values['test_results_json']
            if isinstance(results_json, dict) and 'class_map' in results_json:
                class_map = results_json['class_map']
                if isinstance(class_map, list):
                    for class_data in class_map:
                        if isinstance(class_data, dict) and 'class' in class_data:
                            class_name = class_data['class']
                            # 跳過 "all" 類別，因為已經有總體指標
                            if class_name == 'all':
                                continue
                            
                            # 記錄 AP50:95
                            if 'map@50:95' in class_data:
                                ap_50_95 = class_data['map@50:95']
                                if ap_50_95 is not None and not (isinstance(ap_50_95, float) and (ap_50_95 != ap_50_95)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/Base/PerClass/AP50_90/{class_name}"] = ap_50_95
                            
                            # 記錄 AP50
                            if 'map@50' in class_data:
                                ap_50 = class_data['map@50']
                                if ap_50 is not None and not (isinstance(ap_50, float) and (ap_50 != ap_50)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/Base/PerClass/AP50/{class_name}"] = ap_50
                            
                            # 記錄 AR (recall_best_f1)
                            if 'recall_best_f1' in class_data:
                                ar = class_data['recall_best_f1']
                                if ar is not None and not (isinstance(ar, float) and (ar != ar)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/Base/PerClass/AR_F1/{class_name}"] = ar
                            
                            # 記錄 AR@50
                            if 'ar@50' in class_data:
                                ar_50 = class_data['ar@50']
                                if ar_50 is not None and not (isinstance(ar_50, float) and (ar_50 != ar_50)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/Base/PerClass/AR50/{class_name}"] = ar_50
                            
                            # 記錄 AR@50:95
                            if 'ar@50:95' in class_data:
                                ar_50_95 = class_data['ar@50:95']
                                if ar_50_95 is not None and not (isinstance(ar_50_95, float) and (ar_50_95 != ar_50_95)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/Base/PerClass/AR50_90/{class_name}"] = ar_50_95

        # 記錄每個類別的 AP 和 AR（EMA Model）
        if 'ema_test_results_json' in values:
            ema_results_json = values['ema_test_results_json']
            if isinstance(ema_results_json, dict) and 'class_map' in ema_results_json:
                ema_class_map = ema_results_json['class_map']
                if isinstance(ema_class_map, list):
                    for class_data in ema_class_map:
                        if isinstance(class_data, dict) and 'class' in class_data:
                            class_name = class_data['class']
                            # 跳過 "all" 類別，因為已經有總體指標
                            if class_name == 'all':
                                continue
                            
                            # 記錄 AP50:95
                            if 'map@50:95' in class_data:
                                ap_50_95 = class_data['map@50:95']
                                if ap_50_95 is not None and not (isinstance(ap_50_95, float) and (ap_50_95 != ap_50_95)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/EMA/PerClass/AP50_90/{class_name}"] = ap_50_95
                            
                            # 記錄 AP50
                            if 'map@50' in class_data:
                                ap_50 = class_data['map@50']
                                if ap_50 is not None and not (isinstance(ap_50, float) and (ap_50 != ap_50)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/EMA/PerClass/AP50/{class_name}"] = ap_50
                            
                            # 記錄 AR (recall_best_f1)
                            if 'recall_best_f1' in class_data:
                                ar = class_data['recall_best_f1']
                                if ar is not None and not (isinstance(ar, float) and (ar != ar)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/EMA/PerClass/AR_F1/{class_name}"] = ar
                            
                            # 記錄 AR@50
                            if 'ar@50' in class_data:
                                ar_50 = class_data['ar@50']
                                if ar_50 is not None and not (isinstance(ar_50, float) and (ar_50 != ar_50)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/EMA/PerClass/AR50/{class_name}"] = ar_50
                            
                            # 記錄 AR@50:95
                            if 'ar@50:95' in class_data:
                                ar_50_95 = class_data['ar@50:95']
                                if ar_50_95 is not None and not (isinstance(ar_50_95, float) and (ar_50_95 != ar_50_95)):  # 檢查不是 NaN
                                    log_dict[f"Metrics/EMA/PerClass/AR50_90/{class_name}"] = ar_50_95

        wandb.log(log_dict)

    def close(self):
        if not wandb or not self.run:
            return
            
        self.run.finish()