"""
Class-Balanced Loss Functions for Handling Class Imbalance in Object Detection

This module provides three specialized loss functions designed to address class imbalance 
in object detection datasets, particularly for wafer defect detection scenarios.

References:
1. Class-Balanced Loss (CVPR 2019): 
   "Class-Balanced Loss Based on Effective Number of Samples"
   https://arxiv.org/abs/1901.05555
   
2. Equalization Loss (CVPR 2020):
   "Equalization Loss for Long-Tailed Object Recognition" 
   https://arxiv.org/abs/2003.05176

Usage:
    from rfdetr.models.class_balanced_losses import (
        class_balanced_focal_loss,
        class_weighted_focal_loss,
        equalization_focal_loss,
        compute_class_counts_from_coco
    )
"""

import math
import json
from pathlib import Path
from typing import Dict, Optional, Union
import torch
import torch.nn.functional as F


def compute_class_counts_from_coco(dataset_dir: Union[str, Path], split: str = 'train') -> Dict[int, int]:
    """
    Compute class counts from COCO format annotation file.
    
    Args:
        dataset_dir: Path to dataset directory containing train/valid/test folders
        split: Which split to use ('train', 'valid', 'test')
    
    Returns:
        Dictionary mapping class_id to count of instances
    """
    annotation_path = Path(dataset_dir) / split / '_annotations.coco.json'
    
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")
    
    with open(annotation_path, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # Count instances per category
    class_counts = {}
    for annotation in coco_data.get('annotations', []):
        cat_id = annotation['category_id']
        class_counts[cat_id] = class_counts.get(cat_id, 0) + 1
    
    # Ensure all categories are present (even with 0 count)
    for category in coco_data.get('categories', []):
        cat_id = category['id']
        if cat_id not in class_counts:
            class_counts[cat_id] = 0
    
    return class_counts


def compute_effective_number_weights(class_counts: Dict[int, int], 
                                      beta: float = 0.9999,
                                      num_classes: int = None) -> torch.Tensor:
    """
    Compute class weights based on effective number of samples.
    
    From CVPR 2019 paper: E_n = (1 - β^n) / (1 - β)
    Weight per class: w_c = 1 / E_n
    
    Args:
        class_counts: Dictionary mapping class_id to count
        beta: Re-weighting hyperparameter (default 0.9999 from paper)
        num_classes: Total number of classes (if None, inferred from class_counts)
    
    Returns:
        Tensor of shape [num_classes] with normalized class weights
    """
    if num_classes is None:
        num_classes = max(class_counts.keys()) + 1
    
    # Create counts tensor
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for class_id, count in class_counts.items():
        if class_id < num_classes:
            counts[class_id] = count
    
    # Compute effective number: E_n = (1 - β^n) / (1 - β)
    # Handle edge cases where count is 0
    effective_num = torch.where(
        counts > 0,
        (1.0 - torch.pow(beta, counts)) / (1.0 - beta),
        torch.ones_like(counts)  # Avoid division by zero
    )
    
    # Compute weights as inverse of effective number
    weights = 1.0 / effective_num
    
    # Normalize weights so they sum to num_classes (maintains loss scale)
    weights = weights / weights.sum() * num_classes
    
    return weights


def class_balanced_focal_loss(inputs: torch.Tensor, 
                               targets: torch.Tensor, 
                               num_boxes: float,
                               class_weights: torch.Tensor,
                               alpha: float = 0.25, 
                               gamma: float = 2.0) -> torch.Tensor:
    """
    Class-Balanced Focal Loss from CVPR 2019.
    
    Combines Focal Loss with class-balanced re-weighting based on 
    effective number of samples.
    
    Args:
        inputs: Predicted logits of shape [batch, num_queries, num_classes]
        targets: Target one-hot labels of shape [batch, num_queries, num_classes]
        num_boxes: Normalization factor (number of target boxes)
        class_weights: Per-class weights tensor of shape [num_classes]
        alpha: Focal loss alpha parameter (default 0.25)
        gamma: Focal loss gamma parameter (default 2.0)
    
    Returns:
        Scalar loss value
    """
    # Standard focal loss computation
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma
    
    # Apply alpha weighting
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        focal_weight = alpha_t * focal_weight
    
    # Apply class-balanced weighting
    # class_weights should be [num_classes], broadcast to [batch, queries, num_classes]
    if class_weights.device != inputs.device:
        class_weights = class_weights.to(inputs.device)
    
    class_weight_expanded = class_weights.view(1, 1, -1)
    loss = ce_loss * focal_weight * class_weight_expanded
    
    return loss.mean(1).sum() / num_boxes


def class_weighted_focal_loss(inputs: torch.Tensor, 
                               targets: torch.Tensor, 
                               num_boxes: float,
                               class_weights: torch.Tensor,
                               alpha: float = 0.25, 
                               gamma: float = 2.0) -> torch.Tensor:
    """
    Focal Loss with manual per-class weights.
    
    Similar to class_balanced_focal_loss but allows manual weight specification
    instead of computing from effective number of samples.
    
    Args:
        inputs: Predicted logits of shape [batch, num_queries, num_classes]
        targets: Target one-hot labels of shape [batch, num_queries, num_classes]
        num_boxes: Normalization factor (number of target boxes)
        class_weights: Manual per-class weights tensor of shape [num_classes]
        alpha: Focal loss alpha parameter (default 0.25)
        gamma: Focal loss gamma parameter (default 2.0)
    
    Returns:
        Scalar loss value
    """
    # This is essentially the same as class_balanced_focal_loss
    # but the weights are expected to be manually specified
    return class_balanced_focal_loss(inputs, targets, num_boxes, 
                                      class_weights, alpha, gamma)


def equalization_focal_loss(inputs: torch.Tensor, 
                             targets: torch.Tensor, 
                             num_boxes: float,
                             class_counts: Dict[int, int],
                             gamma_eq: float = 0.95,
                             alpha: float = 0.25, 
                             gamma: float = 2.0,
                             lambda_eq: float = 1.0) -> torch.Tensor:
    """
    Equalization Loss from CVPR 2020.
    
    Suppresses gradients from negative samples for rare classes to prevent
    them from being overwhelmed by frequent classes.
    
    The key insight: for rare classes, the model receives too many negative
    signals (background), which suppresses their learning. This loss reduces
    the negative gradient for rare classes.
    
    Args:
        inputs: Predicted logits of shape [batch, num_queries, num_classes]
        targets: Target one-hot labels of shape [batch, num_queries, num_classes]
        num_boxes: Normalization factor (number of target boxes)
        class_counts: Dictionary mapping class_id to count
        gamma_eq: Equalization threshold (default 0.95, from paper)
        alpha: Focal loss alpha parameter (default 0.25)
        gamma: Focal loss gamma parameter (default 2.0)
        lambda_eq: Equalization strength (default 1.0)
    
    Returns:
        Scalar loss value
    """
    num_classes = inputs.shape[-1]
    device = inputs.device
    
    # Compute frequency for each class
    total_count = sum(class_counts.values())
    if total_count == 0:
        total_count = 1  # Avoid division by zero
    
    freq = torch.zeros(num_classes, device=device)
    for class_id, count in class_counts.items():
        if class_id < num_classes:
            freq[class_id] = count / total_count
    
    # Compute equalization weight (w_j in the paper)
    # w_j = 1 - β(f_j)(1 - y_j)
    # where β(f_j) = f_j^γ_eq if f_j < threshold else 1
    threshold = 1.0 / num_classes  # Average frequency
    
    # For rare classes (freq < threshold), reduce negative gradient
    # For common classes, keep normal gradient
    beta_f = torch.where(
        freq < threshold,
        torch.pow(freq / threshold, gamma_eq),
        torch.ones_like(freq)
    )
    
    # Standard focal loss computation
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma
    
    # Apply alpha weighting
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        focal_weight = alpha_t * focal_weight
    
    # Apply equalization weight
    # For negative samples (targets=0), scale by beta_f
    # For positive samples (targets=1), keep weight as 1
    beta_f_expanded = beta_f.view(1, 1, -1)
    eq_weight = targets + (1 - targets) * beta_f_expanded
    
    # Apply lambda for equalization strength
    eq_weight = 1.0 - lambda_eq * (1.0 - eq_weight)
    
    loss = ce_loss * focal_weight * eq_weight
    
    return loss.mean(1).sum() / num_boxes


def area_frequency_balanced_focal_loss(inputs: torch.Tensor, 
                                        targets: torch.Tensor, 
                                        num_boxes: float,
                                        class_counts: dict,
                                        class_areas: dict = None,
                                        mu: float = 0.5,
                                        alpha: float = 0.25, 
                                        gamma: float = 2.0) -> torch.Tensor:
    """
    Area-Frequency Balanced Focal Loss (AFB-FL).
    
    A novel loss function that weights classes by BOTH frequency AND object area,
    addressing the limitation of traditional class-balanced methods that give
    highest weight to the rarest class regardless of object size.
    
    Key insight: dienumber is the rarest class but occupies 48% of the image,
    making it easy to detect. xlinec/ylinec are both rare AND tiny, making
    them the hardest to detect.
    
    Args:
        inputs: Predicted logits [batch, num_queries, num_classes]
        targets: Target one-hot labels [batch, num_queries, num_classes]
        num_boxes: Normalization factor
        class_counts: Dict mapping class_id to instance count
        class_areas: Dict mapping class_id to average area ratio (area / image_area).
                     If None, uses default nmosv8 statistics.
        mu: Balance coefficient between frequency and area factors.
            mu=0.7: more frequency-based (like traditional CB)
            mu=0.3: more area-based (emphasizes small objects)
            Default: 0.5 (equal balance)
        alpha: Focal loss alpha parameter
        gamma: Focal loss gamma parameter
    
    Returns:
        Scalar loss value
        
    Reference:
        Proposed in this thesis for semiconductor wafer defect detection.
    """
    num_classes = inputs.shape[-1]
    device = inputs.device
    
    # Default area ratios from nmosv8 dataset analysis
    # (average bbox area / image area for each class)
    DEFAULT_AREA_RATIOS = {
        0: 0.0873,   # nmos
        1: 0.0065,   # nmos_number
        2: 0.0064,   # xerror
        3: 0.0007,   # xline
        4: 0.0008,   # xlinec
        5: 0.00046,  # xlinep
        6: 0.0068,   # yerror
        7: 0.0005,   # yline
        8: 0.0006,   # ylinec
        9: 0.00040,  # ylinep
        10: 0.4819,  # dienumber
    }
    
    if class_areas is None:
        class_areas = DEFAULT_AREA_RATIOS
    
    # --- Step 1: Frequency factor ---
    total_count = sum(class_counts.values())
    if total_count == 0:
        total_count = 1
    
    uniform_freq = 1.0 / max(num_classes, 1)
    freq_factors = torch.ones(num_classes, device=device)
    
    for class_id, count in class_counts.items():
        if class_id < num_classes:
            f_c = count / total_count
            if f_c > 0:
                freq_factors[class_id] = uniform_freq / f_c
            else:
                freq_factors[class_id] = 1.0
    
    # Normalize frequency factors to [0, 1]
    max_freq = freq_factors.max()
    if max_freq > 0:
        freq_factors = freq_factors / max_freq
    
    # --- Step 2: Area difficulty factor ---
    area_factors = torch.ones(num_classes, device=device)
    
    for class_id in range(num_classes):
        a_c = class_areas.get(class_id, 0.01)  # default 1% if unknown
        if a_c > 0:
            area_factors[class_id] = math.log(1.0 + 1.0 / a_c)
        else:
            area_factors[class_id] = math.log(1.0 + 1.0 / 0.001)  # very small fallback
    
    # Normalize area factors to [0, 1]
    max_area = area_factors.max()
    if max_area > 0:
        area_factors = area_factors / max_area
    
    # --- Step 3: Combined weight ---
    weights = mu * freq_factors + (1.0 - mu) * area_factors
    
    # --- Step 4: Normalize so mean = 1 ---
    weights = num_classes * weights / weights.sum()
    
    # --- Step 5: Standard Focal Loss with AFB weights ---
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma
    
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        focal_weight = alpha_t * focal_weight
    
    # Apply AFB weights per class
    weight_expanded = weights.view(1, 1, -1)
    loss = ce_loss * focal_weight * weight_expanded
    
    return loss.mean(1).sum() / num_boxes


# Utility function to get loss function by name
def get_loss_function(loss_type: str):
    """
    Get loss function by name.
    
    Args:
        loss_type: One of 'focal', 'class_balanced', 'class_weighted', 'equalization', 'afb_fl'
    
    Returns:
        Loss function reference
    """
    loss_functions = {
        'focal': None,  # Use default sigmoid_focal_loss in lwdetr.py
        'class_balanced': class_balanced_focal_loss,
        'class_weighted': class_weighted_focal_loss,
        'equalization': equalization_focal_loss,
        'afb_fl': area_frequency_balanced_focal_loss,
    }
    
    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}. "
                        f"Available: {list(loss_functions.keys())}")
    
    return loss_functions[loss_type]
