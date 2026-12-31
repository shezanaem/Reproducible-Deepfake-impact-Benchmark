"""
Base evaluation metrics for deepfake detection methods

Contains common metrics: Accuracy, AUC, EER, AP, etc.
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, roc_curve
from typing import Dict, List, Optional


def compute_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute accuracy"""
    if predictions.dim() > 1:
        pred_labels = torch.argmax(predictions, dim=1)
    else:
        pred_labels = (predictions > 0.5).long()
    
    correct = (pred_labels == labels).sum().item()
    total = labels.size(0)
    return correct / total if total > 0 else 0.0


def compute_auc(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute AUC (Area Under Curve)"""
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    
    if predictions.ndim > 1 and predictions.shape[1] == 2:
        pred_probs = predictions[:, 1]
    else:
        pred_probs = predictions
    
    if len(np.unique(labels)) < 2:
        return 0.0
    
    try:
        auc = roc_auc_score(labels, pred_probs)
        return auc
    except Exception as e:
        print(f"Error computing AUC: {e}")
        return 0.0


def compute_eer(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute EER (Equal Error Rate)"""
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    
    if predictions.ndim > 1 and predictions.shape[1] == 2:
        pred_probs = predictions[:, 1]
    else:
        pred_probs = predictions
    
    if len(np.unique(labels)) < 2:
        return 0.5
    
    try:
        fpr, tpr, thresholds = roc_curve(labels, pred_probs, pos_label=1)
        fnr = 1 - tpr
        eer_threshold = thresholds[np.nanargmin(np.absolute(fnr - fpr))]
        eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
        return eer
    except Exception as e:
        print(f"Error computing EER: {e}")
        return 0.5


def compute_ap(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute AP (Average Precision)"""
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    
    if predictions.ndim > 1 and predictions.shape[1] == 2:
        pred_probs = predictions[:, 1]
    else:
        pred_probs = predictions
    
    if len(np.unique(labels)) < 2:
        return 0.0
    
    try:
        ap = average_precision_score(labels, pred_probs)
        return ap
    except Exception as e:
        print(f"Error computing AP: {e}")
        return 0.0


def compute_base_metrics(predictions: torch.Tensor, 
                         labels: torch.Tensor,
                         metrics: List[str] = ['acc', 'auc', 'eer', 'ap']) -> Dict[str, float]:
    """
    Compute base evaluation metrics.
    
    Args:
        predictions: prediction probabilities (B, num_classes)  (B,)
        labels: ground truth labels (B,)
        metrics: list of metrics to compute
        
    Returns:
        dict: metric name to value dict
    """
    results = {}
    
    metric_functions = {
        'acc': compute_accuracy,
        'auc': compute_auc,
        'eer': compute_eer,
        'ap': compute_ap,
    }
    
    for metric_name in metrics:
        if metric_name in metric_functions:
            results[metric_name] = metric_functions[metric_name](predictions, labels)
        else:
            print(f"Warning: Unknown metric '{metric_name}'")
    
    return results


def aggregate_video_predictions(frame_preds: torch.Tensor,
                                video_ids: List[str],
                                method: str = 'mean') -> Dict[str, torch.Tensor]:
    """
    Aggregate frame-level predictions to video-level.
    
    Args:
        frame_preds: frame-level predictions (N, num_classes)
        video_ids: video ID list (N,)
        method: aggregation method ('mean', 'max', 'vote')
        
    Returns:
        dict: video ID to prediction dict
    """
    video_preds = {}
    unique_videos = list(set(video_ids))
    
    for video_id in unique_videos:
        # Get all frame predictions for this video
        mask = [vid == video_id for vid in video_ids]
        vid_frame_preds = frame_preds[mask]
        
        if method == 'mean':
            video_pred = vid_frame_preds.mean(dim=0)
        elif method == 'max':
            video_pred = vid_frame_preds.max(dim=0)[0]
        elif method == 'vote':
            pred_labels = vid_frame_preds.argmax(dim=1)
            video_pred = torch.bincount(pred_labels).argmax()
            # Convert back to probability form
            num_classes = frame_preds.shape[1]
            video_pred_onehot = torch.zeros(num_classes)
            video_pred_onehot[video_pred] = 1.0
            video_pred = video_pred_onehot
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        video_preds[video_id] = video_pred
    
    return video_preds
