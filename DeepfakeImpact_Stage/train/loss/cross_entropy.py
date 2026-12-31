"""
Cross-entropy loss functions for classification
"""

import torch
import torch.nn as nn


class CrossEntropyLoss(nn.Module):
    """Standard cross-entropy loss"""
    
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def forward(self, predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(predictions, labels)


class BCELoss(nn.Module):
    """Binary cross-entropy loss"""
    
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()
    
    def forward(self, predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if predictions.dim() > 1:
            predictions = predictions.squeeze(-1)
        labels = labels.float()
        return self.loss_fn(predictions, labels)
