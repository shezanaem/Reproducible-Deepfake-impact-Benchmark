"""
L1 Loss function for FFD and other methods requiring pixel-wise loss.

Used in FFD for attention map supervision.
"""

import torch
import torch.nn as nn


class L1Loss(nn.Module):
    """L1 (Mean Absolute Error) Loss function."""
    
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.L1Loss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute L1 loss.
        
        Args:
            predictions: Predicted tensor
            targets: Target tensor
            
        Returns:
            L1 loss value
        """
        return self.loss_fn(predictions, targets)


class MSELoss(nn.Module):
    """MSE (Mean Squared Error) Loss function."""
    
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.MSELoss()
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute MSE loss.
        
        Args:
            predictions: Predicted tensor
            targets: Target tensor
            
        Returns:
            MSE loss value
        """
        return self.loss_fn(predictions, targets)
