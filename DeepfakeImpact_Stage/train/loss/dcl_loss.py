"""
DCL Loss - Dual Contrastive Learning Loss

This module contains the loss functions specific to DCL method.
Although DCL's loss computation is integrated within the model,
this module provides a standalone implementation for clarity and modularity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional


class DCLLoss(nn.Module):
    """
    DCL Loss combining Cross-Entropy and MoCo Contrastive Loss.
    
    The loss is computed as:
        loss = alpha * loss_ce + (1 - alpha) * loss_moco
    
    Where:
        - loss_ce: Cross-entropy classification loss
        - loss_moco: MoCo contrastive learning loss (computed in DCL model)
        - alpha: Weight parameter (1.0 in warmup, 0.5 after warmup)
    """
    
    def __init__(self, warmup_epochs: int = 5, current_epoch: int = 0):
        """
        Initialize DCL loss.
        
        Args:
            warmup_epochs (int): Number of warmup epochs
            current_epoch (int): Current training epoch
        """
        super(DCLLoss, self).__init__()
        self.warmup_epochs = warmup_epochs
        self.current_epoch = current_epoch
        self.criterion_ce = nn.CrossEntropyLoss()
    
    def forward(self, 
                cls_output: torch.Tensor, 
                labels: torch.Tensor,
                loss_moco: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute DCL loss.
        
        Args:
            cls_output (torch.Tensor): Classification output (B, num_classes)
            labels (torch.Tensor): Ground truth labels (B,)
            loss_moco (torch.Tensor): MoCo contrastive loss from DCL model
            
        Returns:
            dict: Dictionary containing:
                - 'overall': Overall loss
                - 'ce': Cross-entropy loss
                - 'moco': MoCo contrastive loss
        """
        # Compute cross-entropy loss
        loss_ce = self.criterion_ce(cls_output, labels)
        
        # If no MoCo loss provided, return only CE loss
        if loss_moco is None:
            return {
                'overall': loss_ce,
                'ce': loss_ce,
                'moco': torch.tensor(0.0).to(loss_ce.device)
            }
        
        # Compute alpha based on warmup
        alpha = 1.0 if self.current_epoch < self.warmup_epochs else 0.5
        
        # Combine losses
        loss_overall = alpha * loss_ce + (1 - alpha) * loss_moco
        
        return {
            'overall': loss_overall,
            'ce': loss_ce,
            'moco': loss_moco
        }
    
    def set_epoch(self, epoch: int):
        """Set current epoch for warmup schedule."""
        self.current_epoch = epoch


class IntraInstanceLoss(nn.Module):
    """
    Intra-Instance Loss for DCL.
    
    This loss encourages features from the same instance (real parts of fake images
    and genuine real images) to be similar, while pushing apart features from
    different instances (fake parts vs real parts).
    
    Note: This is computed inside the DCL model when masks are available.
    """
    
    def __init__(self, temperature: float = 0.07):
        """
        Initialize intra-instance loss.
        
        Args:
            temperature (float): Temperature for softmax
        """
        super(IntraInstanceLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, 
                real_feat: torch.Tensor,
                real_part_feat: torch.Tensor,
                fake_part_feat: torch.Tensor) -> torch.Tensor:
        """
        Compute intra-instance loss.
        
        Args:
            real_feat: Features from real images (N, C, H*W)
            real_part_feat: Features from real parts of fake images (M, C, H*W)
            fake_part_feat: Features from fake parts of fake images (M, C, H*W)
            
        Returns:
            torch.Tensor: Intra-instance loss
        """
        # Compute similarities for real images
        sim_positive1 = torch.bmm(
            real_feat.permute(0, 2, 1), 
            real_feat
        ).view(real_feat.shape[0], -1)
        
        # Compute similarities for real parts
        sim_positive2 = torch.bmm(
            real_part_feat.permute(0, 2, 1),
            real_part_feat
        ).view(real_part_feat.shape[0], -1)
        
        # Compute similarities between fake and real parts
        sim_negative = torch.bmm(
            fake_part_feat.permute(0, 2, 1),
            real_part_feat
        ).view(fake_part_feat.shape[0], -1)
        
        # Apply temperature
        sim_positive1 = sim_positive1 / self.temperature
        sim_positive2 = sim_positive2 / self.temperature
        sim_negative = sim_negative / self.temperature
        
        # Compute losses
        l_real_sim1 = torch.sum(torch.exp(sim_positive1), dim=1)
        l_real_sim2 = torch.sum(torch.exp(sim_positive2), dim=1)
        l_negative_sim = torch.sum(torch.exp(sim_negative), dim=1)
        
        loss_real_intra = -torch.log(torch.sum(l_real_sim1))
        loss_fake_intra = -torch.log(
            torch.sum(l_real_sim2) / (torch.sum(l_negative_sim) + torch.sum(l_real_sim2))
        )
        
        # Combine with weights
        loss = loss_fake_intra + 0.01 * loss_real_intra
        
        return loss


class InterInstanceLoss(nn.Module):
    """
    Inter-Instance Loss for DCL.
    
    This is the standard MoCo contrastive loss that pulls together features
    from the same class and pushes apart features from different classes.
    
    Note: This is computed inside the DCL model using queues.
    """
    
    def __init__(self, temperature: float = 0.07):
        """
        Initialize inter-instance loss.
        
        Args:
            temperature (float): Temperature for softmax
        """
        super(InterInstanceLoss, self).__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self,
                pos_logits: torch.Tensor,
                neg_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute inter-instance contrastive loss.
        
        Args:
            pos_logits: Positive pair logits (N, 1)
            neg_logits: Negative pair logits (N, K)
            
        Returns:
            torch.Tensor: Contrastive loss
        """
        # Scale by temperature
        pos_logits = pos_logits / self.temperature
        neg_logits = neg_logits / self.temperature
        
        # Concatenate positive and negative logits
        logits = torch.cat([pos_logits, neg_logits], dim=1)
        
        # Labels are always 0 (positive pair is first)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        
        # Compute cross-entropy
        loss = self.criterion(logits, labels)
        
        return loss


def create_dcl_loss(config: Dict[str, Any]) -> DCLLoss:
    """
    Factory function to create DCL loss.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        DCLLoss: DCL loss function
    """
    training_config = config.get('training', {})
    warmup_epochs = training_config.get('warmup_epochs', 5)
    
    return DCLLoss(warmup_epochs=warmup_epochs)


__all__ = [
    'DCLLoss',
    'IntraInstanceLoss', 
    'InterInstanceLoss',
    'create_dcl_loss'
]
