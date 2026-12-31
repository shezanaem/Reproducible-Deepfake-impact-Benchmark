"""
Consistency Loss for Core method.

Reference:
@inproceedings{ni2022core,
  title={Core: Consistent representation learning for face forgery detection},
  author={Ni, Yunsheng and Meng, Depu and Yu, Changqian and Quan, Chengbin and Ren, Dongchun and Zhao, Youjian},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={12--21},
  year={2022}
}
"""

import torch
import torch.nn as nn


class ConsistencyLoss(nn.Module):
    """
    Consistency Loss (Cosine-based) for Core method.
    
    Combines:
    1. CrossEntropy loss for classification
    2. MSE loss for feature consistency between paired samples
    
    The consistency loss encourages features from the same batch to be similar,
    which helps learn more discriminative representations.
    """
    
    def __init__(self, consistency_rate=1.0):
        """
        Initialize consistency loss.
        
        Args:
            consistency_rate (float): Weight for consistency term (default: 1.0)
        """
        super(ConsistencyLoss, self).__init__()
        self.loss_fn = nn.CrossEntropyLoss()
        self.mse_fn = nn.MSELoss()
        self.consistency_rate = consistency_rate
    
    def forward(self, feat, inputs, targets):
        """
        Compute consistency loss.
        
        Args:
            feat (torch.Tensor): Normalized features from backbone (B, C)
            inputs (torch.Tensor): Classification logits (B, num_classes)
            targets (torch.Tensor): Ground truth labels (B,)
            
        Returns:
            torch.Tensor: Total loss
        """
        # Normalize features
        feat = nn.functional.normalize(feat, dim=1)
        
        # Split features into two halves
        feat_0 = feat[:int(feat.size(0)/2), :]
        feat_1 = feat[int(feat.size(0)/2): 2*int(feat.size(0)/2), :]
        
        # Compute cosine similarity
        cos = torch.einsum('nc,nc->n', [feat_0, feat_1]).unsqueeze(-1)
        
        # Target: all pairs should be similar (cosine similarity = 1)
        labels = torch.ones((cos.shape[0], 1), dtype=torch.float, requires_grad=False)
        if feat.is_cuda:
            labels = labels.cuda()
        
        # Total loss = consistency_rate * MSE(cos, 1) + CrossEntropy
        loss = self.consistency_rate * self.mse_fn(cos, labels) + self.loss_fn(inputs, targets)
        
        return loss


def create_consistency_loss(config: dict) -> nn.Module:
    """
    Factory function to create consistency loss from config.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        ConsistencyLoss: Loss function instance
    """
    loss_config = config.get('loss', {})
    consistency_rate = loss_config.get('consistency_rate', 1.0)
    return ConsistencyLoss(consistency_rate=consistency_rate)
