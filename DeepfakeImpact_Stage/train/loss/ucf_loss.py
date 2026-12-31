"""
UCF Loss Functions.

Implements the loss functions used in UCF method:
1. ContrastiveRegularizationLoss - contrastive loss between common and specific features
2. L1Loss - reconstruction loss
"""

import random
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F


def swap_spe_features(type_list, value_list):
    """
    Swap specific features based on their types.
    
    Used in contrastive loss to create negative pairs.
    """
    type_list = type_list.cpu().numpy().tolist()
    # get index
    index_list = list(range(len(type_list)))

    # init a dict, where its key is the type and value is the index
    spe_dict = defaultdict(list)

    # do for-loop to get spe dict
    for i, one_type in enumerate(type_list):
        spe_dict[one_type].append(index_list[i])

    # shuffle the value list of each key
    for keys in spe_dict.keys():
        random.shuffle(spe_dict[keys])
    
    # generate a new index list for the value list
    new_index_list = []
    for one_type in type_list:
        value = spe_dict[one_type].pop()
        new_index_list.append(value)

    # swap the value_list by new_index_list
    value_list_new = value_list[new_index_list]

    return value_list_new


class ContrastiveRegularizationLoss(nn.Module):
    """
    Contrastive Regularization Loss for UCF.
    
    Ensures common features are shared across forgery types
    and specific features are unique to each forgery type.
    """
    
    def __init__(self, margin=3.0):
        super().__init__()
        self.margin = margin
    
    def contrastive_loss(self, anchor, positive, negative):
        """Compute contrastive loss."""
        dist_pos = F.pairwise_distance(anchor, positive)
        dist_neg = F.pairwise_distance(anchor, negative)
        # Compute loss as the distance between anchor and negative minus the distance between anchor and positive
        loss = torch.mean(torch.clamp(dist_pos - dist_neg + self.margin, min=0.0))
        return loss

    def forward(self, common, specific, spe_label):
        """
        Compute contrastive regularization loss.
        
        Args:
            common: Common features (B, D)
            specific: Specific features (B, D)
            spe_label: Specific labels (B,)
        
        Returns:
            loss: Contrastive regularization loss
        """
        # prepare
        bs = common.shape[0]
        real_common, fake_common = common.chunk(2)
        
        ### common real
        idx_list = list(range(0, bs//2))
        random.shuffle(idx_list)
        real_common_anchor = common[idx_list]
        
        ### common fake
        idx_list = list(range(bs//2, bs))
        random.shuffle(idx_list)
        fake_common_anchor = common[idx_list]
        
        ### specific
        specific_anchor = swap_spe_features(spe_label, specific)
        real_specific_anchor, fake_specific_anchor = specific_anchor.chunk(2)
        real_specific, fake_specific = specific.chunk(2)

        # Compute the contrastive loss of common between real and fake
        loss_realcommon = self.contrastive_loss(real_common, real_common_anchor, fake_common_anchor)
        loss_fakecommon = self.contrastive_loss(fake_common, fake_common_anchor, real_common_anchor)

        # Compute the contrastive loss of specific between real and fake
        loss_realspecific = self.contrastive_loss(real_specific, real_specific_anchor, fake_specific_anchor)
        loss_fakespecific = self.contrastive_loss(fake_specific, fake_specific_anchor, real_specific_anchor)

        # Compute the final loss as the sum of all contrastive losses
        loss = loss_realcommon + loss_fakecommon + loss_fakespecific + loss_realspecific
        return loss


class L1Loss(nn.Module):
    """L1 Loss for reconstruction."""
    
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.L1Loss()

    def forward(self, inputs, targets):
        """
        Compute L1 loss.
        
        Args:
            inputs: Reconstructed images
            targets: Target images
        
        Returns:
            loss: L1 loss
        """
        loss = self.loss_fn(inputs, targets)
        return loss


class UCFLoss(nn.Module):
    """
    Combined loss for UCF method.
    
    Combines:
    - Classification loss (common features)
    - Classification loss (specific features)
    - Reconstruction loss
    - Contrastive regularization loss
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        # Build component losses
        self.cls_loss = nn.CrossEntropyLoss()
        self.spe_loss = nn.CrossEntropyLoss()
        self.rec_loss = L1Loss()
        self.con_loss = ContrastiveRegularizationLoss(margin=3.0)
        
        # Store as dict for compatibility with UCF adapter
        self.loss_dict = {
            'cls': self.cls_loss,
            'spe': self.spe_loss,
            'rec': self.rec_loss,
            'con': self.con_loss
        }
    
    def __getitem__(self, key):
        """Allow dict-like access."""
        return self.loss_dict[key]
    
    def forward(self, pred, label):
        """
        Simple forward for compatibility with get_loss_function.
        Only used in test mode.
        """
        return self.cls_loss(pred, label)


def create_ucf_loss(config: dict):
    """
    Factory function to create UCF loss.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        UCFLoss: UCF loss function
    """
    return UCFLoss(config)
