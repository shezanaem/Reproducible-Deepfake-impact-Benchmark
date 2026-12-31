"""
Capsule Loss Function for Deepfake Detection.

Reference:
@inproceedings{nguyen2019capsule,
  title={Capsule-forensics: Using capsule networks to detect forged images and videos},
  author={Nguyen, Huy H and Yamagishi, Junichi and Echizen, Isao},
  booktitle={ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={2307--2311},
  year={2019},
  organization={IEEE}
}
"""

import torch
import torch.nn as nn


class CapsuleLoss(nn.Module):
    """
    Capsule Loss for multi-capsule deepfake detection.
    
    Computes cross entropy loss for each capsule branch and sums them up.
    This encourages all capsule branches to learn discriminative features.
    """
    
    def __init__(self):
        super(CapsuleLoss, self).__init__()
        self.cross_entropy_loss = nn.CrossEntropyLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Computes the capsule loss.

        Args:
            inputs: A PyTorch tensor of size (batch_size, data_out, num_classes) 
                    containing the predicted scores from routing layer.
            targets: A PyTorch tensor of size (batch_size) containing the 
                    ground-truth class indices.

        Returns:
            A scalar tensor representing the capsule loss.
        """
        # Compute the capsule loss for each capsule branch
        # inputs shape: (B, data_out, num_classes) where data_out=4
        loss_t = self.cross_entropy_loss(inputs[:, 0, :], targets)

        for i in range(inputs.size(1) - 1):
            loss_t = loss_t + self.cross_entropy_loss(inputs[:, i+1, :], targets)
        
        return loss_t
