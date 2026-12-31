"""
Patch Consistency Loss for UIA-ViT.

This loss enforces consistency patterns in the attention maps:
- For real samples: all patches should have uniform consistency
- For fake samples: patches are divided into real-like and fake-like groups
  based on Mahalanobis distance, and consistency is enforced within/across groups

Reference:
@inproceedings{zhuang2020UIA,
  title={UIA-ViT: Unsupervised Inconsistency-Aware Method based on Vision Transformer 
         for Face Forgery Detection},
  author={Zhuang, Wanyi and Chu, Qi and Tan, Zhentao and Liu, Qiankun and Yuan, Haojie 
          and Miao, Changtao and Luo, Zixiang and Yu, Nenghai},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022},
}

Codes are based on GitHub repo https://github.com/wany0824/UIA-ViT
"""

import torch
import torch.nn as nn


def mahalanobis_distance(values: torch.Tensor, mean: torch.Tensor, inv_covariance: torch.Tensor) -> torch.Tensor:
    """Compute the batched mahalanobis distance.

    values is a batch of feature vectors.
    mean is either the mean of the distribution to compare, or a second
    batch of feature vectors.
    inv_covariance is the inverse covariance of the target distribution.
    """
    assert values.dim() == 2
    assert 1 <= mean.dim() <= 2
    assert inv_covariance.dim() == 2
    assert values.shape[1] == mean.shape[-1]
    assert mean.shape[-1] == inv_covariance.shape[0]
    assert inv_covariance.shape[0] == inv_covariance.shape[1]

    if mean.dim() == 1:  # Distribution mean.
        mean = mean.unsqueeze(0)
    x_mu = values - mean  # batch x features
    # Same as dist = x_mu.t() * inv_covariance * x_mu batch wise
    dist = torch.einsum("im,mn,in->i", x_mu, inv_covariance, x_mu)

    return dist.sqrt()


class PatchConsistencyLoss(nn.Module):
    """
    Patch Consistency Loss for UIA-ViT.
    
    Enforces attention consistency patterns between patches based on
    their real/fake classification via Mahalanobis distance.
    """
    def __init__(self, c_real, c_fake, c_cross):
        super().__init__()
        self.c_real = c_real
        self.c_fake = c_fake
        self.c_cross = c_cross

    def forward(self, attention_map_real, attention_map_fake, feature_patch, real_feature_mean, real_inv_covariance,
                fake_feature_mean, fake_inv_covariance, labels):
        # calculate mahalanobis distance
        B, H, W, C = feature_patch.size()
        device = feature_patch.device
        dist_real = mahalanobis_distance(feature_patch.reshape(B * H * W, C), real_feature_mean.to(device),
                                         real_inv_covariance.to(device))
        dist_fake = mahalanobis_distance(feature_patch.reshape(B * H * W, C), fake_feature_mean.to(device),
                                         fake_inv_covariance.to(device))
        fake_indices = torch.where(labels == 1.0)[0]
        index_map = torch.relu(dist_real - dist_fake).reshape((B, H, W))[fake_indices, :]

        # loss for real samples
        if attention_map_real.shape[0] == 0:
            loss_real = 0
        else:
            B, PP, PP = attention_map_real.shape
            device = attention_map_real.device
            c_matrix = (1 - self.c_real) * torch.eye(PP, device=device) + self.c_real * torch.ones(PP, device=device)
            c_matrix = c_matrix.expand(B, -1, -1)
            loss_real = torch.sum(torch.abs(attention_map_real - c_matrix)) / (B * (PP * PP - PP))

        if attention_map_fake.shape[0] == 0:
            loss_fake = 0
        else:
            B, PP, PP = attention_map_fake.shape
            # Vectorized c_matrix construction.
            # The original Python loop iterated over CUDA tensors, forcing a
            # GPU→CPU synchronization on every element (196 × B_fake times per
            # batch).  This single change eliminates thousands of sync points
            # and speeds up PCL computation by ~1000×.
            device = attention_map_fake.device
            index_flat = index_map.reshape(B, -1)                  # (B, PP)
            mask_fake_patch = (index_flat > 0).float()             # (B, PP)
            mask_real_patch = (index_flat <= 0).float()            # (B, PP)

            # Outer products: (B, PP, 1) * (B, 1, PP) -> (B, PP, PP)
            outer_fake = mask_fake_patch.unsqueeze(2) * mask_fake_patch.unsqueeze(1)
            outer_real = mask_real_patch.unsqueeze(2) * mask_real_patch.unsqueeze(1)

            c_matrix = (self.c_fake * outer_fake
                        + self.c_real * outer_real
                        + self.c_cross * (1 - outer_fake - outer_real))

            loss_fake = torch.sum(torch.abs(attention_map_fake - c_matrix)) / (B * (PP * PP - PP))

        return loss_real + loss_fake
