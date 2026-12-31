"""
Region Independent Loss for Multi-Attention Deepfake Detection.

Original implementation from reference implementation (Kangran ZHAO et al.)
Adapted for Gen_Deepfake Benchmark.

Reference:
@INPROCEEDINGS{9577592,
  author={Zhao, Hanqing and Wei, Tianyi and Zhou, Wenbo and Zhang, Weiming and Chen, Dongdong and Yu, Nenghai},
  booktitle={2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  title={Multi-attentional Deepfake Detection},
  year={2021},
  pages={2185-2194},
  doi={10.1109/CVPR46437.2021.00222}
}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Attention Pooling module used in Region Independent Loss."""
    def __init__(self):
        super().__init__()

    def forward(self, features, attentions, norm=2):
        feature_size = features.size()[-2:]
        attention_size = attentions.size()[-2:]
        if feature_size != attention_size:
            attentions = F.interpolate(attentions, size=feature_size, mode='bilinear', align_corners=True)
        if len(features.shape) == 4:
            feature_matrix = torch.einsum('imjk,injk->imn', attentions, features)
        else:
            feature_matrix = torch.einsum('imjk,imnjk->imn', attentions, features)
        if norm == 1:
            w = torch.sum(attentions + 1e-8, dim=(2, 3)).unsqueeze(-1)
            feature_matrix /= w
        elif norm == 2:
            feature_matrix = F.normalize(feature_matrix, p=2, dim=-1)
        return feature_matrix


class RegionIndependentLoss(nn.Module):
    """
    Region Independent Loss for Multi-Attention method.
    
    Encourages attention maps to focus on different face regions
    through intra-class compactness and inter-class separability.
    
    Args:
        M (int): Number of attention maps
        N (int): Feature dimension for centers
        alpha (float): Learning rate for feature center update
        alpha_decay (float): Decay rate for alpha
        decay_batch (int): Number of batches per decay step
        inter_margin (float): Margin for inter-class loss
        intra_margin (list): Margins for intra-class loss [real_margin, fake_margin]
    """
    def __init__(self, M, N, alpha, alpha_decay, decay_batch, inter_margin, intra_margin):
        super().__init__()
        feature_centers = torch.zeros(M, N)
        self.register_buffer("feature_centers", feature_centers)
        self.alpha = alpha
        self.alpha_decay = alpha_decay
        self.decay_batch = decay_batch
        self.batch_cnt = 0
        self.inter_margin = inter_margin
        intra_margin = torch.Tensor(intra_margin)
        self.register_buffer("intra_margin", intra_margin)
        self.atp = AttentionPooling()

    def forward(self, feature_maps_d, attention_maps, labels):
        B, N, H, W = feature_maps_d.size()
        B, M, AH, AW = attention_maps.size()
        if AH != H or AW != W:
            attention_maps = F.interpolate(attention_maps, (H, W), mode='bilinear', align_corners=True)
        feature_matrix = self.atp(feature_maps_d, attention_maps)

        # Calculate new feature centers
        feature_centers = self.feature_centers.detach()
        new_feature_centers = feature_centers + self.alpha * torch.mean(feature_matrix - feature_centers, dim=0)
        new_feature_centers = new_feature_centers.detach()
        with torch.no_grad():
            self.feature_centers = new_feature_centers

        # Calculate intra-class loss
        intra_margins = torch.gather(self.intra_margin.repeat(B, 1), dim=1, index=labels.unsqueeze(1))
        intra_class_loss = torch.mean(F.relu(torch.norm(feature_matrix - new_feature_centers, dim=-1) - intra_margins))

        # Calculate inter-class loss
        inter_class_loss = 0
        for i in range(M):
            for j in range(i + 1, M):
                inter_class_loss += F.relu(
                    self.inter_margin - torch.dist(new_feature_centers[i], new_feature_centers[j]), inplace=False)
        inter_class_loss = inter_class_loss / M / self.alpha

        # Count batch for alpha decay
        self.batch_cnt += 1
        if self.batch_cnt % self.decay_batch == 0:
            self.alpha *= self.alpha_decay

        return inter_class_loss + intra_class_loss
