"""
LocalR Adapter - Local Relation Learning for Face Forgery Detection

Self-contained implementation based on LRL detector.
Uses dual-branch EfficientNet-B4 for RGB and frequency domain features,
with RFAM fusion, decoder for mask prediction, and local relation learning.

Reference:
@inproceedings{chen2021local,
  title={Local relation learning for face forgery detection},
  author={Chen, Shen and Yao, Taiping and Chen, Yang and Ding, Shouhong and Li, Jilin and Ji, Rongrong},
  booktitle={Proceedings of the AAAI conference on artificial intelligence},
  volume={35},
  number={2},
  pages={1081--1088},
  year={2021}
}
"""

import os
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout2d, UpsamplingBilinear2d
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# LocalR Adapter
# ============================================================================

@ADAPTER.register_module(module_name='localr')
class LocalRAdapter(BaseAdapter):
    """
    LocalR (LRL) Adapter - Local Relation Learning for Face Forgery Detection.

    Uses dual-branch EfficientNet-B4 backbone:
- RGB branch: processes RGB images
- IDCT branch: processes high-frequency DCT components

    Frame-level binary classification with auxiliary segmentation and
    similarity losses.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build the LocalR model."""
        model_config = config.get('model', {})
        pretrained_path = model_config.get('pretrained', None)

        auto_download = False
        if pretrained_path == 'auto':
            pretrained_path = None
            auto_download = True

        if pretrained_path and pretrained_path not in ('null', 'None'):
            if not os.path.isabs(pretrained_path):
                from utils import find_project_root
                project_root = find_project_root()
                pretrained_path = os.path.join(project_root, pretrained_path)
            if not os.path.exists(pretrained_path):
                logger.warning(f'Pretrained weights not found: {pretrained_path}. Training from scratch.')
                pretrained_path = None
        elif pretrained_path in ('null', 'None'):
            pretrained_path = None

        backbone_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', 0.3),
            'mode': model_config.get('mode', 'Original'),
            'pretrained': pretrained_path,
        }

        if auto_download and not pretrained_path:
            from efficientnet_pytorch import EfficientNet as EFN
            logger.info('Auto-downloading EfficientNet-B4 ImageNet pretrained weights for LocalR...')
            backbone_config['pretrained'] = None
            model = LocalRModel(backbone_config)
            pretrained_model = EFN.from_pretrained('efficientnet-b4')
            pretrained_state = pretrained_model.state_dict()
            for encoder in [model.encoder_rgb, model.encoder_idct]:
                model_state = encoder.efficientnet.state_dict()
                matched = {k: v for k, v in pretrained_state.items()
                           if k in model_state and v.shape == model_state[k].shape}
                encoder.efficientnet.load_state_dict(matched, strict=False)
            logger.info('Loaded pretrained EfficientNet-B4 weights via auto-download into both branches.')
        else:
            model = LocalRModel(backbone_config)
            if pretrained_path:
                logger.info(f'Built LocalR model with pretrained EfficientNet from: {pretrained_path}')
            else:
                logger.info('Built LocalR model without pretrained weights.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        return self.model(data_dict, inference=inference)

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses (CE + segmentation + similarity)."""
        label = data_dict['label']
        masks = data_dict['mask']
        pred_mask = pred_dict['mask_pred']
        sim = pred_dict['sim']
        sim_gt = self._get_similaritys(masks.squeeze(1), n=4, m=4).to(label.device)
        pred = pred_dict['cls']

        sim_loss = self.model.sim_loss(sim, sim_gt)
        seg_loss = self.model.seg_loss(pred_mask, masks)
        ce_loss = self.loss_func(pred, label)
        loss = sim_loss + seg_loss + ce_loss

        loss_dict = {
            'overall': loss,
            'sim_loss': sim_loss,
            'seg_loss': seg_loss,
            'ce_loss': ce_loss,
        }
        return loss, loss_dict

    def _get_similaritys(self, masks, n=9, m=9):
        """Compute similarity matrices from masks."""
        similaritys = []
        for i in range(len(masks)):
            ratios = [y.float().mean() for x in torch.chunk(masks[i], n, dim=0) for y in torch.chunk(x, m, dim=1)]
            ratios = torch.tensor(ratios).view(-1, 1)
            similarity = 1 - torch.norm(ratios[:, None] - ratios, dim=2, p=2)
            similaritys.append(similarity)
        return torch.stack(similaritys)

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        probs = torch.softmax(pred_dict['cls'], dim=1)
        preds = torch.argmax(probs, dim=1)
        labels = data_dict['label']
        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with video-level info."""
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)
        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']
        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Return keys that need to be moved to device."""
        return ['image', 'label', 'idct', 'mask']


# ============================================================================
# LocalR Model (LRL core model)
# ============================================================================

class LocalRModel(nn.Module):
    """
    Local Relation Learning model.

    Dual-branch architecture with EfficientNet-B4 for RGB and IDCT,
    RFAM for feature fusion, Decoder for mask prediction,
    and local relation feature processing for classification.
    """

    def __init__(self, backbone_config):
        super().__init__()
        from backbone.efficientnet import EfficientNetB4

        self.encoder_rgb = EfficientNetB4(backbone_config)
        self.encoder_idct = EfficientNetB4(backbone_config)
        self.encoder_idct.efficientnet._conv_stem = nn.Conv2d(1, 48, kernel_size=3, stride=2, bias=False)

        self.feature_adjust1 = nn.Upsample(scale_factor=0.25)
        self.feature_adjust2 = nn.Upsample(scale_factor=0.5)

        self.decoder = Decoder(decoder_filters=[64, 128, 256, 256],
                               filters=[48, 40, 64, 176, 2008])

        self.rfam1 = RFAM(56)
        self.rfam2 = RFAM(160)
        self.rfam3 = RFAM(1792)

        self.final = nn.Conv2d(64, out_channels=1, kernel_size=1, bias=False)

        self.overall_classifier = nn.Sequential(
            nn.Linear(240, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

        self.seg_loss = nn.BCELoss()
        self.sim_loss = nn.MSELoss()

    def features(self, data_dict: dict) -> torch.Tensor:
        """Extract fused features from RGB and IDCT branches."""
        rgb = data_dict['image']
        idct = data_dict['idct']

        rgb1 = self.encoder_rgb.block_part1(rgb)
        idct1 = self.encoder_idct.block_part1(idct)
        rgb1, idct1 = self.rfam1(rgb1, idct1)
        featuremap_low = rgb1 + idct1

        rgb2 = self.encoder_rgb.block_part2(rgb1)
        idct2 = self.encoder_idct.block_part2(idct1)
        rgb2, idct2 = self.rfam2(rgb2, idct2)
        featuremap_mid = rgb2 + idct2

        rgb3 = self.encoder_rgb.block_part3(rgb2)
        idct3 = self.encoder_idct.block_part3(idct2)
        rgb3, idct3 = self.rfam3(rgb3, idct3)
        featuremap_high = rgb3 + idct3

        f1 = self.feature_adjust1(featuremap_low)
        f2 = self.feature_adjust2(featuremap_mid)
        f3 = featuremap_high
        return torch.cat((f1, f2, f3), dim=1)

    def feature_process(self, feature):
        """Process features for local relation learning."""
        w = F.unfold(feature, kernel_size=2, stride=2, padding=0).permute(0, 2, 1)
        w_normed = w / (w * w).sum(dim=2, keepdim=True).sqrt()
        B, K = w.shape[:2]
        sim = torch.einsum('bij,bjk->bik', w_normed, w_normed.permute(0, 2, 1))
        sim = (sim + 1) / 2
        eye_mask = (torch.eye(K, device=feature.device) != 1).unsqueeze(0).expand(B, K, K)
        sim_mask = torch.masked_select(sim, eye_mask).view(B, K, -1)
        x = sim_mask.view(B, -1)
        return x, sim

    def forward(self, data_dict: dict, inference=False) -> dict:
        """Forward pass."""
        features = self.features(data_dict)
        features_processed, sim = self.feature_process(features)
        pred_raw = self.overall_classifier(features_processed)

        mask = self.final(self.decoder([features]))
        mask = torch.sigmoid(mask)
        if pred_raw.size(1) > 2:
            pred = torch.stack([pred_raw[:, 0], torch.sum(pred_raw[:, 1:], dim=1)], dim=1)
        else:
            pred = pred_raw
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred_raw, 'prob': prob, 'feat': features, 'mask_pred': mask, 'sim': sim}


# ============================================================================
# LRL Components
# ============================================================================

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)


class ConcatBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, dec, enc=None):
        return self.seq(dec)


class Decoder(nn.Module):
    def __init__(self, decoder_filters, filters, upsample_filters=None,
                 decoder_block=DecoderBlock, bottleneck=ConcatBottleneck, dropout=0):
        super().__init__()
        self.decoder_filters = decoder_filters
        self.filters = filters
        self.decoder_block = decoder_block
        self.decoder_stages = nn.ModuleList([self._get_decoder(idx) for idx in range(0, len(decoder_filters))])
        self.bottlenecks = nn.ModuleList([bottleneck(f, f)
                                          for i, f in enumerate(reversed(decoder_filters))])
        self.dropout = Dropout2d(dropout) if dropout > 0 else None
        if upsample_filters:
            self.last_block = decoder_block(decoder_filters[0], out_channels=upsample_filters)
        else:
            self.last_block = UpsamplingBilinear2d(scale_factor=2)

    def forward(self, encoder_results: list):
        x = encoder_results[0]
        for idx, bottleneck in enumerate(self.bottlenecks):
            rev_idx = -(idx + 1)
            x = self.decoder_stages[rev_idx](x)
            x = bottleneck(x)
        if self.last_block:
            x = self.last_block(x)
        if self.dropout:
            x = self.dropout(x)
        return x

    def _get_decoder(self, layer):
        idx = layer + 1
        in_channels = self.filters[idx] if idx == len(self.decoder_filters) else self.decoder_filters[idx]
        return self.decoder_block(in_channels, self.decoder_filters[max(layer, 0)])


class RFAM(nn.Module):
    def __init__(self, features):
        super(RFAM, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(features * 2, features, 1),
            nn.BatchNorm2d(features),
            nn.ReLU(),
            nn.Conv2d(features, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2):
        U = torch.cat((x1, x2), dim=1)
        A = self.attention(U)
        A1 = A[:, 0, ...].unsqueeze(1).contiguous()
        A2 = A[:, 1, ...].unsqueeze(1).contiguous()
        return x1 * A1, x2 * A2
