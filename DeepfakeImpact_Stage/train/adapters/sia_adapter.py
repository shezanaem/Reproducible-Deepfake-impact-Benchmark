"""
SIA Adapter - Self-Contained Implementation

An information theoretic approach for attention-driven face forgery detection.

This file contains the complete SIA method implementation including:
1. SAIA_conv (Self-Attention Information-theoretic Attention convolution)
2. SIA Model wrapper (custom feature extraction with EfficientNet-B4 backbone)
3. SIA Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{sun2022information,
  title={An information theoretic approach for attention-driven face forgery detection},
  author={Sun, Ke and Liu, Hong and Yao, Taiping and Sun, Xiaoshuai and Chen, Shen and Ding, Shouhong and Ji, Rongrong},
  booktitle={European Conference on Computer Vision},
  pages={111--127},
  year={2022},
  organization={Springer}
}
"""

import os
import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# SIA Adapter
# ============================================================================

@ADAPTER.register_module(module_name='sia')
class SIAAdapter(BaseAdapter):
    """
    SIA Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build SIA model with EfficientNet-B4 backbone and SAIA attention modules.
        """
        from backbone.efficientnet import EfficientNetB4

        model_config = config.get('model', {})
        pretrained_path = model_config.get('pretrained', None)

        auto_download = (pretrained_path == 'auto')
        if auto_download:
            pretrained_path = None

        if pretrained_path and not os.path.isabs(pretrained_path):
            from utils import find_project_root
            project_root = find_project_root()
            pretrained_path = os.path.join(project_root, pretrained_path)

        if pretrained_path and not os.path.exists(pretrained_path):
            logger.warning(f'Pretrained weights not found at: {pretrained_path}. Training from scratch.')
            pretrained_path = None

        backbone_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
            'mode': model_config.get('mode', 'Original'),
            'pretrained': pretrained_path,
        }

        if auto_download and not pretrained_path:
            from efficientnet_pytorch import EfficientNet as EFN
            logger.info('Auto-downloading EfficientNet-B4 ImageNet pretrained weights...')
            backbone_config['pretrained'] = None
            backbone = EfficientNetB4(backbone_config)
            pretrained_model = EFN.from_pretrained('efficientnet-b4')
            pretrained_state = pretrained_model.state_dict()
            model_state = backbone.efficientnet.state_dict()
            matched_state = {
                k: v for k, v in pretrained_state.items()
                if k in model_state and v.shape == model_state[k].shape
            }
            backbone.efficientnet.load_state_dict(matched_state, strict=False)
            logger.info(f'Loaded {len(matched_state)}/{len(model_state)} pretrained parameters via auto-download.')
        else:
            backbone = EfficientNetB4(backbone_config)
            if pretrained_path:
                logger.info(f'Loaded pretrained model from: {pretrained_path}')
            else:
                logger.info('No pretrained model. Training from scratch.')

        return SIA_Model(backbone)

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function using the framework's loss factory."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass of SIA.
        """
        features = self.model.extract_features(data_dict['image'])
        pred = self.model.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': features}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses."""
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        return loss, {'overall': loss, 'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        probs = torch.softmax(pred_dict['cls'], dim=1)
        preds = torch.argmax(probs, dim=1)
        labels = data_dict['label']
        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with additional video-level info."""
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
        return ['image', 'label']


# ============================================================================
# SIA Model
# ============================================================================

class SIA_Model(nn.Module):
    """
    SIA Model - wraps EfficientNet-B4 backbone with SAIA attention modules.
    """

    def __init__(self, backbone):
        super(SIA_Model, self).__init__()
        self.backbone = backbone

        self.att0conv = SAIA_conv(24, kernel_size=3, isspace=True, ischannel=True)
        self.att1conv = SAIA_conv(32, kernel_size=3, isspace=True, ischannel=True)
        self.att2conv = SAIA_conv(56, kernel_size=3, isspace=True, ischannel=True)
        self.att3conv = SAIA_conv(112, kernel_size=3, isspace=True, ischannel=True)
        self.att4conv = SAIA_conv(160, kernel_size=3, isspace=True, ischannel=True)
        self.att5conv = SAIA_conv(272, kernel_size=3, isspace=False, ischannel=True)
        self.att6conv = SAIA_conv(448, kernel_size=3, isspace=False, ischannel=True)

        self.avgpool1 = nn.AdaptiveMaxPool2d((32, 32))
        self.avgpool2 = nn.AdaptiveMaxPool2d((16, 16))

        self.conv1 = nn.Sequential(
            nn.Conv2d(32, 56, 1, 1, 0),
            nn.BatchNorm2d(56),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 160, 1, 1, 0),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(56, 160, 1, 1, 0),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
        )

        self.linear = nn.Linear(1792, 1)

    def classifier(self, features):
        """Classification head - delegates to backbone's classifier."""
        return self.backbone.classifier(features)

    def extract_features(self, inputs):
        """Extract features through EfficientNet-B4 with SAIA residuals."""
        x = self.backbone.efficientnet._conv_stem(inputs)
        x = self.backbone.efficientnet._bn0(x)
        x = self.backbone.efficientnet._swish(x)

        for idx in range(0, 6):
            x = self.backbone.efficientnet._blocks[idx](x)

        x, att1 = self.att1conv(x)
        res12 = self.avgpool1(self.conv1(att1))
        res14 = self.avgpool2(self.conv2(att1))

        for idx in range(6, 10):
            x = self.backbone.efficientnet._blocks[idx](x)

        x, att2 = self.att2conv(x + res12)
        res24 = self.avgpool2(self.conv3(att2))

        for idx in range(10, 22):
            x = self.backbone.efficientnet._blocks[idx](x)

        x, _ = self.att4conv(x + res24 + res14)

        for idx in range(22, 32):
            x = self.backbone.efficientnet._blocks[idx](x)

        x = self.backbone.efficientnet._swish(
            self.backbone.efficientnet._bn1(self.backbone.efficientnet._conv_head(x))
        )
        return x

    def forward(self, inputs):
        features = self.extract_features(inputs)
        return self.classifier(features)


# ============================================================================
# SAIA_conv Module
# ============================================================================

class SAIA_conv(nn.Module):
    def __init__(self, outdim, kernel_size=3, padding=1, isspace=True, ischannel=True):
        super(SAIA_conv, self).__init__()

        self.drop_rate = 0.3
        self.temperature = 0.03
        self.band_width = 1.0

        self.isspace = isspace
        self.ischannel = ischannel
        self.outdim = outdim

        kernel = torch.ones((outdim, 1, kernel_size, kernel_size))
        self.weight = nn.Parameter(data=kernel, requires_grad=False)
        kernel2 = torch.ones((outdim, 1, 1, 1)) * (kernel_size * kernel_size)
        self.weight2 = nn.Parameter(data=kernel2, requires_grad=False)
        self.pad = padding
        self.channel_range = 5

    def forward(self, x):
        batch_size, num_channel, h_dis, w_dis = x.shape
        with torch.no_grad():
            x1 = F.conv2d(x, self.weight, padding=self.pad, groups=self.outdim)
            x2 = F.conv2d(x, self.weight2, padding=0, groups=self.outdim)
            intra_distance = torch.abs(x2 - x1)

            pad_x = torch.cat([x, x[:, :self.channel_range + 1, :, :]], dim=1)
            distances = [
                x - pad_x[:, i:num_channel + i, :, :]
                for i in range(1, self.channel_range + 1)
            ]
            distance = torch.cat(distances, dim=1).view(
                batch_size, -1, self.channel_range, h_dis, w_dis
            ).sum(dim=2)
            inter_distance = torch.abs(distance.view(batch_size, -1, h_dis, w_dis))
            att = intra_distance + 0.5 * inter_distance

        out_x = x
        if self.ischannel:
            denom_c = distance_channel_mean = att.mean().clamp_min(1e-8)
            distance_channel = torch.exp(-att / denom_c / (2.0 * self.band_width ** 2))
            distance_channel = -torch.log(distance_channel + 0.1)
            channel_attention = torch.mean(distance_channel.view(batch_size, self.outdim, -1), dim=2)
            channel_attention = channel_attention.view(batch_size, -1, 1, 1) + 1.0
            out_x = out_x * channel_attention.expand_as(out_x)

        if self.isspace:
            denom_s = att.mean().clamp_min(1e-8)
            space_attention = att / denom_s / (2.0 * self.band_width ** 2)
            out_x = (torch.sigmoid(space_attention) + 1.0) * out_x
            return out_x, space_attention

        return out_x, out_x
