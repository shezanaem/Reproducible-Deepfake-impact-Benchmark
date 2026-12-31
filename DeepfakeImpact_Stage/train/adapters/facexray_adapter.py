"""
FaceXray Adapter - Self-Contained Implementation

This file contains the complete Face X-ray method implementation including:
1. HRNet-W48 backbone (from backbone/cls_hrnet.py)
2. Post-processing layers (mask prediction)
3. Classification head
4. FaceXray Adapter for the benchmark framework

Reference:
@inproceedings{li2020face,
  title={Face x-ray for more general face forgery detection},
  author={Li, Lingzhi and Bao, Jianmin and Zhang, Ting and Yang, Hao and Chen, Dong and Wen, Fang and Guo, Baining},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={5001--5010},
  year={2020}
}
"""

import os
import logging
import numpy as np
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# FaceXray Adapter
# ============================================================================

@ADAPTER.register_module(module_name='facexray')
class FaceXrayAdapter(BaseAdapter):
    """
    FaceXray Adapter - Face X-ray for More General Face Forgery Detection.
    """

    def __init__(self, config: Dict[str, Any]):
        self.with_mask = config['dataset'].get('with_mask', False)
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build the FaceXray model (HRNet backbone + post-process + FC)."""
        model_config = config.get('model', {})

        num_class = model_config.get('num_class', 2)
        pretrained_path = model_config.get('pretrained', None)
        resolution = config['dataset'].get('resolution', 256)

        return FaceXrayModel(
            num_class=num_class,
            pretrained_path=pretrained_path,
            resolution=resolution
        )

    def build_loss(self, config: Dict[str, Any]) -> Dict[str, nn.Module]:
        """Build loss functions for FaceXray."""
        from loss.cross_entropy import CrossEntropyLoss

        loss_config = config.get('loss', {})
        label_smoothing = loss_config.get('label_smoothing', 0.0)

        cls_loss = CrossEntropyLoss(label_smoothing=label_smoothing)
        mask_loss = nn.MSELoss()

        return {'cls': cls_loss, 'mask': mask_loss}

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        return self.model(data_dict['image'])

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses following the original FaceXray paper."""
        label = data_dict['label']
        mask_gt = data_dict.get('mask', None)

        pred_cls = pred_dict['cls']
        pred_mask = pred_dict['mask_pred']

        loss_cls = self.loss_func['cls'](pred_cls, label)

        if mask_gt is not None:
            mask_gt = mask_gt.to(pred_mask.device)
            loss_mask = F.mse_loss(pred_mask.squeeze(1).float(), mask_gt.squeeze(1).float())
            loss = loss_cls + 1000. * loss_mask
            loss_dict = {'overall': loss, 'mask': loss_mask, 'cls': loss_cls}
        else:
            loss = loss_cls
            loss_dict = {'overall': loss, 'cls': loss_cls}

        return loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        prob = pred_dict['prob']
        labels = data_dict['label']

        if isinstance(prob, torch.Tensor):
            prob = prob.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        predictions = (prob >= 0.5).astype(np.int32)

        return {
            'predictions': predictions,
            'probabilities': prob,
            'labels': labels,
            'batch_size': len(labels)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract testing metrics."""
        metrics = self.get_train_metrics(data_dict, pred_dict)

        if 'video_name' in data_dict:
            metrics['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics['methods'] = data_dict['method']

        return metrics

    def get_device_keys(self) -> List[str]:
        """Return list of keys that need to be moved to device."""
        keys = ['image', 'label']
        if self.with_mask:
            keys.append('mask')
        return keys


# ============================================================================
# FaceXray Model
# ============================================================================

class FaceXrayModel(nn.Module):
    """
    Face X-ray Model using HRNet-W48 backbone, mask head, and FC classifier.
    """

    def __init__(self, num_class: int = 2, pretrained_path: str = None, resolution: int = 256):
        super().__init__()
        self.num_class = num_class
        self.resolution = resolution

        self.backbone = self._build_backbone(pretrained_path)

        self.post_process = nn.Sequential(
            nn.Conv2d(in_channels=720, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.Upsample(size=(resolution, resolution), mode='bilinear', align_corners=True),
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 128, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, num_class),
        )

    def _build_backbone(self, pretrained_path: str = None):
        """Build HRNet-W48 backbone."""
        from backbone.cls_hrnet import get_cls_net, HRNET_W48_CONFIG

        convnet = get_cls_net(HRNET_W48_CONFIG)

        if pretrained_path is not None and os.path.exists(pretrained_path):
            saved = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            convnet.load_state_dict(saved, False)
            print(f'Loaded HRNet pretrained weights from: {pretrained_path}')
        elif pretrained_path is not None:
            print(f'Warning: HRNet pretrained weights not found at: {pretrained_path}')
            print('Training HRNet from scratch.')
        else:
            print('No pretrained weights specified. Training HRNet from scratch.')

        return convnet

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        features = self.backbone.features(x)
        mask = self.post_process(features)
        feat = F.adaptive_avg_pool2d(mask, 128).view(mask.size(0), -1)
        score = self.fc(feat)
        prob = torch.softmax(score, dim=1)[:, 1]

        return {
            'cls': score,
            'prob': prob,
            'feat': feat,
            'mask_pred': mask
        }
