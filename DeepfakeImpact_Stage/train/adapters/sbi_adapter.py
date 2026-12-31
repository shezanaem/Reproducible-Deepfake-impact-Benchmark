"""
SBI Adapter - Self-Blended Images for Deepfake Detection

This adapter integrates the SBI (Self-Blended Images) method into the
Gen_Deepfake Benchmark framework.

SBI is a frame-level method that uses EfficientNet-B4 as backbone.
Key features:
- Training uses ONLY real images; fake samples are generated on-the-fly
  via self-blending in the dataset
- Uses 3-class output (original design) but only class 1's softmax
  probability is used as fake score
- Frame-level prediction; video-level metrics computed by aggregation

Reference:
@inproceedings{shiohara2022detecting,
  title={Detecting deepfakes with self-blended images},
  author={Shiohara, Kaede and Yamasaki, Toshihiko},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision
             and Pattern Recognition},
  pages={18720--18729},
  year={2022}
}
"""

import os
import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


@ADAPTER.register_module(module_name='sbi')
class SBIAdapter(BaseAdapter):
    """
    SBI Adapter for deepfake detection.

    Uses EfficientNet-B4 backbone (shared from backbone/efficientnet.py).
    Frame-level binary classification with 3-class output head
    (original SBI design).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build EfficientNet-B4 model for SBI.

        SBI uses num_classes=3 (original design) but only takes
        softmax[:, 1] as fake probability.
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
            'num_classes': model_config.get('num_classes', 3),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
            'mode': model_config.get('mode', 'Original'),
            'pretrained': pretrained_path,
        }

        if auto_download and not pretrained_path:
            from efficientnet_pytorch import EfficientNet as EFN
            logger.info('Auto-downloading EfficientNet-B4 ImageNet pretrained weights...')
            backbone_config['pretrained'] = None
            model = EfficientNetB4(backbone_config)
            pretrained_model = EFN.from_pretrained('efficientnet-b4')
            pretrained_state = pretrained_model.state_dict()
            model_state = model.efficientnet.state_dict()
            pretrained_state = {
                k: v for k, v in pretrained_state.items()
                if k in model_state and v.shape == model_state[k].shape
            }
            model.efficientnet.load_state_dict(pretrained_state, strict=False)
            logger.info(f'Loaded {len(pretrained_state)}/{len(model_state)} pretrained parameters via auto-download.')
        else:
            model = EfficientNetB4(backbone_config)
            if pretrained_path:
                logger.info(f'Loaded pretrained model from: {pretrained_path}')
            else:
                logger.info('No pretrained model. Training from scratch.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function. SBI uses cross entropy loss."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass for SBI.

        Pipeline:
            image [B, 3, H, W]
            -> EfficientNet-B4 features -> [B, 1792, 8, 8]
            -> classifier -> [B, 3] logits
            -> softmax[:, 1] -> fake probability
        """
        features = self.model.features(data_dict['image'])
        pred = self.model.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': features}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute cross entropy loss."""
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        return loss, {'overall': loss, 'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Compute training metrics."""
        fake_prob = pred_dict['prob']
        probs = torch.stack([1.0 - fake_prob, fake_prob], dim=1)
        preds = torch.argmax(probs, dim=1)
        labels = data_dict['label']
        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Compute test metrics with video name and method info."""
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)
        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']
        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Keys that need to be moved to GPU."""
        return ['image', 'label']
