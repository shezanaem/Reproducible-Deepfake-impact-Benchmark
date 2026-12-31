"""
EfficientNet Adapter - EfficientNet-B4 for Deepfake Detection.

This adapter integrates the EfficientNet-B4 backbone from reference implementation into
the Gen_Deepfake Benchmark framework.

Original paper:
@inproceedings{tan2019efficientnet,
  title={Efficientnet: Rethinking model scaling for convolutional neural networks},
  author={Tan, Mingxing and Le, Quoc},
  booktitle={International conference on machine learning},
  pages={6105--6114},
  year={2019},
  organization={PMLR}
}

This is a frame-level method: each frame is processed independently.
Forward pass:
  image [B, 3, 256, 256]
  -> EfficientNet-B4 extract_features -> [B, 1792, 8, 8]
  -> AdaptiveAvgPool2d -> [B, 1792]
  -> Linear(1792, 2) -> [B, 2] logits
  -> softmax -> prob
"""

import os
import logging
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


@ADAPTER.register_module(module_name='efficientnet')
class EfficientNetAdapter(BaseAdapter):
    """
    EfficientNet Adapter for deepfake detection.

    Uses EfficientNet-B4 backbone from efficientnet_pytorch package.
    Frame-level binary classification (real vs fake).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build EfficientNet-B4 model.

        Supports three pretrained modes via config['model']['pretrained']:
- null/None: Train from scratch (random initialization)
- 'auto': Auto-download ImageNet pretrained weights from efficientnet_pytorch
- '/path/to/weights.pth': Load from local file
        """
        from backbone.efficientnet import EfficientNetB4

        model_config = config.get('model', {})
        pretrained_path = model_config.get('pretrained', None)

        if pretrained_path == 'auto':
            pretrained_path = None
            auto_download = True
        else:
            auto_download = False

        if pretrained_path and not os.path.isabs(pretrained_path):
            from utils import find_project_root
            project_root = find_project_root()
            pretrained_path = os.path.join(project_root, pretrained_path)

        if pretrained_path and not os.path.exists(pretrained_path):
            logger.warning(f'Pretrained weights not found at: {pretrained_path}. '
                          f'Training from scratch.')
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
            model = EfficientNetB4(backbone_config)
            pretrained_model = EFN.from_pretrained('efficientnet-b4')
            pretrained_state = pretrained_model.state_dict()
            model_state = model.efficientnet.state_dict()
            pretrained_state = {k: v for k, v in pretrained_state.items() 
                              if k in model_state and v.shape == model_state[k].shape}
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
        """Build loss function using the framework's loss factory."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        features = self.model.features(data_dict['image'])
        pred = self.model.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        pred_dict = {'cls': pred, 'prob': prob, 'feat': features}
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses."""
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        overall_loss = loss
        loss_dict = {'overall': overall_loss, 'cls': loss}
        return overall_loss, loss_dict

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
