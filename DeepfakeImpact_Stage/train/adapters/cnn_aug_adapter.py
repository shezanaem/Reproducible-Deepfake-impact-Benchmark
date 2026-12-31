"""
CNN-Aug Adapter - ResNet34 for Deepfake Detection

This adapter integrates the ResNet34 backbone from reference implementation into
the Gen_Deepfake Benchmark framework.

Original paper:
@inproceedings{wang2020cnn,
  title={CNN-generated images are surprisingly easy to spot... for now},
  author={Wang, Sheng-Yu and Wang, Oliver and Zhang, Richard and Owens, Andrew and Efros, Alexei A},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={8695--8704},
  year={2020}
}

This is a frame-level method: each frame is processed independently.
Forward pass:
  image [B, 3, 256, 256]
  -> ResNet34 features (conv layers) -> [B, 512, 8, 8]
  -> AdaptiveAvgPool2d -> [B, 512]
  -> Linear(512, 2) -> [B, 2] logits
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


@ADAPTER.register_module(module_name='cnn_aug')
class CNNAugAdapter(BaseAdapter):
    """
    CNN-Aug Adapter (ResNet34) for deepfake detection.

    Uses ResNet34 backbone for frame-level binary classification (real vs fake).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build ResNet34 model.

        Supports pretrained modes via config['model']['pretrained']:
- null/None: Use torchvision's default ImageNet pretrained weights
- '/path/to/weights.pth': Load from local file
        """
        from backbone.resnet34 import ResNet34

        model_config = config.get('model', {})
        pretrained_path = model_config.get('pretrained', None)

        # Resolve pretrained path relative to project root if it's a relative path
        if pretrained_path and not os.path.isabs(pretrained_path):
            from utils import find_project_root
            project_root = find_project_root()
            pretrained_path = os.path.join(project_root, pretrained_path)

        # Validate pretrained file exists
        if pretrained_path and not os.path.exists(pretrained_path):
            logger.warning(f'Pretrained weights not found at: {pretrained_path}. '
                          f'Using torchvision default pretrained weights.')
            pretrained_path = None

        # Build backbone config matching original format
        backbone_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'mode': model_config.get('mode', 'Original'),
        }

        model = ResNet34(backbone_config)

        # Load pretrained weights if specified (from local file)
        if pretrained_path:
            state_dict = torch.load(pretrained_path, map_location='cpu')
            # The pretrained file (resnet34-b627a593.pth) contains ImageNet weights
            # We need to remap keys to match our backbone structure: 'resnet.' prefix
            # Filter out fc weights since we have our own classifier
            new_state_dict = {}
            for k, v in state_dict.items():
                if 'fc' not in k:
                    new_state_dict['resnet.' + k] = v
            model.load_state_dict(new_state_dict, strict=False)
            logger.info(f'Loaded pretrained model from: {pretrained_path}')
        else:
            logger.info('Using torchvision default pretrained ResNet34 weights.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            data_dict: Dictionary containing:
- 'image': torch.Tensor of shape (B, C, H, W)
- 'label': torch.Tensor of shape (B,)
            inference: If True, in inference mode

        Returns:
            Dictionary containing:
- 'cls': class logits (B, num_classes)
- 'prob': probability of being fake (B,)
- 'feat': extracted features
        """
        # get the features by backbone
        features = self.model.features(data_dict['image'])
        # get the prediction by classifier
        pred = self.model.classifier(features)
        # get the probability of the pred
        prob = torch.softmax(pred, dim=1)[:, 1]
        # build the prediction dict for each output
        pred_dict = {'cls': pred, 'prob': prob, 'feat': features}
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute losses.

        Args:
            data_dict: Data dictionary with 'label'
            pred_dict: Prediction dictionary from forward()

        Returns:
            tuple: (overall_loss, loss_dict)
        """
        label = data_dict['label']
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        overall_loss = loss
        loss_dict = {'overall': overall_loss, 'cls': loss}
        return overall_loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract training metrics.

        Returns predictions, probabilities, and labels for MetricsCalculator.
        """
        probs = torch.softmax(pred_dict['cls'], dim=1)  # (B, num_classes)
        preds = torch.argmax(probs, dim=1)  # (B,)
        labels = data_dict['label']

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract test metrics with video-level information.
        """
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)

        # Add video-level information for aggregation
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
