"""
Meso4 Adapter - Self-Contained Implementation (MesoInception4 Architecture)

This file contains the complete Meso4 method implementation including:
1. MesoInception4 backbone network (Inception-style CNN frame-level detector)
2. Meso4 Adapter for the benchmark framework

Uses the MesoInception4 architecture from reference implementation which employs
Inception-style multi-scale convolutions with different dilation rates
for more effective feature extraction compared to the original Meso4.

Reference:
@inproceedings{afchar2018mesonet,
  title={Mesonet: a compact facial video forgery detection network},
  author={Afchar, Darius and Nozick, Vincent and Yamagishi, Junichi and Echizen, Isao},
  booktitle={2018 IEEE international workshop on information forensics and security (WIFS)},
  pages={1--7},
  year={2018},
  organization={IEEE}
}

GitHub Reference:
https://github.com/HongguLiu/MesoNet-Pytorch
"""

import os
import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# Meso4 Adapter
# ============================================================================

@ADAPTER.register_module(module_name='meso4')
class Meso4Adapter(BaseAdapter):
    """
    Meso4 Adapter - Uses MesoInception4 architecture.

    Meso4 is a frame-level method that processes single frames independently.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build MesoInception4 model."""
        model_config = config.get('model', {})

        meso_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
        }

        model = MesoInception4(meso_config)

        pretrained_path = model_config.get('pretrained', None)
        if pretrained_path and os.path.exists(pretrained_path):
            try:
                state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            except TypeError:
                state_dict = torch.load(pretrained_path, map_location='cpu')
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            model.load_state_dict(state_dict, strict=False)
            logger.info(f'Loaded pretrained model from {pretrained_path} successfully.')
        elif pretrained_path:
            logger.warning(f'Pretrained weights not found at: {pretrained_path}')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass for frame-level prediction."""
        features = self.model.features(data_dict['image'])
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
        """Extract test metrics with video-level information."""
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
# MesoInception4 Backbone
# ============================================================================

class MesoInception4(nn.Module):
    """
    MesoInception4 network for deepfake detection.

    Architecture (for 256x256 inputs):
        Input (B, 3, 256, 256)
        -> InceptionLayer1 (multi-scale conv, 11 channels) -> MaxPool2x2 -> (B, 11, 128, 128)
        -> InceptionLayer2 (multi-scale conv, 12 channels) -> MaxPool2x2 -> (B, 12, 64, 64)
        -> Conv5x5 (16 channels) -> BN -> MaxPool2x2 -> (B, 16, 32, 32)
        -> Conv5x5 (16 channels) -> BN -> MaxPool4x4 -> (B, 16, 8, 8)
        -> Flatten -> Dropout -> FC(16*8*8, 16) -> LeakyReLU -> Dropout -> FC(16, num_classes)
    """

    def __init__(self, meso_config):
        super(MesoInception4, self).__init__()
        self.num_classes = meso_config["num_classes"]
        inc = meso_config["inc"]

        # InceptionLayer1: inc -> 11 channels (1 + 4 + 4 + 2)
        self.Incption1_conv1 = nn.Conv2d(inc, 1, 1, padding=0, bias=False)
        self.Incption1_conv2_1 = nn.Conv2d(inc, 4, 1, padding=0, bias=False)
        self.Incption1_conv2_2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.Incption1_conv3_1 = nn.Conv2d(inc, 4, 1, padding=0, bias=False)
        self.Incption1_conv3_2 = nn.Conv2d(4, 4, 3, padding=2, dilation=2, bias=False)
        self.Incption1_conv4_1 = nn.Conv2d(inc, 2, 1, padding=0, bias=False)
        self.Incption1_conv4_2 = nn.Conv2d(2, 2, 3, padding=3, dilation=3, bias=False)
        self.Incption1_bn = nn.BatchNorm2d(11)

        # InceptionLayer2: 11 -> 12 channels (2 + 4 + 4 + 2)
        self.Incption2_conv1 = nn.Conv2d(11, 2, 1, padding=0, bias=False)
        self.Incption2_conv2_1 = nn.Conv2d(11, 4, 1, padding=0, bias=False)
        self.Incption2_conv2_2 = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.Incption2_conv3_1 = nn.Conv2d(11, 4, 1, padding=0, bias=False)
        self.Incption2_conv3_2 = nn.Conv2d(4, 4, 3, padding=2, dilation=2, bias=False)
        self.Incption2_conv4_1 = nn.Conv2d(11, 2, 1, padding=0, bias=False)
        self.Incption2_conv4_2 = nn.Conv2d(2, 2, 3, padding=3, dilation=3, bias=False)
        self.Incption2_bn = nn.BatchNorm2d(12)

        self.conv1 = nn.Conv2d(12, 16, 5, padding=2, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.leakyrelu = nn.LeakyReLU(0.1)
        self.bn1 = nn.BatchNorm2d(16)
        self.maxpooling1 = nn.MaxPool2d(kernel_size=(2, 2))

        self.conv2 = nn.Conv2d(16, 16, 5, padding=2, bias=False)
        self.maxpooling2 = nn.MaxPool2d(kernel_size=(4, 4))

        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(16 * 8 * 8, 16)
        self.fc2 = nn.Linear(16, self.num_classes)

    def InceptionLayer1(self, x):
        x1 = self.Incption1_conv1(x)
        x2 = self.Incption1_conv2_2(self.Incption1_conv2_1(x))
        x3 = self.Incption1_conv3_2(self.Incption1_conv3_1(x))
        x4 = self.Incption1_conv4_2(self.Incption1_conv4_1(x))
        y = torch.cat((x1, x2, x3, x4), dim=1)
        y = self.Incption1_bn(y)
        return self.maxpooling1(y)

    def InceptionLayer2(self, x):
        x1 = self.Incption2_conv1(x)
        x2 = self.Incption2_conv2_2(self.Incption2_conv2_1(x))
        x3 = self.Incption2_conv3_2(self.Incption2_conv3_1(x))
        x4 = self.Incption2_conv4_2(self.Incption2_conv4_1(x))
        y = torch.cat((x1, x2, x3, x4), dim=1)
        y = self.Incption2_bn(y)
        return self.maxpooling1(y)

    def features(self, x):
        x = self.InceptionLayer1(x)
        x = self.InceptionLayer2(x)

        x = self.bn1(self.relu(self.conv1(x)))
        x = self.maxpooling1(x)

        x = self.bn1(self.relu(self.conv2(x)))
        x = self.maxpooling2(x)

        return x.flatten(1)

    def classifier(self, feature):
        out = self.dropout(feature)
        out = self.leakyrelu(self.fc1(out))
        out = self.dropout(out)
        return self.fc2(out)

    def forward(self, x):
        feat = self.features(x)
        out = self.classifier(feat)
        return out, feat
