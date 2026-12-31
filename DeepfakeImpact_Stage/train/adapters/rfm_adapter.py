"""
RFM Adapter - Representative Forgery Mining for Fake Face Detection

This file contains the RFM method implementation including:
1. RFM Adapter for the benchmark framework
2. FAM (Forgery Attention Map) computation
3. RFM augmentation (masking salient forgery regions during training)

The Xception backbone is reused from xceptionnet_adapter.py.

Reference:
@inproceedings{wang2021representative,
  title={Representative forgery mining for fake face detection},
  author={Wang, Chengrui and Deng, Weihong},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={14923--14932},
  year={2021}
}
"""

import os
import logging
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .base_adapter import BaseAdapter
from .registry import ADAPTER

# Reuse Xception backbone from xceptionnet_adapter (same architecture)
from .xceptionnet_adapter import SeparableConv2d, Block, Xception

logger = logging.getLogger(__name__)


@ADAPTER.register_module(module_name='rfm')
class RFMAdapter(BaseAdapter):
    """
    RFM Adapter - Representative Forgery Mining.

    Frame-level method that uses XceptionNet backbone with FAM-based
    augmentation. During training, it computes a Forgery Attention Map (FAM)
    to identify the most salient forgery regions, then masks them to force
    the model to learn from less obvious forgery cues.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build Xception model and load pretrained weights."""
        model_config = config.get('model', {})

        xception_config = {
            'mode': model_config.get('mode', 'original'),
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
        }

        model = Xception(xception_config)

        pretrained_path = model_config.get('pretrained', None)
        if pretrained_path and os.path.exists(pretrained_path):
            try:
                state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            except TypeError:
                state_dict = torch.load(pretrained_path, map_location='cpu')
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            for name, weights in list(state_dict.items()):
                if 'pointwise' in name and weights.ndim == 2:
                    state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
            state_dict = {k: v for k, v in state_dict.items() if 'fc' not in k}
            model.load_state_dict(state_dict, strict=False)
            logger.info('Loaded pretrained model successfully.')
        elif pretrained_path:
            logger.warning(f'Pretrained weights not found at: {pretrained_path}')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def cal_fam(self, inputs):
        """
        Compute Forgery Attention Map (FAM).

        Uses gradient-based saliency on the backbone's output logits w.r.t.
        the input pixels, then takes absolute value and max across channels.
        """
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad()

        inp = inputs.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            output = self.model(inp)
            logits = output[1] if isinstance(output, (tuple, list)) else output
            target = logits[:, 1] - logits[:, 0]
            target.backward(torch.ones_like(target))

        fam = torch.abs(inp.grad).max(dim=1, keepdim=True)[0]
        self.model.zero_grad()
        if was_training:
            self.model.train()
        return fam

    def apply_rfm_augmentation(self, data):
        """
        Apply RFM augmentation: mask the most salient forgery regions.
        """
        was_training = self.model.training
        fam = self.cal_fam(data)
        imgmask = torch.ones_like(fam)
        _, _, imgh, imgw = data.shape

        for i in range(len(fam)):
            maxind = np.argsort(fam[i].detach().cpu().numpy().flatten())[::-1]
            pointcnt = 0
            for pointind in maxind:
                pointx = int(pointind // imgw)
                pointy = int(pointind % imgw)

                if imgmask[i, 0, pointx, pointy] == 1:
                    maskh = random.randint(1, min(120, imgh))
                    maskw = random.randint(1, min(120, imgw))

                    sh = random.randint(1, maskh)
                    sw = random.randint(1, maskw)

                    top = max(pointx - sh, 0)
                    bot = min(pointx + (maskh - sh), imgh)
                    lef = max(pointy - sw, 0)
                    rig = min(pointy + (maskw - sw), imgw)

                    imgmask[i, :, top:bot, lef:rig] = 0.0

                    pointcnt += 1
                    if pointcnt >= 3:
                        break

        augmented = imgmask * data + (1.0 - imgmask) * (torch.rand_like(data) * 2.0 - 1.0)
        if was_training:
            self.model.train()
        return augmented

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass with RFM augmentation during training.
        """
        images = data_dict['image']
        if not inference and self.training:
            images = self.apply_rfm_augmentation(images)

        features = self.model.features(images)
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
        """Extract training metrics for MetricsCalculator."""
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
