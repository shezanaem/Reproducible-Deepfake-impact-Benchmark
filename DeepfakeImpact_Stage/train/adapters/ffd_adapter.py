"""
FFD Adapter - Face Forensics Detector

This file contains the complete FFD method implementation including:
1. Xception backbone with FFD-specific feature extraction (fea_part1-5)
2. Attention Map modules (RegressionMap, TemplateMap, PCATemplateMap)
3. FFD Adapter for the benchmark framework

Reference:
@inproceedings{dang2020detection,
  title={On the detection of digital face manipulation},
  author={Dang, Hao and Liu, Feng and Stehouwer, Joel and Liu, Xiaoming and Jain, Anil K},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern recognition},
  pages={5781--5790},
  year={2020}
}

GitHub Reference:
https://github.com/JStehouwer/FFD_CVPR2020
"""

import os
import logging
import numpy as np
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from imageio import imread
from torchvision import transforms

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# FFD Adapter
# ============================================================================

@ADAPTER.register_module(module_name='ffd')
class FFDAdapter(BaseAdapter):
    """
    FFD Adapter - Face Forensics Detector implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.with_mask = config['dataset'].get('with_mask', False)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build the FFD model."""
        model_config = config.get('model', {})

        num_classes = model_config.get('num_classes', 2)
        maptype = model_config.get('maptype', 'reg')
        pretrained_path = model_config.get('pretrained', None)

        backbone_config = config.get('backbone_config', {})
        backbone_config['num_classes'] = num_classes

        return FFDModel(
            backbone_config=backbone_config,
            maptype=maptype,
            pretrained_path=pretrained_path
        )

    def build_loss(self, config: Dict[str, Any]) -> Dict[str, nn.Module]:
        """Build loss functions for FFD."""
        loss_config = config.get('loss', {})

        from loss.cross_entropy import CrossEntropyLoss
        from loss.l1_loss import L1Loss

        label_smoothing = loss_config.get('label_smoothing', 0.0)
        cls_loss = CrossEntropyLoss(label_smoothing=label_smoothing)
        mask_loss = L1Loss()

        return {'cls': cls_loss, 'mask': mask_loss}

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        pred, prob, features, mask, vec = self.model(data_dict['image'])

        return {
            'cls': pred,
            'prob': prob,
            'feat': features,
            'mask_pred': mask,
            'vec': vec
        }

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses."""
        label = data_dict['label']
        pred_cls = pred_dict['cls']

        loss_cls = self.loss_func['cls'](pred_cls, label)

        if self.with_mask and 'mask' in data_dict and data_dict['mask'] is not None:
            mask_gt = data_dict['mask']
            pred_mask = pred_dict['mask_pred']

            if pred_mask is not None:
                mask_gt = mask_gt.to(pred_mask.device)
                loss_mask = self.loss_func['mask'](pred_mask, mask_gt)
                loss = loss_cls + loss_mask
                loss_dict = {'overall': loss, 'cls': loss_cls, 'mask': loss_mask}
            else:
                loss = loss_cls
                loss_dict = {'overall': loss, 'cls': loss_cls}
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
# Xception Backbone Components (FFD-specific)
# ============================================================================

class SeparableConv2d(nn.Module):
    """Depthwise Separable Convolution for Xception."""

    def __init__(self, c_in, c_out, ks, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        self.conv1 = nn.Conv2d(c_in, c_in, ks, stride, padding, dilation, groups=c_in, bias=bias)
        self.pointwise = nn.Conv2d(c_in, c_out, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pointwise(x)
        return x


class Block(nn.Module):
    """Xception Block."""

    def __init__(self, c_in, c_out, reps, stride=1, start_with_relu=True, grow_first=True):
        super(Block, self).__init__()

        self.skip = None
        self.skipbn = None
        if c_out != c_in or stride != 1:
            self.skip = nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False)
            self.skipbn = nn.BatchNorm2d(c_out)

        self.relu = nn.ReLU(inplace=True)

        rep = []
        c = c_in
        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(c_in, c_out, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(c_out))
            c = c_out

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(c, c, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(c))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(c_in, c_out, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(c_out))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if stride != 1:
            rep.append(nn.MaxPool2d(3, stride, 1))
        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)
        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp
        x += skip
        return x


# ============================================================================
# Attention Map Modules
# ============================================================================

class RegressionMap(nn.Module):
    """Regression-based attention map module."""

    def __init__(self, c_in):
        super(RegressionMap, self).__init__()
        self.c = SeparableConv2d(c_in, 1, 3, stride=1, padding=1, bias=False)
        self.s = nn.Sigmoid()

    def forward(self, x):
        mask = self.c(x)
        mask = self.s(mask)
        return mask, None


class TemplateMap(nn.Module):
    """Template-based attention map module."""

    def __init__(self, c_in, templates):
        super(TemplateMap, self).__init__()
        self.c = Block(c_in, 364, 2, 2, start_with_relu=True, grow_first=False)
        self.l = nn.Linear(364, 10)
        self.relu = nn.ReLU(inplace=True)
        self.register_buffer('templates', templates)

    def forward(self, x):
        v = self.c(x)
        v = self.relu(v)
        v = F.adaptive_avg_pool2d(v, (1, 1))
        v = v.view(v.size(0), -1)
        v = self.l(v)
        mask = torch.mm(v, self.templates.reshape(10, 361))
        mask = mask.reshape(x.shape[0], 1, 19, 19)
        return mask, v


class PCATemplateMap(nn.Module):
    """PCA template-based attention map module."""

    def __init__(self, templates):
        super(PCATemplateMap, self).__init__()
        self.register_buffer('templates', templates)

    def forward(self, x):
        fe = x.view(x.shape[0], x.shape[1], x.shape[2] * x.shape[3])
        fe = torch.transpose(fe, 1, 2)
        mu = torch.mean(fe, 2, keepdim=True)
        fea_diff = fe - mu

        cov_fea = torch.bmm(fea_diff, torch.transpose(fea_diff, 1, 2))
        B = self.templates.reshape(1, 10, 361).repeat(x.shape[0], 1, 1)
        D = torch.bmm(torch.bmm(B, cov_fea), torch.transpose(B, 1, 2))

        try:
            _, eigen_vector = torch.linalg.eigh(D)
        except AttributeError:
            _, eigen_vector = D.symeig(eigenvectors=True)

        index = torch.tensor([9], device=x.device)
        eigen = torch.index_select(eigen_vector, 2, index)

        v = eigen.squeeze(-1)
        mask = torch.mm(v, self.templates.reshape(10, 361))
        mask = mask.reshape(x.shape[0], 1, 19, 19)
        return mask, v


def get_templates(template_dir: str = None):
    """Load template images for TemplateMap and PCATemplateMap."""
    if template_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        template_dir = os.path.join(current_dir, '..', 'lib', 'component', 'MCT')

    templates_list = []
    for i in range(10):
        template_path = os.path.join(template_dir, f'template{i}.png')
        if os.path.exists(template_path):
            img = imread(template_path)
            templates_list.append(transforms.functional.to_tensor(img)[0:1, 0:19, 0:19])
        else:
            logger.warning(f"Template {i} not found at {template_path}, using zero template")
            templates_list.append(torch.zeros(1, 19, 19))

    templates = torch.stack(templates_list)
    return templates.squeeze(1)


# ============================================================================
# Xception Backbone for FFD
# ============================================================================

class XceptionFFD(nn.Module):
    """Xception backbone adapted for FFD method."""

    def __init__(self, backbone_config):
        super(XceptionFFD, self).__init__()

        self.num_classes = backbone_config.get('num_classes', 2)
        self.mode = backbone_config.get('mode', 'original')
        inc = backbone_config.get('inc', 3)
        dropout = backbone_config.get('dropout', False)

        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)

        self.block4 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)

        self.block8 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)

        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)

        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)

        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)

        self.last_linear = nn.Linear(2048, self.num_classes)
        if dropout:
            self.last_linear = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(2048, self.num_classes)
            )

    def fea_part1(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x

    def fea_part2(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x

    def fea_part3(self, x):
        if self.mode == "shallow_xception":
            return x
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        return x

    def fea_part4(self, x):
        if self.mode == "shallow_xception":
            return self.block12(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        return self.block12(x)

    def fea_part5(self, x):
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.bn4(self.conv4(x))
        return x

    def classifier(self, features):
        x = self.relu(features)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return self.last_linear(x)

    def forward(self, input):
        x = self.fea_part1(input)
        x = self.fea_part2(x)
        x = self.fea_part3(x)
        x = self.fea_part4(x)
        x = self.fea_part5(x)
        out = self.classifier(x)
        return out, x


# ============================================================================
# FFD Model
# ============================================================================

class FFDModel(nn.Module):
    """Complete FFD Model combining Xception backbone and attention maps."""

    def __init__(self, backbone_config: Dict[str, Any], maptype: str = 'reg', 
                 pretrained_path: str = None):
        super(FFDModel, self).__init__()

        self.maptype = maptype
        self.backbone = XceptionFFD(backbone_config)

        if pretrained_path is not None and os.path.exists(pretrained_path):
            self._load_pretrained(pretrained_path)

        templates = get_templates()
        if maptype == 'none':
            self.map = None
        elif maptype == 'reg':
            self.map = RegressionMap(728)
        elif maptype == 'tmp':
            self.map = TemplateMap(728, templates)
        elif maptype == 'pca_tmp':
            self.map = PCATemplateMap(templates)
        else:
            logger.warning(f'Unknown map type: `{maptype}`, using reg')
            self.map = RegressionMap(728)

    def _load_pretrained(self, pretrained_path: str):
        """Load pretrained Xception weights."""
        try:
            try:
                state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            except TypeError:
                state_dict = torch.load(pretrained_path, map_location='cpu')

            for name, weights in state_dict.items():
                if 'pointwise' in name:
                    state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)

            state_dict = {k: v for k, v in state_dict.items() if 'fc' not in k and 'last_linear' not in k}

            missing_keys, unexpected_keys = self.backbone.load_state_dict(state_dict, strict=False)

            print(f'[FFD] Loaded pretrained weights from {pretrained_path}')
            print(f'[FFD] Pretrained keys loaded: {len(state_dict)}')
            if missing_keys:
                print(f'[FFD] Missing keys (expected for new layers): {len(missing_keys)}')
            if unexpected_keys:
                print(f'[FFD] Unexpected keys: {unexpected_keys}')

            logger.info(f'Loaded pretrained Xception weights from {pretrained_path}')
            logger.info(f'Successfully loaded {len(state_dict)} parameter tensors')
        except Exception as e:
            print(f'[FFD] WARNING: Failed to load pretrained weights: {e}')
            logger.warning(f'Failed to load pretrained weights: {e}')

    def features(self, x):
        """Extract features with attention map applied."""
        x = self.backbone.fea_part1(x)
        x = self.backbone.fea_part2(x)
        x = self.backbone.fea_part3(x)

        if self.map is not None:
            mask, vec = self.map(x)
            x = x * mask
        else:
            mask, vec = torch.ones_like(x[:, :1, :, :]), None

        x = self.backbone.fea_part4(x)
        x = self.backbone.fea_part5(x)

        return x, mask, vec

    def forward(self, x):
        """Forward pass."""
        features, mask, vec = self.features(x)
        pred = self.backbone.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return pred, prob, features, mask, vec
