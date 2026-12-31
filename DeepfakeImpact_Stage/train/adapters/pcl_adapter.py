"""
PCL Adapter - Self-Contained Implementation

Pairwise Consistency Learning (PCL) for Deepfake Detection with Xception backbone.

This file contains the complete PCL method implementation including:
1. Xception_SLADD backbone (shared with SLADD, returns intermediate features)
2. NLBlockND (Non-Local Block for pairwise consistency map)
3. Masks4D (converts binary mask to 4D consistency ground truth)
4. PCL Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{zhao2021learning,
  title={Learning self-consistency for deepfake detection},
  author={Zhao, Tianchen and Xu, Xiang and Xu, Mingze and Ding, Hui and Xiong, Yuanjun and Xia, Wei},
  booktitle={Proceedings of the IEEE/CVF international conference on computer vision},
  pages={15023--15033},
  year={2021}
}
"""

import os
import math
import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# PCL Adapter
# ============================================================================

@ADAPTER.register_module(module_name='pcl')
class PCLAdapter(BaseAdapter):
    """
    PCL Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.PCL = NLBlockND(in_channels=728)
        self.Msk_PCL = transforms.Compose([Masks4D()])
        self.mask_down_sampling = nn.UpsamplingBilinear2d(scale_factor=16 / 256)
        self.criterionBCE = nn.BCELoss()
        self.pcl_loss_weight = config.get('pcl_loss_weight', 1.0)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build Xception_SLADD backbone (shared architecture with SLADD)."""
        model_config = config.get('model', {})
        xception_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
        }
        model = Xception_SLADD(xception_config)

        pretrained_path = model_config.get('pretrained', None)
        if pretrained_path and pretrained_path != 'None' and os.path.exists(pretrained_path):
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
        elif pretrained_path and pretrained_path != 'None':
            logger.warning(f'Pretrained weights not found at: {pretrained_path}')
        else:
            logger.info('No pretrained model.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build main classification loss (cross entropy)."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        Training: Computes classification + PCL consistency map.
        Inference: Only computes classification.
        """
        features, x3 = self.model.features(data_dict['image'])
        if not inference and self.training and 'mask' in data_dict:
            pcl_map = self.PCL(x3)
            pcl_gt_map = self.Msk_PCL(self.mask_down_sampling(data_dict['mask']))
        else:
            pcl_map, pcl_gt_map = None, None

        pred, _ = self.model.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]

        return {
            'cls': pred,
            'prob': prob,
            'feat': features,
            'pcl_map': pcl_map,
            'pcl_gt_map': pcl_gt_map,
        }

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute PCL losses."""
        label = data_dict['label']
        pred = pred_dict['cls']
        det_loss = self.loss_func(pred, label)

        if pred_dict.get('pcl_map') is not None and pred_dict.get('pcl_gt_map') is not None:
            pcl_loss = self.criterionBCE(pred_dict['pcl_map'], pred_dict['pcl_gt_map'])
        else:
            pcl_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        loss = det_loss + self.pcl_loss_weight * pcl_loss
        return loss, {'overall': loss, 'pcl_loss': pcl_loss, 'det_loss': det_loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for MetricsCalculator."""
        label = data_dict['label']
        pred = pred_dict['cls']
        probs = torch.softmax(pred, dim=1)
        preds = torch.argmax(probs, dim=1)

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': label,
            'batch_size': label.size(0),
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
        return ['image', 'label', 'mask']


# ============================================================================
# PCL Components (from reference implementation pcl_xception_detector.py)
# ============================================================================

class Masks4D(object):
    def __call__(self, masks):
        batch_masks = []
        for mask in masks:
            m = mask.squeeze(0)
            h, w = m.shape
            rows = []
            for i in range(h):
                cols = []
                for j in range(w):
                    curr_mask = 1.0 - torch.abs(m[i, j] - m)
                    cols.append(curr_mask)
                rows.append(torch.stack(cols, dim=-1))
            batch_masks.append(torch.stack(rows, dim=-2))
        return torch.stack(batch_masks, dim=0)


class NLBlockND(nn.Module):
    def __init__(self, in_channels=256):
        super(NLBlockND, self).__init__()
        self.in_channels = in_channels
        self.sig = nn.Sigmoid()
        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.in_channels, kernel_size=1)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.in_channels, kernel_size=1)

    def forward(self, x, return_nl_map=False):
        batch_size = x.size(0)
        theta_x = self.theta(x).view(batch_size, self.in_channels, -1).permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.in_channels, -1)

        f = torch.matmul(theta_x, phi_x)
        f_div_c = f / math.sqrt(self.in_channels)
        sig_y = self.sig(f_div_c.permute(0, 2, 1).contiguous())
        final_y = sig_y.view(batch_size, *x.size()[2:], *x.size()[2:])

        if return_nl_map:
            return final_y, sig_y
        return final_y


# ============================================================================
# Xception_SLADD Backbone (from reference implementation xception_sladd.py)
# ============================================================================

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        x = self.conv1(x)
        return self.pointwise(x)


class RegressionMap(nn.Module):
    def __init__(self, c_in):
        super(RegressionMap, self).__init__()
        self.c = SeparableConv2d(c_in, 1, 3, stride=1, padding=1, bias=False)
        self.s = nn.Sigmoid()

    def forward(self, x):
        return self.s(self.c(x))


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super(Block, self).__init__()

        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=False)
        rep = []

        filters = in_filters
        if grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))

        if not start_with_relu:
            rep = rep[1:]
        else:
            rep[0] = nn.ReLU(inplace=False)

        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))
        self.rep = nn.Sequential(*rep)

    def forward(self, inp):
        x = self.rep(inp)
        if self.skip is not None:
            skip = self.skipbn(self.skip(inp))
        else:
            skip = inp
        return x + skip


class Xception_SLADD(nn.Module):
    """
    Xception backbone for PCL and SLADD.
    features() returns (final_features, x3) where x3 is the 728-channel
    feature map after middle flow.
    """

    def __init__(self, config):
        super(Xception_SLADD, self).__init__()
        num_classes = config["num_classes"]
        inc = config["inc"]
        dropout = config["dropout"]

        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=False)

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

        final_channel = 2048
        if dropout:
            self.last_linear = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(final_channel, num_classes),
            )
        else:
            self.last_linear = nn.Linear(final_channel, num_classes)

        self.type_fc = nn.Linear(2048, 5)
        self.mag_fc = nn.Linear(2048, 1)
        self.map = RegressionMap(728)
        self.pecent = 1.0 / 1.5

    def fea_part1(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))

    def fea_part2(self, x):
        return self.block3(self.block2(self.block1(x)))

    def fea_part3(self, x):
        return self.block7(self.block6(self.block5(self.block4(x))))

    def fea_part4(self, x):
        return self.block12(self.block11(self.block10(self.block9(self.block8(x)))))

    def fea_part5(self, x):
        x = self.relu(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

    def features(self, input):
        x = self.fea_part1(input)
        x = self.fea_part2(x)
        x3 = self.fea_part3(x)
        x = self.fea_part4(x3)
        x = self.fea_part5(x)
        return x, x3

    def classifier(self, x):
        x = self.relu(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        return self.last_linear(x), x

    def estimateMap(self, x):
        return self.map(x)

    def forward(self, x):
        x, x3 = self.features(x)
        out, fea = self.classifier(x)
        reg_map = self.estimateMap(x3)
        return out, fea, reg_map
