"""
SRM Adapter - Self-Contained Implementation

This file contains the complete SRM method implementation including:
1. Xception backbone (with fea_partX methods for SRM's dual-branch architecture)
2. SRM-specific modules (SRMConv2d, DualCrossModalAttention, FeatureFusionModule, etc.)
3. SRM Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{luo2021generalizing,
  title={Generalizing face forgery detection with high-frequency features},
  author={Luo, Yuchen and Zhang, Yong and Yan, Junchi and Liu, Wei},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={16317--16326},
  year={2021}
}
"""

import os
import numbers
import math
import logging
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# SRM Adapter
# ============================================================================

@ADAPTER.register_module(module_name='srm')
class SRMAdapter(BaseAdapter):
    """
    SRM Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build SRM model with dual Xception backbones and SRM modules."""
        model_config = config.get('model', {})

        backbone_config = config.get('backbone_config', {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
            'mode': model_config.get('mode', 'original'),
        })

        model = SRMModel(backbone_config)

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
            model.backbone_rgb.load_state_dict(state_dict, strict=False)
            model.backbone_srm.load_state_dict(state_dict, strict=False)
            logger.info('Loaded pretrained weights from %s', pretrained_path)
        elif pretrained_path:
            logger.warning('Pretrained weights not found at: %s', pretrained_path)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build AM-Softmax loss function (or configured fallback) for SRM."""
        loss_config = config.get('loss', {})
        loss_type = loss_config.get('type', 'am_softmax')

        if loss_type == 'am_softmax':
            from loss import AMSoftmaxLoss
            return AMSoftmaxLoss(
                gamma=loss_config.get('gamma', 0.0),
                m=loss_config.get('m', 0.45),
                s=loss_config.get('s', 30),
                t=loss_config.get('t', 1.0),
            )
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass through dual-stream RGB + SRM Xception model."""
        features = self.model.features(data_dict)
        pred = self.model.classifier(features)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': features}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute classification loss."""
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
        """Extract test metrics with optional video-level information."""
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
# SRM Model (wraps dual backbones + SRM modules)
# ============================================================================

class SRMModel(nn.Module):
    """
    SRM Model combining dual Xception backbones with SRM high-frequency
    filtering, cross-modal attention, and feature fusion.
    """

    def __init__(self, backbone_config):
        super(SRMModel, self).__init__()

        self.backbone_rgb = Xception(backbone_config)
        self.backbone_srm = Xception(backbone_config)

        self.noise = GaussianNoise(clip=1)
        self.blur = GaussianSmoothing(channels=3, kernel_size=7, sigma=0.8)
        self.srm_conv0 = SRMConv2d_simple(inc=3)
        self.srm_conv1 = SRMConv2d_Separate(32, 32)
        self.srm_conv2 = SRMConv2d_Separate(64, 64)
        self.relu = nn.ReLU(inplace=True)
        self.att_map = None
        self.srm_sa = SRMPixelAttention(3)
        self.srm_sa_post = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dual_cma0 = DualCrossModalAttention(in_dim=728)
        self.dual_cma1 = DualCrossModalAttention(in_dim=728)
        self.fusion = FeatureFusionModule()

    def features(self, data_dict: dict) -> torch.Tensor:
        x = data_dict['image']
        srm = self.srm_conv0(x)

        x = self.backbone_rgb.fea_part1_0(x)
        y = self.relu(self.backbone_srm.fea_part1_0(srm) + self.srm_conv1(x))

        x = self.backbone_rgb.fea_part1_1(x)
        y = self.relu(self.backbone_srm.fea_part1_1(y) + self.srm_conv2(x))

        self.att_map = self.srm_sa(srm)
        att_resized = F.interpolate(self.att_map, size=x.shape[-2:], mode='bilinear', align_corners=False)
        x = self.srm_sa_post(x * att_resized + x)

        x = self.backbone_rgb.fea_part2(x)
        y = self.backbone_srm.fea_part2(y)

        x, y = self.dual_cma0(x, y)

        x = self.backbone_rgb.fea_part3(x)
        y = self.backbone_srm.fea_part3(y)

        x, y = self.dual_cma1(x, y)

        x = self.backbone_rgb.fea_part4(x)
        y = self.backbone_srm.fea_part4(y)

        x = self.backbone_rgb.fea_part5(x)
        y = self.backbone_srm.fea_part5(y)

        return self.fusion(x, y)

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        return self.backbone_rgb.classifier(features)


# ============================================================================
# Xception Backbone
# ============================================================================

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.conv1(x))


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super(Block, self).__init__()

        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=True)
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
        skip = self.skipbn(self.skip(inp)) if self.skip is not None else inp
        return x + skip


class Xception(nn.Module):
    """
    Xception backbone with staged fea_part* methods for SRM.
    """

    def __init__(self, xception_config):
        super(Xception, self).__init__()
        self.num_classes = xception_config["num_classes"]
        self.mode = xception_config["mode"]
        inc = xception_config["inc"]
        dropout = xception_config["dropout"]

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

        final_channel = 2048
        if self.mode == 'adjust_channel_iid':
            final_channel = 512
            self.mode = 'adjust_channel'

        if dropout:
            self.last_linear = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(final_channel, self.num_classes),
            )
        else:
            self.last_linear = nn.Linear(final_channel, self.num_classes)

        self.adjust_channel = nn.Sequential(
            nn.Conv2d(2048, 512, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=False),
        )

    def fea_part1_0(self, x):
        return self.relu(self.bn1(self.conv1(x)))

    def fea_part1_1(self, x):
        return self.relu(self.bn2(self.conv2(x)))

    def fea_part1(self, x):
        return self.fea_part1_1(self.fea_part1_0(x))

    def fea_part2(self, x):
        return self.block3(self.block2(self.block1(x)))

    def fea_part3(self, x):
        if self.mode == "shallow_xception":
            return x
        return self.block7(self.block6(self.block5(self.block4(x))))

    def fea_part4(self, x):
        if self.mode == "shallow_xception":
            return self.block12(x)
        return self.block12(self.block11(self.block10(self.block9(self.block8(x)))))

    def fea_part5(self, x):
        x = self.relu(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

    def features(self, input):
        x = self.fea_part5(self.fea_part4(self.fea_part3(self.fea_part2(self.fea_part1(input)))))
        if self.mode == 'adjust_channel':
            x = self.adjust_channel(x)
        return x

    def classifier(self, features, id_feat=None):
        x = features if self.mode == 'adjust_channel' else self.relu(features)
        if x.ndim == 4:
            x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        self.last_emb = x
        if id_feat is not None:
            return self.last_linear(x - id_feat)
        return self.last_linear(x)

    def forward(self, input):
        x = self.features(input)
        return self.classifier(x), x


# ============================================================================
# SRM-Specific Modules
# ============================================================================

def _srm_base_filters():
    filter1 = np.asarray([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / 4.0

    filter2 = np.asarray([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32) / 12.0

    filter3 = np.asarray([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32) / 2.0

    return np.stack([filter1, filter2, filter3], axis=0)[:, None, :, :]  # (3, 1, 5, 5)


class SRMConv2d_simple(nn.Module):
    def __init__(self, inc=3, learnable=False):
        super(SRMConv2d_simple, self).__init__()
        self.truc = nn.Hardtanh(-3, 3)
        kernel = torch.from_numpy(np.repeat(_srm_base_filters(), inc, axis=1))
        self.kernel = nn.Parameter(data=kernel, requires_grad=learnable)

    def forward(self, x):
        return self.truc(F.conv2d(x, self.kernel, stride=1, padding=2))


class SRMConv2d_Separate(nn.Module):
    def __init__(self, inc, outc, learnable=False):
        super(SRMConv2d_Separate, self).__init__()
        self.inc = inc
        self.truc = nn.Hardtanh(-3, 3)
        kernel = torch.from_numpy(np.repeat(_srm_base_filters(), inc, axis=0))
        self.kernel = nn.Parameter(data=kernel, requires_grad=learnable)
        self.out_conv = nn.Sequential(
            nn.Conv2d(3 * inc, outc, 1, 1, 0, 1, 1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
        )
        for ly in self.out_conv.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)

    def forward(self, x):
        out = self.truc(F.conv2d(x, self.kernel, stride=1, padding=2, groups=self.inc))
        return self.out_conv(out)


class GaussianSmoothing(nn.Module):
    def __init__(self, channels, kernel_size, sigma=0.1, dim=2):
        super(GaussianSmoothing, self).__init__()
        self.kernel_size = kernel_size
        sizes = [kernel_size] * dim if isinstance(kernel_size, numbers.Number) else list(kernel_size)
        sigmas = [sigma] * dim if isinstance(sigma, numbers.Number) else list(sigma)

        meshgrids = torch.meshgrid([torch.arange(sz, dtype=torch.float32) for sz in sizes], indexing='ij')
        kernel = torch.ones_like(meshgrids[0], dtype=torch.float32)
        for sz, std, mgrid in zip(sizes, sigmas, meshgrids):
            mean = (sz - 1) / 2.0
            kernel = kernel * (1.0 / (std * math.sqrt(2.0 * math.pi))) * torch.exp(-((mgrid - mean) / std) ** 2 / 2.0)

        kernel = (kernel / kernel.sum()).view(1, 1, *kernel.shape).repeat(channels, *([1] * kernel.ndim))
        self.register_buffer('weight', kernel)
        self.groups = channels

        if dim == 1:
            self.conv = F.conv1d
        elif dim == 2:
            self.conv = F.conv2d
        elif dim == 3:
            self.conv = F.conv3d
        else:
            raise RuntimeError(f'Only 1, 2 and 3 dimensions are supported. Received {dim}.')

    def forward(self, input):
        if self.training:
            return self.conv(input, weight=self.weight, groups=self.groups, padding=self.kernel_size // 2)
        return input


class GaussianNoise(nn.Module):
    def __init__(self, mean=0, std=0.1, clip=1):
        super(GaussianNoise, self).__init__()
        self.mean = mean
        self.std = std
        self.clip = clip

    def forward(self, x):
        if self.training:
            noise = torch.empty_like(x).normal_(self.mean, self.std)
            return torch.clamp(x + noise, -self.clip, self.clip)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sharedMLP = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight.data, gain=0.02)

    def forward(self, x):
        return self.sigmoid(self.sharedMLP(self.avg_pool(x)) + self.sharedMLP(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight.data, gain=0.02)

    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avgout, maxout], dim=1)))


class CrossModalAttention(nn.Module):
    """Cross-modal attention layer."""

    def __init__(self, in_dim, activation=None, ratio=8, cross_value=True):
        super(CrossModalAttention, self).__init__()
        self.cross_value = cross_value
        self.query_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // ratio, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // ratio, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
        self.activation = activation

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight.data, gain=0.02)

    def forward(self, x, y):
        batch, channels, height, width = x.size()
        hw = height * width
        proj_query = self.query_conv(x).view(batch, -1, hw).permute(0, 2, 1)
        proj_key = self.key_conv(y).view(batch, -1, hw)
        attention = self.softmax(torch.bmm(proj_query, proj_key))
        src = y if self.cross_value else x
        proj_value = self.value_conv(src).view(batch, -1, hw)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(batch, channels, height, width)
        out = self.gamma * out + x
        return self.activation(out) if self.activation is not None else out


class DualCrossModalAttention(nn.Module):
    """Dual cross-modal attention layer."""

    def __init__(self, in_dim, activation=None, size=16, ratio=8, ret_att=False):
        super(DualCrossModalAttention, self).__init__()
        self.activation = activation
        self.ret_att = ret_att

        self.key_conv1 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // ratio, kernel_size=1)
        self.key_conv2 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim // ratio, kernel_size=1)
        self.key_conv_share = nn.Conv2d(in_channels=in_dim // ratio, out_channels=in_dim // ratio, kernel_size=1)

        self.linear1 = nn.Linear(size * size, size * size)
        self.linear2 = nn.Linear(size * size, size * size)

        self.value_conv1 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma1 = nn.Parameter(torch.zeros(1))

        self.value_conv2 = nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma2 = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data, gain=0.02)

    def forward(self, x, y):
        batch, channels, height, width = x.size()
        hw = height * width

        def _get_att(a, b):
            q = self.key_conv_share(self.key_conv1(a)).view(batch, -1, hw).permute(0, 2, 1)
            k = self.key_conv_share(self.key_conv2(b)).view(batch, -1, hw)
            energy = torch.bmm(q, k)
            att1 = self.softmax(self.linear1(energy))
            att2 = self.softmax(self.linear2(energy.permute(0, 2, 1)))
            return att1, att2

        att_y_on_x, att_x_on_y = _get_att(x, y)

        val_y = self.value_conv2(y).view(batch, -1, hw)
        out_y_on_x = torch.bmm(val_y, att_y_on_x.permute(0, 2, 1)).view(batch, channels, height, width)
        out_x = self.gamma1 * out_y_on_x + x

        val_x = self.value_conv1(x).view(batch, -1, hw)
        out_x_on_y = torch.bmm(val_x, att_x_on_y.permute(0, 2, 1)).view(batch, channels, height, width)
        out_y = self.gamma2 * out_x_on_y + y

        if self.activation is not None:
            out_x = self.activation(out_x)
            out_y = self.activation(out_y)

        if self.ret_att:
            return out_x, out_y, att_y_on_x, att_x_on_y
        return out_x, out_y


class SRMPixelAttention(nn.Module):
    def __init__(self, in_channels):
        super(SRMPixelAttention, self).__init__()
        self.srm = SRMConv2d_simple(inc=in_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pa = SpatialAttention()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x_srm = self.srm(x)
        fea = self.conv(x_srm)
        return self.pa(fea)


class FeatureFusionModule(nn.Module):
    """Fuses RGB and SRM branch features prior to classification."""

    def __init__(self, mode='sum'):
        super(FeatureFusionModule, self).__init__()
        self.mode = mode

    def forward(self, x, y):
        if self.mode == 'cat':
            return torch.cat([x, y], dim=1)
        if self.mode == 'mean':
            return 0.5 * (x + y)
        return x + y
