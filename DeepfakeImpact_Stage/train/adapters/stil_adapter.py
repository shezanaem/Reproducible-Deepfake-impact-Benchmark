"""
STIL Adapter - Self-Contained Implementation

This file contains the complete STIL method implementation including:
1. SCNet backbone (TIM, ISM, SC-Conv modules)
2. STIL Model wrapper
3. STIL Adapter for the benchmark framework

All model components are self-contained in this single file.
"""

import logging
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# STIL Adapter
# ============================================================================

@ADAPTER.register_module(module_name='stil')
class STILAdapter(BaseAdapter):
    """
    STIL Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        model_config = config.get('model', {})
        model = STIL_Model(
            num_class=model_config.get('num_class', model_config.get('num_classes', 2)),
            num_segment=model_config.get('num_segment', model_config.get('num_frames', 8)),
            add_softmax=model_config.get('add_softmax', False),
        )

        pretrained = model_config.get('pretrained', None)
        if pretrained is not None and pretrained != '':
            logger.info("[STIL] Loading pretrained weights from %s", pretrained)
            try:
                checkpoint = torch.load(pretrained, map_location='cpu', weights_only=True)
            except TypeError:
                checkpoint = torch.load(pretrained, map_location='cpu')
            state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
            model.load_state_dict(state_dict, strict=False)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        images = data_dict['image']
        logits = self.model(images)
        probs = torch.softmax(logits, dim=1)
        return {'cls': logits, 'prob': probs}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        labels = data_dict['label']
        logits = pred_dict['cls']
        loss = self.loss_func(logits, labels)
        return loss, {'cls': loss, 'overall': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for STIL."""
        labels = data_dict['label']
        probs = pred_dict['prob']
        preds = torch.argmax(probs, dim=1)

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': labels.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with optional video-level metadata."""
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)

        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']

        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Return keys that need to be moved to device for STIL."""
        return ['image', 'label']


# ============================================================================
# SCNet Components
# ============================================================================

model_urls = {
    'scnet50_v1d': 'https://backseason.oss-cn-beijing.aliyuncs.com/scnet/scnet50_v1d-4109d1e1.pth',
}


class ISM_Module(nn.Module):
    """Information Supplement Module."""

    def __init__(self, k_size=3):
        super(ISM_Module, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x)


class TIM_Module(nn.Module):
    """Temporal Inconsistency Module."""

    def __init__(self, in_channels, reduction=16, n_segment=8, return_attn=False):
        super(TIM_Module, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.n_segment = n_segment
        self.return_attn = return_attn
        self.reduced_channels = max(1, self.in_channels // self.reduction)

        self.conv1 = nn.Conv2d(self.in_channels, self.reduced_channels, kernel_size=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(self.reduced_channels)

        self.conv_ht = nn.Conv2d(
            self.reduced_channels, self.reduced_channels,
            kernel_size=(3, 1), padding=(1, 0), groups=self.reduced_channels, bias=False,
        )
        self.conv_tw = nn.Conv2d(
            self.reduced_channels, self.reduced_channels,
            kernel_size=(1, 3), padding=(0, 1), groups=self.reduced_channels, bias=False,
        )

        self.avg_pool_ht = nn.AvgPool2d((2, 1), (2, 1))
        self.avg_pool_tw = nn.AvgPool2d((1, 2), (1, 2))

        self.htie_conv1 = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(self.reduced_channels),
        )
        self.vtie_conv1 = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(self.reduced_channels),
        )
        self.htie_conv2 = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(self.reduced_channels),
        )
        self.vtie_conv2 = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(self.reduced_channels),
        )
        self.ht_up_conv = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
        )
        self.tw_up_conv = nn.Sequential(
            nn.Conv2d(self.reduced_channels, self.in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.in_channels),
        )
        self.sigmoid = nn.Sigmoid()

    def feat_ht(self, feat):
        n, t, c, h, w = feat.size()
        feat_h = feat.permute(0, 4, 2, 3, 1).contiguous().view(-1, c, h, t)
        feat_h_fwd, _ = feat_h.split([t - 1, 1], dim=3)
        feat_h_conv = self.conv_ht(feat_h)
        _, feat_h_conv_fwd = feat_h_conv.split([1, t - 1], dim=3)
        diff_feat_fwd = F.pad(feat_h_conv_fwd - feat_h_fwd, [0, 1], value=0)
        diff_feat_fwd1 = F.interpolate(self.htie_conv1(self.avg_pool_ht(diff_feat_fwd)), diff_feat_fwd.size()[2:])
        diff_feat_fwd2 = self.htie_conv2(diff_feat_fwd)
        feat_ht_out = self.sigmoid(self.ht_up_conv((diff_feat_fwd + diff_feat_fwd1 + diff_feat_fwd2) / 3.0)) - 0.5
        return feat_ht_out.view(n, w, self.in_channels, h, t).permute(0, 4, 2, 3, 1).contiguous().view(-1, self.in_channels, h, w)

    def feat_tw(self, feat):
        n, t, c, h, w = feat.size()
        feat_w = feat.permute(0, 3, 2, 1, 4).contiguous().view(-1, c, t, w)
        feat_w_fwd, _ = feat_w.split([t - 1, 1], dim=2)
        feat_w_conv = self.conv_tw(feat_w)
        _, feat_w_conv_fwd = feat_w_conv.split([1, t - 1], dim=2)
        diff_feat_fwd = F.pad(feat_w_conv_fwd - feat_w_fwd, [0, 0, 0, 1], value=0)
        diff_feat_fwd1 = F.interpolate(self.vtie_conv1(self.avg_pool_tw(diff_feat_fwd)), diff_feat_fwd.size()[2:])
        diff_feat_fwd2 = self.vtie_conv2(diff_feat_fwd)
        feat_tw_out = self.sigmoid(self.tw_up_conv((diff_feat_fwd + diff_feat_fwd1 + diff_feat_fwd2) / 3.0)) - 0.5
        return feat_tw_out.view(n, h, self.in_channels, t, w).permute(0, 3, 2, 1, 4).contiguous().view(-1, self.in_channels, h, w)

    def forward(self, x):
        bottleneck = self.bn1(self.conv1(x))
        bottleneck = bottleneck.view((-1, self.n_segment) + bottleneck.size()[1:])
        att = 0.5 * (self.feat_ht(bottleneck) + self.feat_tw(bottleneck))
        if self.return_attn:
            return att
        return x + x * att


class ShiftModule(nn.Module):
    """Shift Module for temporal modeling."""

    def __init__(self, input_channels, n_segment=8, n_div=8, mode='shift'):
        super(ShiftModule, self).__init__()
        self.input_channels = input_channels
        self.n_segment = n_segment
        self.fold_div = n_div
        self.fold = max(1, self.input_channels // self.fold_div)
        self.conv = nn.Conv1d(
            input_channels, input_channels, kernel_size=3, padding=1, groups=input_channels, bias=False
        )

        with torch.no_grad():
            if mode == 'shift':
                self.conv.weight.zero_()
                self.conv.weight[:self.fold, 0, 2] = 1.0
                if self.fold < input_channels:
                    end2 = min(2 * self.fold, input_channels)
                    self.conv.weight[self.fold:end2, 0, 0] = 1.0
                if 2 * self.fold < input_channels:
                    self.conv.weight[2 * self.fold:, 0, 1] = 1.0
            elif mode == 'fixed':
                self.conv.weight.zero_()
                self.conv.weight[:, 0, 1] = 1.0
            elif mode == 'norm':
                nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, x):
        nt, c, h, w = x.size()
        n_batch = nt // self.n_segment
        x = x.view(n_batch, self.n_segment, c, h, w).permute(0, 3, 4, 2, 1).contiguous().view(n_batch * h * w, c, self.n_segment)
        x = self.conv(x)
        return x.view(n_batch, h, w, c, self.n_segment).permute(0, 4, 3, 1, 2).contiguous().view(nt, c, h, w)


class SCConv(nn.Module):
    """SC-Conv: Self-Calibrated Convolution."""

    def __init__(self, inplanes, planes, stride, padding, dilation, groups, pooling_r, norm_layer):
        super(SCConv, self).__init__()
        self.f_w = nn.Sequential(
            nn.AvgPool2d(kernel_size=pooling_r, stride=pooling_r),
            nn.Conv2d(inplanes, planes, kernel_size=(1, 3), stride=1, padding=(0, padding), dilation=(1, dilation), groups=groups, bias=False),
            norm_layer(planes),
            nn.ReLU(inplace=True),
        )
        self.f_h = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=(3, 1), stride=1, padding=(padding, 0), dilation=(dilation, 1), groups=groups, bias=False),
            norm_layer(planes),
        )
        self.k3 = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=padding, dilation=dilation, groups=groups, bias=False),
            norm_layer(planes),
        )
        self.k4 = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=False),
            norm_layer(planes),
        )

    def forward(self, x):
        identity = x
        out = torch.sigmoid(identity + F.interpolate(self.f_h(self.f_w(x)), identity.size()[2:]))
        s2t_info = self.k3(x) * out
        return self.k4(s2t_info), s2t_info


class SCBottleneck(nn.Module):
    """SCNet Bottleneck Block."""

    expansion = 4
    pooling_r = 4

    def __init__(
        self,
        num_segments,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        cardinality=1,
        bottleneck_width=32,
        avd=False,
        dilation=1,
        is_first=False,
        norm_layer=None,
    ):
        super(SCBottleneck, self).__init__()
        group_width = int(planes * (bottleneck_width / 64.0)) * cardinality
        self.conv1_a = nn.Conv2d(inplanes, group_width, kernel_size=1, bias=False)
        self.bn1_a = norm_layer(group_width)
        self.conv1_b = nn.Conv2d(inplanes, group_width, kernel_size=1, bias=False)
        self.bn1_b = norm_layer(group_width)
        self.avd = avd and (stride > 1 or is_first)
        self.tim = TIM_Module(group_width, n_segment=num_segments)
        self.shift = ShiftModule(group_width, n_segment=num_segments, n_div=8, mode='shift')
        self.inplanes = inplanes
        self.planes = planes
        self.ism = ISM_Module()

        if self.avd:
            self.avd_layer = nn.AvgPool2d(3, stride, padding=1)
            stride = 1

        self.k1 = nn.Sequential(
            nn.Conv2d(group_width, group_width, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, groups=cardinality, bias=False),
            norm_layer(group_width),
        )
        self.scconv = SCConv(
            group_width, group_width, stride=stride, padding=dilation, dilation=dilation, groups=cardinality, pooling_r=self.pooling_r, norm_layer=norm_layer
        )
        self.conv3 = nn.Conv2d(group_width * 2, planes * 4, kernel_size=1, bias=False)
        self.bn3 = norm_layer(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.dilation = dilation

    def forward(self, x):
        residual = x
        out_a = self.relu(self.bn1_a(self.conv1_a(x)))
        out_b = self.relu(self.bn1_b(self.conv1_b(x)))
        out_b, s2t_info = self.scconv(out_b)
        out_b = self.relu(out_b)
        out_a = self.tim(out_a)
        out_a = self.relu(self.k1(self.shift(out_a + self.ism(s2t_info))))
        if self.avd:
            out_a = self.avd_layer(out_a)
            out_b = self.avd_layer(out_b)
        out = self.bn3(self.conv3(torch.cat([out_a, out_b], dim=1)))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class SCNet(nn.Module):
    """SCNet: Self-Calibrated Network."""

    def __init__(
        self,
        num_segments,
        block,
        layers,
        groups=1,
        bottleneck_width=32,
        num_classes=1000,
        dilated=False,
        dilation=1,
        deep_stem=False,
        stem_width=64,
        avg_down=False,
        avd=False,
        norm_layer=nn.BatchNorm2d,
    ):
        super(SCNet, self).__init__()
        self.cardinality = groups
        self.bottleneck_width = bottleneck_width
        self.inplanes = stem_width * 2 if deep_stem else 64
        self.avg_down = avg_down
        self.avd = avd
        self.num_segments = num_segments

        if deep_stem:
            self.conv1 = nn.Sequential(
                nn.Conv2d(3, stem_width, kernel_size=3, stride=2, padding=1, bias=False),
                norm_layer(stem_width),
                nn.ReLU(inplace=True),
                nn.Conv2d(stem_width, stem_width, kernel_size=3, stride=1, padding=1, bias=False),
                norm_layer(stem_width),
                nn.ReLU(inplace=True),
                nn.Conv2d(stem_width, stem_width * 2, kernel_size=3, stride=1, padding=1, bias=False),
            )
        else:
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], norm_layer=norm_layer, is_first=False)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, norm_layer=norm_layer)

        if dilated or dilation == 4:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=1, dilation=2, norm_layer=norm_layer)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=1, dilation=4, norm_layer=norm_layer)
        elif dilation == 2:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilation=1, norm_layer=norm_layer)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=1, dilation=2, norm_layer=norm_layer)
        else:
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2, norm_layer=norm_layer)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2, norm_layer=norm_layer)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, norm_layer):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, norm_layer=None, is_first=True):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            down_layers = []
            if self.avg_down:
                pool_stride = stride if dilation == 1 else 1
                down_layers.append(nn.AvgPool2d(kernel_size=pool_stride, stride=pool_stride, ceil_mode=True, count_include_pad=False))
                down_layers.append(nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=1, bias=False))
            else:
                down_layers.append(nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False))
            down_layers.append(norm_layer(planes * block.expansion))
            downsample = nn.Sequential(*down_layers)

        layers = []
        eff_dilation = 2 if dilation == 4 else dilation
        layers.append(
            block(
                self.num_segments,
                self.inplanes,
                planes,
                stride,
                downsample=downsample,
                cardinality=self.cardinality,
                bottleneck_width=self.bottleneck_width,
                avd=self.avd,
                dilation=eff_dilation,
                is_first=is_first,
                norm_layer=norm_layer,
            )
        )

        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.num_segments,
                    self.inplanes,
                    planes,
                    cardinality=self.cardinality,
                    bottleneck_width=self.bottleneck_width,
                    avd=self.avd,
                    dilation=dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)

    def features(self, input):
        x = self.maxpool(self.relu(self.bn1(self.conv1(input))))
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def logits(self, features):
        return self.fc(self.avgpool(features).flatten(1))

    def forward(self, input):
        return self.logits(self.features(input))


def scnet50_v1d(num_segments, pretrained=False, **kwargs):
    """Construct SCNet-50 v1d model."""
    model = SCNet(
        num_segments,
        SCBottleneck,
        [3, 4, 6, 3],
        deep_stem=True,
        stem_width=32,
        avg_down=True,
        avd=True,
        **kwargs,
    )
    if pretrained:
        try:
            state_dict = model_zoo.load_url(model_urls['scnet50_v1d'], map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
        except Exception as exc:
            logger.warning("Could not download scnet50_v1d pretrained weights: %s", exc)
    return model


# ============================================================================
# STIL Model
# ============================================================================

class STIL_Model(nn.Module):
    """STIL: Spatiotemporal Inconsistency Learning model."""

    def __init__(self, num_class: int = 2, num_segment: int = 8, add_softmax: bool = False, **kwargs):
        super().__init__()
        self.num_class = num_class
        self.num_segment = num_segment
        self.add_softmax = add_softmax
        self.build_model()

    def build_model(self):
        self.base_model = scnet50_v1d(self.num_segment, pretrained=True)
        fc_feature_dim = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(fc_feature_dim, self.num_class)
        if self.add_softmax:
            self.softmax_layer = nn.Softmax(dim=1)

    def forward(self, x):
        img_channel = 3
        x = x.view((-1, img_channel) + x.size()[2:])
        out = self.base_model(x)
        out = out.view(-1, self.num_segment, self.num_class).mean(1, keepdim=False)
        if self.add_softmax:
            out = self.softmax_layer(out)
        return out

    def set_segment(self, num_segment: int):
        self.num_segment = num_segment
        for module in self.modules():
            if hasattr(module, 'n_segment'):
                module.n_segment = num_segment
