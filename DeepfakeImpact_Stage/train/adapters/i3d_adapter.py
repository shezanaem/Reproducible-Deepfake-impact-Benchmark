"""
I3D Adapter - Self-Contained Implementation for Gen_Deepfake Benchmark

This file contains the complete I3D (Inflated 3D ConvNet) implementation including:
1. All SlowFast backbone components (ResNet, ResStage, ResBlock, etc.)
2. I3D Model wrapper
3. I3D Adapter for the benchmark framework

All model components are self-contained in this single file to avoid import issues.

Reference:
@inproceedings{carreira2017quo,
  title={Quo vadis, action recognition? a new model and the kinetics dataset},
  author={Carreira, Joao and Zisserman, Andrew},
  booktitle={CVPR},
  pages={6299--6308},
  year={2017}
}
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER


# ============================================================================
# Weight Initialization Helper
# ============================================================================

def init_weights(model, fc_init_std=0.01, zero_init_final_bn=True):
    """ResNet style weight initialization."""
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm3d):
            if hasattr(m, "transform_final_bn") and m.transform_final_bn and zero_init_final_bn:
                batchnorm_weight = 0.0
            else:
                batchnorm_weight = 1.0
            if m.weight is not None:
                m.weight.data.fill_(batchnorm_weight)
            if m.bias is not None:
                m.bias.data.zero_()
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(mean=0.0, std=fc_init_std)
            if m.bias is not None:
                m.bias.data.zero_()


# ============================================================================
# Model Configuration
# ============================================================================

_MODEL_STAGE_DEPTH = {
    18: (2, 2, 2, 2),
    50: (3, 4, 6, 3),
    101: (3, 4, 23, 3)
}

_TEMPORAL_KERNEL_BASIS_I3D = [
    [[5]],
    [[3]],
    [[3, 1]],
    [[3, 1]],
    [[1, 3]],
]

_POOL1_I3D = [[2, 1, 1]]


# ============================================================================
# Backbone Components
# ============================================================================

class ResNetBasicStem(nn.Module):
    """ResNet 3D stem module with spatiotemporal Conv, BN, ReLU, and pooling."""

    def __init__(self, dim_in, dim_out, kernel, stride, padding,
                 inplace_relu=True, eps=1e-5, bn_mmt=0.1):
        super(ResNetBasicStem, self).__init__()
        self.conv = nn.Conv3d(dim_in, dim_out, kernel, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm3d(num_features=dim_out, eps=eps, momentum=bn_mmt)
        self.relu = nn.ReLU(inplace_relu)
        self.pool_layer = nn.MaxPool3d(kernel_size=[1, 3, 3], stride=[1, 2, 2], padding=[0, 1, 1])

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool_layer(x)
        return x


class VideoModelStem(nn.Module):
    """Video 3D stem module for one or multiple pathways."""

    def __init__(self, dim_in, dim_out, kernel, stride, padding,
                 inplace_relu=True, eps=1e-5, bn_mmt=0.1):
        super(VideoModelStem, self).__init__()
        self.num_pathways = len(dim_in)

        for pathway in range(self.num_pathways):
            stem = ResNetBasicStem(
                dim_in[pathway], dim_out[pathway], kernel[pathway],
                stride[pathway], padding[pathway], inplace_relu, eps, bn_mmt
            )
            self.add_module("pathway{}_stem".format(pathway), stem)

    def forward(self, x):
        for pathway in range(self.num_pathways):
            m = getattr(self, "pathway{}_stem".format(pathway))
            x[pathway] = m(x[pathway])
        return x


class BottleneckTransform(nn.Module):
    """Bottleneck transformation: Tx1x1, 1x3x3, 1x1x1."""

    def __init__(self, dim_in, dim_out, temp_kernel_size, stride, dim_inner, num_groups,
                 stride_1x1=False, inplace_relu=True, eps=1e-5, bn_mmt=0.1, dilation=1):
        super(BottleneckTransform, self).__init__()
        self.temp_kernel_size = temp_kernel_size
        (str1x1, str3x3) = (stride, 1) if stride_1x1 else (1, stride)

        self.a = nn.Conv3d(dim_in, dim_inner, kernel_size=[temp_kernel_size, 1, 1],
                          stride=[1, str1x1, str1x1], padding=[temp_kernel_size // 2, 0, 0], bias=False)
        self.a_bn = nn.BatchNorm3d(num_features=dim_inner, eps=eps, momentum=bn_mmt)
        self.a_relu = nn.ReLU(inplace_relu)

        self.b = nn.Conv3d(dim_inner, dim_inner, [1, 3, 3], stride=[1, str3x3, str3x3],
                          padding=[0, dilation, dilation], groups=num_groups, bias=False,
                          dilation=[1, dilation, dilation])
        self.b_bn = nn.BatchNorm3d(num_features=dim_inner, eps=eps, momentum=bn_mmt)
        self.b_relu = nn.ReLU(inplace_relu)

        self.c = nn.Conv3d(dim_inner, dim_out, kernel_size=[1, 1, 1], stride=[1, 1, 1], padding=[0, 0, 0], bias=False)
        self.c_bn = nn.BatchNorm3d(num_features=dim_out, eps=eps, momentum=bn_mmt)
        self.c_bn.transform_final_bn = True

    def forward(self, x):
        x = self.a(x)
        x = self.a_bn(x)
        x = self.a_relu(x)
        x = self.b(x)
        x = self.b_bn(x)
        x = self.b_relu(x)
        x = self.c(x)
        x = self.c_bn(x)
        return x


class ResBlock(nn.Module):
    """Residual block."""

    def __init__(self, dim_in, dim_out, temp_kernel_size, stride, dim_inner, num_groups=1,
                 stride_1x1=False, inplace_relu=True, eps=1e-5, bn_mmt=0.1, dilation=1):
        super(ResBlock, self).__init__()
        self._inplace_relu = inplace_relu

        if (dim_in != dim_out) or (stride != 1):
            self.branch1 = nn.Conv3d(dim_in, dim_out, kernel_size=1,
                                    stride=[1, stride, stride], padding=0, bias=False, dilation=1)
            self.branch1_bn = nn.BatchNorm3d(num_features=dim_out, eps=eps, momentum=bn_mmt)

        self.branch2 = BottleneckTransform(
            dim_in, dim_out, temp_kernel_size, stride, dim_inner, num_groups,
            stride_1x1=stride_1x1, inplace_relu=inplace_relu, dilation=dilation
        )
        self.relu = nn.ReLU(inplace_relu)

    def forward(self, x):
        if hasattr(self, "branch1"):
            x = self.branch1_bn(self.branch1(x)) + self.branch2(x)
        else:
            x = x + self.branch2(x)
        x = self.relu(x)
        return x


class ResStage(nn.Module):
    """Stage of 3D ResNet with one or more pathways."""

    def __init__(self, dim_in, dim_out, stride, temp_kernel_sizes, num_blocks, dim_inner, num_groups,
                 num_block_temp_kernel, nonlocal_inds, dilation,
                 stride_1x1=False, inplace_relu=True):
        super(ResStage, self).__init__()
        self.num_blocks = num_blocks

        self.temp_kernel_sizes = [
            (temp_kernel_sizes[i] * num_blocks[i])[:num_block_temp_kernel[i]] + [1] * (num_blocks[i] - num_block_temp_kernel[i])
            for i in range(len(temp_kernel_sizes))
        ]
        self.num_pathways = len(self.num_blocks)

        for pathway in range(self.num_pathways):
            for i in range(self.num_blocks[pathway]):
                res_block = ResBlock(
                    dim_in[pathway] if i == 0 else dim_out[pathway],
                    dim_out[pathway],
                    self.temp_kernel_sizes[pathway][i],
                    stride[pathway] if i == 0 else 1,
                    dim_inner[pathway],
                    num_groups[pathway],
                    stride_1x1=stride_1x1,
                    inplace_relu=inplace_relu,
                    dilation=dilation[pathway]
                )
                self.add_module("pathway{}_res{}".format(pathway, i), res_block)

    def forward(self, inputs):
        output = []
        for pathway in range(self.num_pathways):
            x = inputs[pathway]
            for i in range(self.num_blocks[pathway]):
                m = getattr(self, "pathway{}_res{}".format(pathway, i))
                x = m(x)
            output.append(x)
        return output


class ResNetBasicHead(nn.Module):
    """ResNet 3D head with pooling and projection."""

    def __init__(self, dim_in, num_classes, pool_size, dropout_rate=0.0, act_func="sigmoid"):
        super(ResNetBasicHead, self).__init__()
        self.num_pathways = len(pool_size)

        for pathway in range(self.num_pathways):
            if pool_size[pathway] is None:
                avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            else:
                avg_pool = nn.AvgPool3d(pool_size[pathway], stride=1)
            self.add_module("pathway{}_avgpool".format(pathway), avg_pool)

        if dropout_rate > 0.0:
            self.dropout = nn.Dropout(dropout_rate)

        self.projection = nn.Linear(sum(dim_in), num_classes, bias=True)

        if act_func == "softmax":
            self.act = nn.Softmax(dim=4)
        elif act_func == "sigmoid":
            self.act = nn.Sigmoid()
        else:
            raise NotImplementedError(f"{act_func} is not supported as an activation function.")

    def forward(self, inputs):
        pool_out = []
        for pathway in range(self.num_pathways):
            m = getattr(self, "pathway{}_avgpool".format(pathway))
            pool_out.append(m(inputs[pathway]))
        x = torch.cat(pool_out, 1)
        x = x.permute((0, 2, 3, 4, 1))
        if hasattr(self, "dropout"):
            x = self.dropout(x)
        x = self.projection(x)
        x = self.act(x)
        x = x.view(x.shape[0], -1)
        return x


# ============================================================================
# I3D ResNet Model
# ============================================================================

class I3DResNet(nn.Module):
    """I3D ResNet backbone (single pathway, no lateral connections)."""

    def __init__(self, num_frames=16, crop_size=224, depth=50, num_classes=1,
                 dropout_rate=0.5, num_groups=1, width_per_group=64):
        super(I3DResNet, self).__init__()

        self.num_pathways = 1
        pool_size = _POOL1_I3D

        assert depth in _MODEL_STAGE_DEPTH.keys()
        (d2, d3, d4, d5) = _MODEL_STAGE_DEPTH[depth]

        dim_inner = num_groups * width_per_group
        temp_kernel = _TEMPORAL_KERNEL_BASIS_I3D

        self.s1 = VideoModelStem(
            dim_in=[3],
            dim_out=[width_per_group],
            kernel=[temp_kernel[0][0] + [7, 7]],
            stride=[[1, 2, 2]],
            padding=[[temp_kernel[0][0][0] // 2, 3, 3]]
        )

        self.s2 = ResStage(
            dim_in=[width_per_group],
            dim_out=[width_per_group * 4],
            stride=[1],
            temp_kernel_sizes=temp_kernel[1],
            num_blocks=[d2],
            dim_inner=[dim_inner],
            num_groups=[num_groups],
            num_block_temp_kernel=[3],
            nonlocal_inds=[[]],
            dilation=[1]
        )

        for pathway in range(self.num_pathways):
            pool = nn.MaxPool3d(kernel_size=pool_size[pathway], stride=pool_size[pathway], padding=[0, 0, 0])
            self.add_module("pathway{}_pool".format(pathway), pool)

        self.s3 = ResStage(
            dim_in=[width_per_group * 4],
            dim_out=[width_per_group * 8],
            stride=[2],
            temp_kernel_sizes=temp_kernel[2],
            num_blocks=[d3],
            dim_inner=[dim_inner * 2],
            num_groups=[num_groups],
            num_block_temp_kernel=[4],
            nonlocal_inds=[[]],
            dilation=[1]
        )

        self.s4 = ResStage(
            dim_in=[width_per_group * 8],
            dim_out=[width_per_group * 16],
            stride=[2],
            temp_kernel_sizes=temp_kernel[3],
            num_blocks=[d4],
            dim_inner=[dim_inner * 4],
            num_groups=[num_groups],
            num_block_temp_kernel=[6],
            nonlocal_inds=[[]],
            dilation=[1]
        )

        self.s5 = ResStage(
            dim_in=[width_per_group * 16],
            dim_out=[width_per_group * 32],
            stride=[2],
            temp_kernel_sizes=temp_kernel[4],
            num_blocks=[d5],
            dim_inner=[dim_inner * 8],
            num_groups=[num_groups],
            num_block_temp_kernel=[3],
            nonlocal_inds=[[]],
            dilation=[1]
        )

        self.head = ResNetBasicHead(
            dim_in=[width_per_group * 32],
            num_classes=num_classes,
            pool_size=[None],
            dropout_rate=dropout_rate,
            act_func="sigmoid"
        )

        init_weights(self, fc_init_std=0.01, zero_init_final_bn=True)

    def forward(self, x):
        x = self.s1(x)
        x = self.s2(x)
        for pathway in range(self.num_pathways):
            pool = getattr(self, "pathway{}_pool".format(pathway))
            x[pathway] = pool(x[pathway])
        x = self.s3(x)
        x = self.s4(x)
        x = self.s5(x)
        x = self.head(x)
        return x


# ============================================================================
# I3D Model Wrapper
# ============================================================================

class I3D_Model(nn.Module):
    """I3D Model wrapper for the benchmark framework."""

    def __init__(self, clip_size: int = 16, dropout_rate: float = 0.5, pretrained: str = None):
        super(I3D_Model, self).__init__()
        self.clip_size = clip_size

        self.resnet = I3DResNet(
            num_frames=clip_size,
            crop_size=224,
            depth=50,
            num_classes=1,
            dropout_rate=dropout_rate
        )

        if pretrained is not None and os.path.exists(pretrained):
            self._load_pretrained(pretrained)

    def _load_pretrained(self, pretrained_path: str):
        """Load pretrained weights."""
        print(f"[I3D] Loading pretrained model from {pretrained_path}")
        pretrained_weights = torch.load(pretrained_path, map_location='cpu')

        if 'state_dict' in pretrained_weights:
            pretrained_weights = pretrained_weights['state_dict']

        modified_weights = {}
        for k, v in pretrained_weights.items():
            new_k = k.replace("resnet.", "")
            modified_weights[new_k] = v

        if "head.projection.weight" in modified_weights:
            orig_weight = modified_weights["head.projection.weight"]
            if orig_weight.shape[0] != 1:
                modified_weights["head.projection.weight"] = orig_weight[:1, :]
                modified_weights["head.projection.bias"] = modified_weights["head.projection.bias"][:1]

        self.resnet.load_state_dict(modified_weights, strict=False)
        print("[I3D] Pretrained weights loaded successfully")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, T*C, H, W)
        Returns:
            Probability values of shape (B,)
        """
        B = x.shape[0]
        TC = x.shape[1]
        H, W = x.shape[2], x.shape[3]
        T = self.clip_size
        C = TC // T

        x = x.view(B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        inputs = [x]

        pred = self.resnet(inputs)
        return pred.view(-1)


# ============================================================================
# I3D Adapter
# ============================================================================

@ADAPTER.register_module(module_name='i3d')
class I3DAdapter(BaseAdapter):
    """
    I3D Adapter - Inflated 3D ConvNet for video deepfake detection.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build I3D model."""
        model_config = config.get('model', {})
        clip_size = model_config.get('clip_size', 16)
        pretrained_path = model_config.get('pretrained', None)
        dropout_rate = model_config.get('dropout_rate', 0.5)

        return I3D_Model(
            clip_size=clip_size,
            dropout_rate=dropout_rate,
            pretrained=pretrained_path
        )

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build BCE loss function."""
        return nn.BCELoss()

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        images = data_dict['image']
        prob = self.model(images)

        return {
            'cls': prob,
            'prob': prob,
            'feat': prob
        }

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute BCE loss."""
        label = data_dict['label'].float()
        pred = pred_dict['cls'].view(-1)

        loss = self.loss_func(pred, label)
        return loss, {'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        labels = data_dict['label']
        probs = pred_dict['prob'].view(-1)
        preds = (probs >= 0.5).long()

        prob_real = 1 - probs
        probs_2d = torch.stack([prob_real, probs], dim=1)

        return {
            'predictions': preds,
            'probabilities': probs_2d,
            'labels': labels,
            'batch_size': labels.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with video-level info."""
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
