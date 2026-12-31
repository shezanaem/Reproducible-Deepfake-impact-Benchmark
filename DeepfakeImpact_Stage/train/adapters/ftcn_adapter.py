"""
FTCN Adapter - Fully Temporal Convolution Network for Video Deepfake Detection

This file contains the complete FTCN method implementation including:
1. TransformerHead (temporal transformer classification head)
2. temporal_only_conv function (converts spatial convolutions to temporal-only)
3. Helper classes (RandomPatchPool, RandomAvgPool)
4. FTCN Adapter for the benchmark framework

The backbone (SlowFast I3D ResNet) and TimeTransformer are imported from
the backbone/ directory.

Reference:
@inproceedings{zheng2021exploring,
  title={Exploring temporal coherence for more general video face forgery detection},
  author={Zheng, Yinglin and Bao, Jianmin and Chen, Dong and Zeng, Ming and Wen, Fang},
  booktitle={Proceedings of the IEEE/CVF international conference on computer vision},
  pages={15044--15054},
  year={2021}
}
"""

import os
import sys
import random
import logging
from inspect import signature

import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER

current_file_path = os.path.abspath(__file__)
adapters_dir = os.path.dirname(current_file_path)
train_dir = os.path.dirname(adapters_dir)
backbone_dir = os.path.join(train_dir, 'backbone')
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)
if backbone_dir not in sys.path:
    sys.path.insert(0, backbone_dir)

from backbone.slowfast.models.video_model_builder import ResNet as ResNetOri
from backbone.slowfast.config.defaults import get_cfg
from backbone.time_transformer import TimeTransformer

logger = logging.getLogger(__name__)


# ============================================================================
# FTCN Configuration Text (SlowFast I3D config)
# ============================================================================

config_text = """
TRAIN:
  ENABLE: True
  DATASET: kinetics
  BATCH_SIZE: 64
  EVAL_PERIOD: 10
  CHECKPOINT_PERIOD: 1
  AUTO_RESUME: True
DATA:
  NUM_FRAMES: 16
  SAMPLING_RATE: 8
  TRAIN_JITTER_SCALES: [256, 320]
  TRAIN_CROP_SIZE: 224
  TEST_CROP_SIZE: 256
  INPUT_CHANNEL_NUM: [3]
RESNET:
  ZERO_INIT_FINAL_BN: True
  WIDTH_PER_GROUP: 64
  NUM_GROUPS: 1
  DEPTH: 50
  TRANS_FUNC: bottleneck_transform
  STRIDE_1X1: False
  NUM_BLOCK_TEMP_KERNEL: [[3], [4], [6], [3]]
NONLOCAL:
  LOCATION: [[[]], [[]], [[]], [[]]]
  GROUP: [[1], [1], [1], [1]]
  INSTANTIATION: softmax
BN:
  USE_PRECISE_STATS: True
  NUM_BATCHES_PRECISE: 200
SOLVER:
  BASE_LR: 0.1
  LR_POLICY: cosine
  MAX_EPOCH: 196
  MOMENTUM: 0.9
  WEIGHT_DECAY: 1e-4
  WARMUP_EPOCHS: 34.0
  WARMUP_START_LR: 0.01
  OPTIMIZING_METHOD: sgd
MODEL:
  NUM_CLASSES: 1
  ARCH: i3d
  MODEL_NAME: ResNet
  LOSS_FUNC: cross_entropy
  DROPOUT_RATE: 0.5
  HEAD_ACT: sigmoid
TEST:
  ENABLE: True
  DATASET: kinetics
  BATCH_SIZE: 64
DATA_LOADER:
  NUM_WORKERS: 8
  PIN_MEMORY: True
NUM_GPUS: 8
NUM_SHARDS: 1
RNG_SEED: 0
OUTPUT_DIR: .
"""


# ============================================================================
# FTCN Helper Components
# ============================================================================

random_select = True
no_time_pool = True

spatial_count = 0
keep_stride_count = 0


class RandomPatchPool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        b, c, t, h, w = x.shape
        x = x.reshape(b, c, t, h * w)
        if self.training and random_select:
            while True:
                idx = random.randint(0, h * w - 1)
                i = idx // h
                j = idx % h
                if j == 0 or i == h - 1 or j == h - 1:
                    continue
                break
        else:
            idx = h * w // 2
        return x[..., idx]


def valid_idx(idx, h):
    i = idx // h
    j = idx % h
    return not (j == 0 or i == h - 1 or j == h - 1)


class RandomAvgPool(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        b, c, t, h, w = x.shape
        x = x.reshape(b, c, t, h * w)
        candidates = [idx for idx in range(h * w) if valid_idx(idx, h)]
        max_k = len(candidates)
        k = 8 if (self.training and random_select) else max_k
        selected = random.sample(candidates, k)
        return x[..., selected].mean(-1)


class TransformerHead(nn.Module):
    def __init__(self, spatial_size=7, time_size=16, in_channels=2048):
        super().__init__()
        patch_type = "time"
        if patch_type == "time":
            self.pool = nn.AvgPool3d((1, spatial_size, spatial_size))
            self.num_patches = time_size
        elif patch_type == "spatial":
            self.pool = nn.AvgPool3d((time_size, 1, 1))
            self.num_patches = spatial_size ** 2
        elif patch_type == "random":
            self.pool = RandomPatchPool()
            self.num_patches = time_size
        elif patch_type == "random_avg":
            self.pool = RandomAvgPool()
            self.num_patches = time_size
        elif patch_type == "all":
            self.pool = nn.Identity()
            self.num_patches = time_size * spatial_size * spatial_size
        else:
            raise NotImplementedError(patch_type)

        self.dim = in_channels
        self.in_channels = in_channels

        if self.dim != self.in_channels:
            self.fc = nn.Linear(self.in_channels, self.dim)

        default_params = dict(
            dim=self.dim, depth=1, heads=16, mlp_dim=2048, dropout=0.1, emb_dropout=0.1,
        )
        params = dict(
            patch_type="time",
            stop_point=5,
            random_select=True,
            k=8,
            sigmoid_before=False,
        )
        for key in default_params:
            if key in params:
                default_params[key] = params[key]
        self.time_T = TimeTransformer(
            num_patches=self.num_patches, num_classes=1, **default_params
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        feat = self.pool(x[0])
        x = feat.reshape(-1, self.in_channels, self.num_patches)
        x = x.permute(0, 2, 1)
        if self.dim != self.in_channels:
            x = self.fc(x.reshape(-1, self.in_channels))
            x = x.reshape(-1, self.num_patches, self.dim)
        x = self.time_T(x)
        x = self.sigmoid(x)
        return x, feat


parameters = [parameter for parameter in signature(nn.Conv3d).parameters]


def temporal_only_conv(module, name, removed, stride_removed=0):
    """
    Recursively convert spatial convolutions to temporal-only convolutions.
    """
    for attr_str in dir(module):
        sub_module = getattr(module, attr_str)
        if type(sub_module) == nn.Conv3d:
            target_spatial_size = 1
            predefine_padding = {1: 0, 3: 1, 5: 2, 7: 3}
            kernel_size = list(sub_module.kernel_size)
            assert kernel_size[1] == kernel_size[2]
            stride = sub_module.stride
            extra = None
            if stride[1] == stride[2] == 2:
                stride_removed += 1
                if stride_removed > keep_stride_count:
                    stride = [1, 1, 1]
                    extra = nn.MaxPool3d((1, 2, 2))
                else:
                    logger.debug(f"stride {stride_removed} kept")

            if kernel_size[1] == 1 and extra is None:
                continue
            padding = list(sub_module.padding)

            kernel_size[1] = kernel_size[2] = target_spatial_size
            padding[1] = padding[2] = predefine_padding[target_spatial_size]

            param_dict = {key: getattr(sub_module, key) for key in parameters if key not in ['device', 'dtype']}
            param_dict.update(kernel_size=kernel_size, padding=padding, stride=stride)

            conv = nn.Conv3d(**param_dict)
            removed += 1
            if removed > spatial_count:
                logger.debug(
                    f"{removed} replace {name}.{attr_str}: {str(sub_module)} with {str(conv)}"
                )
                setattr(module, attr_str, conv)
                if extra is not None:
                    bn_str = "bn" if attr_str == "conv" else f"{attr_str}_bn"
                    if hasattr(module, bn_str):
                        bn_module = getattr(module, bn_str)
                        assert isinstance(bn_module, nn.BatchNorm3d)
                        setattr(module, bn_str, nn.Sequential(bn_module, extra))
                        logger.debug(f"stride {stride_removed} replace {name}.{bn_str}")
                    else:
                        logger.warning(f"Attribute {bn_str} not found in {name}")
            else:
                logger.debug("keep spatial")
        elif type(sub_module) == nn.Dropout:
            setattr(module, attr_str, nn.Dropout(p=0.5))
        if no_time_pool:
            if type(sub_module) == nn.MaxPool3d:
                kernel_size = list(sub_module.kernel_size)
                if kernel_size[0] == 2:
                    kernel_size[0] = 1
                    setattr(module, attr_str, nn.MaxPool3d(kernel_size))
            elif type(sub_module) == nn.AvgPool3d:
                kernel_size = list(sub_module.kernel_size)
                kernel_size[0] = 2 * kernel_size[0]
                setattr(module, attr_str, nn.AvgPool3d(kernel_size))

    old_name = name
    for child_name, immediate_child_module in module.named_children():
        removed, stride_removed = temporal_only_conv(
            immediate_child_module, f"{old_name}.{child_name}", removed, stride_removed
        )
    return removed, stride_removed


# ============================================================================
# FTCN Adapter
# ============================================================================

@ADAPTER.register_module(module_name='ftcn')
class FTCNAdapter(BaseAdapter):
    """
    FTCN Adapter - Fully Temporal Convolution Network for video deepfake detection.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build FTCN model."""
        model_config = config.get('model', {})
        clip_size = config['dataset'].get('clip_size', 16)
        pretrained_path = model_config.get('pretrained', None)

        return FTCN_Model(
            clip_size=clip_size,
            pretrained=pretrained_path
        )

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build BCE loss function."""
        return nn.BCELoss()

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        prob, features = self.model(data_dict['image'])
        return {'cls': prob, 'prob': prob, 'feat': features}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute BCE loss."""
        label = data_dict['label'].float()
        pred = pred_dict['cls'].view(-1)
        loss = self.loss_func(pred, label)
        return loss, {'overall': loss}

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


# ============================================================================
# FTCN Model Wrapper
# ============================================================================

class FTCN_Model(nn.Module):
    """FTCN Model wrapper for the benchmark framework."""

    def __init__(self, clip_size: int = 16, pretrained: str = None):
        super(FTCN_Model, self).__init__()
        self.clip_size = clip_size

        cfg = get_cfg()
        cfg.merge_from_str(config_text)
        cfg.NUM_GPUS = 1
        cfg.TEST.BATCH_SIZE = 1
        cfg.TRAIN.BATCH_SIZE = 1
        cfg.DATA.NUM_FRAMES = clip_size
        self.resnet = ResNetOri(cfg)

        if pretrained is not None and os.path.exists(pretrained):
            logger.info(f"Loading pretrained I3D model from {pretrained}")
            pretrained_weights = torch.load(pretrained, map_location='cpu', weights_only=False, encoding='latin1')
            modified_weights = {k.replace("resnet.", ""): v for k, v in pretrained_weights.items()}
            modified_weights["head.projection.weight"] = modified_weights["head.projection.weight"][:1, :]
            modified_weights["head.projection.bias"] = modified_weights["head.projection.bias"][:1]
            self.resnet.load_state_dict(modified_weights, strict=True)

        temporal_only_conv(self.resnet, "model", 0)

        stop_point = 5
        for i in [5, 4, 3]:
            if stop_point <= i:
                setattr(self.resnet, f"s{i}", nn.Identity())
                if stop_point == 3:
                    setattr(self.resnet, "pathway0_pool", nn.Identity())

        params = {
            6: dict(spatial_size=7, time_size=clip_size, in_channels=2048),
            5: dict(spatial_size=14, time_size=clip_size, in_channels=1024),
            4: dict(spatial_size=28, time_size=clip_size, in_channels=512),
            3: dict(spatial_size=56, time_size=clip_size*2, in_channels=256),
        }[stop_point]

        self.resnet.head = TransformerHead(**params)

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, T*C, H, W)
        Returns:
            prob: Probability values of shape (B,)
            features: Video-level features
        """
        B = x.shape[0]
        TC = x.shape[1]
        H, W = x.shape[2], x.shape[3]
        T = self.clip_size
        C = TC // T

        x = x.view(B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        inputs = [x]

        pred, video_level_features = self.resnet(inputs)
        pred = pred.view(-1)

        return pred, video_level_features
