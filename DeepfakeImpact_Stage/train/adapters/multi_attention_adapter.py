"""
Multi-Attention Adapter - Self-Contained Implementation for Gen_Deepfake Benchmark.

This file contains the complete Multi-Attention method implementation including:
1. AttentionMap, AttentionPooling, TextureEnhanceV1, TextureEnhanceV2, AGDA modules
2. MultiAttentionModel wrapper (using shared EfficientNet-B4 backbone)
3. MultiAttentionAdapter for the benchmark framework

Original paper:
@INPROCEEDINGS{9577592,
  author={Zhao, Hanqing and Wei, Tianyi and Zhou, Wenbo and Zhang, Weiming and Chen, Dongdong and Yu, Nenghai},
  booktitle={2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  title={Multi-attentional Deepfake Detection},
  year={2021},
  pages={2185-2194},
  doi={10.1109/CVPR46437.2021.00222}
}

Codes are modified based on GitHub repo https://github.com/yoctta/multiple-attention

This is a frame-level method with two-phase training:
  Phase 1 (first backbone_nEpochs epochs): Backbone-only training with CE loss
  Phase 2 (remaining epochs): Full multi-attention pipeline with AGDA + RIL loss
"""

import os
import random
import logging
from typing import Dict, Any, List, Tuple

import kornia
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# Multi-Attention Adapter
# ============================================================================

@ADAPTER.register_module(module_name='multi_attention')
class MultiAttentionAdapter(BaseAdapter):
    """
    Multi-Attention Adapter for deepfake detection.

    Uses EfficientNet-B4 backbone with multi-attention mechanism including:
    - AGDA (Attention-Guided Data Augmentation) during training
    - Attention maps from deep features
    - Texture enhancement from shallow features
    - Region Independent Loss (RIL) for attention diversity

    Two-phase training:
    - Phase 1: Backbone-only classification with CE loss
    - Phase 2: Full multi-attention pipeline with CE + RIL loss
    """

    def __init__(self, config: Dict[str, Any]):
        self.batch_cnt = 0
        self._current_epoch = 0
        super().__init__(config)
        if isinstance(self.loss_func, dict):
            for key, val in self.loss_func.items():
                if isinstance(val, nn.Module):
                    self.register_module(f'loss_{key}', val)

    def set_epoch(self, epoch):
        """Set current epoch (called by train_one_epoch)."""
        self._current_epoch = epoch

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build Multi-Attention model using shared EfficientNet-B4 backbone.

        Supports pretrained modes via config['model']['pretrained']:
        - null/None: Train from scratch
        - 'auto': Auto-download ImageNet pretrained weights
        - '/path/to/weights.pth': Load from local file
        """
        from backbone.efficientnet import EfficientNetB4

        model_config = config.get('model', {})
        pretrained_path = model_config.get('pretrained', None)

        auto_download = False
        if pretrained_path == 'auto':
            pretrained_path = None
            auto_download = True

        if pretrained_path and not os.path.isabs(pretrained_path):
            from utils import find_project_root
            project_root = find_project_root()
            pretrained_path = os.path.join(project_root, pretrained_path)

        if pretrained_path and not os.path.exists(pretrained_path):
            logger.warning(f'Pretrained weights not found at: {pretrained_path}. Training from scratch.')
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
            backbone = EfficientNetB4(backbone_config)
            pretrained_model = EFN.from_pretrained('efficientnet-b4')
            pretrained_state = pretrained_model.state_dict()
            model_state = backbone.efficientnet.state_dict()
            pretrained_state = {
                k: v for k, v in pretrained_state.items()
                if k in model_state and v.shape == model_state[k].shape
            }
            backbone.efficientnet.load_state_dict(pretrained_state, strict=False)
            logger.info(f'Loaded {len(pretrained_state)}/{len(model_state)} pretrained parameters via auto-download.')
        else:
            backbone = EfficientNetB4(backbone_config)
            if pretrained_path:
                logger.info(f'Loaded pretrained model from: {pretrained_path}')
            else:
                logger.info('No pretrained model. Training from scratch.')

        return MultiAttentionModel(backbone=backbone, config=config)

    def build_loss(self, config: Dict[str, Any]):
        """
        Build loss functions for multi-attention method.

        Returns a dict with:
        - 'cls': CrossEntropyLoss
        - 'ril': RegionIndependentLoss
        - 'weights': [ce_weight, ril_weight]
        """
        from loss.cross_entropy import CrossEntropyLoss
        from loss.region_independent_loss import RegionIndependentLoss

        loss_config = config.get('loss', {})
        label_smoothing = loss_config.get('label_smoothing', 0.0)
        cls_loss = CrossEntropyLoss(label_smoothing=label_smoothing)

        ril_config = loss_config.get('ril_params', {})
        model_config = config.get('model', {})
        num_attentions = model_config.get('num_attentions', 4)
        batch_per_epoch = config.get('batch_per_epoch', 1000)

        ril_loss = RegionIndependentLoss(
            M=num_attentions,
            N=ril_config.get('N', 32),
            alpha=ril_config.get('alpha', 0.05),
            alpha_decay=ril_config.get('alpha_decay', 0.9),
            decay_batch=batch_per_epoch,
            inter_margin=ril_config.get('inter_margin', 0.2),
            intra_margin=ril_config.get('intra_margin', [0.05, 0.1]),
        )

        weights = loss_config.get('weights', [1, 1])
        return {'cls': cls_loss, 'ril': ril_loss, 'weights': weights}

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass with two-phase training logic.

        Phase 1 (batch_cnt <= backbone_nEpochs * batch_per_epoch):
        - Backbone-only classification
        Phase 2 (after phase 1):
        - AGDA + full multi-attention pipeline
        """
        self.batch_cnt += 1

        model_config = self.config.get('model', {})
        backbone_nEpochs = model_config.get('backbone_nEpochs', 10)
        batch_per_epoch = self.config.get('batch_per_epoch', 1000)

        if self.batch_cnt <= backbone_nEpochs * batch_per_epoch:
            layer_output = self.model.features(data_dict)
            pred = layer_output["logit"]
            prob = torch.softmax(pred, dim=1)[:, 1]
            return {"cls": pred, "prob": prob, "feat": layer_output["final"]}

        if not inference:
            with torch.no_grad():
                layer_output = self.model.features(data_dict)
                raw_attentions = layer_output[self.model.attention_layer]
                attention_maps = self.model.attention_generation(raw_attentions)
                aug_images, _ = self.model.agda.agda(data_dict["image"], attention_maps)
            data_dict = dict(data_dict)
            data_dict["image"] = aug_images

        layer_output = self.model.features(data_dict)
        raw_attentions = layer_output[self.model.attention_layer]
        attention_maps = self.model.attention_generation(raw_attentions)

        shallow_features = layer_output[self.model.feature_layer]
        enhanced_features, feature_maps_d = self.model.texture_enhance(shallow_features, attention_maps)
        textural_feature_matrix_p = self.model.attention_pooling(enhanced_features, attention_maps)
        B, _, _ = textural_feature_matrix_p.size()
        feature_matrix = self.model.dropout(textural_feature_matrix_p).view(B, -1)
        feature_matrix = self.model.projection_local(feature_matrix)

        final = layer_output["final"]
        attention_maps2 = attention_maps.sum(dim=1, keepdim=True)
        final = self.model.attention_pooling(final, attention_maps2, norm=1).squeeze(1)
        final = self.model.projection_final(final)
        final = F.hardswish(final)

        feature_matrix = torch.cat((feature_matrix, final), dim=1)
        pred = self.model.ensemble_classifier_fc(feature_matrix)
        prob = torch.softmax(pred, dim=1)[:, 1]

        return {
            "cls": pred,
            "prob": prob,
            "feat": layer_output["final"],
            "attentions": attention_maps,
            "feature_maps_d": feature_maps_d,
        }

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute losses with two-phase logic.

        Phase 1: Only CE loss
        Phase 2: CE loss + Region Independent Loss
        """
        model_config = self.config.get('model', {})
        backbone_nEpochs = model_config.get('backbone_nEpochs', 10)
        batch_per_epoch = self.config.get('batch_per_epoch', 1000)

        label = data_dict["label"]
        pred = pred_dict["cls"]
        ce_loss = self.loss_func["cls"](pred, label)

        if self.batch_cnt <= backbone_nEpochs * batch_per_epoch:
            return ce_loss, {"overall": ce_loss, "ce_loss": ce_loss}

        feature_maps_d = pred_dict["feature_maps_d"]
        attention_maps = pred_dict["attentions"]
        ril_loss = self.loss_func["ril"](feature_maps_d, attention_maps, label)
        weights = self.loss_func["weights"]
        over_all_loss = weights[0] * ce_loss + weights[1] * ril_loss
        return over_all_loss, {"overall": over_all_loss, "ce_loss": ce_loss, "ril_loss": ril_loss}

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


# ============================================================================
# Multi-Attention Model (wraps backbone + attention modules)
# ============================================================================

class MultiAttentionModel(nn.Module):
    """
    Multi-Attention Model combining EfficientNet-B4 backbone with
    attention-based detection modules.
    """

    def __init__(self, backbone, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        model_config = config.get('model', {})

        self.backbone = backbone
        self.block_layer = {"b1": 1, "b2": 5, "b3": 9, "b4": 15, "b5": 21, "b6": 29, "b7": 31}
        self.mid_dim = model_config.get('mid_dim', 256)

        resolution = config['dataset'].get('resolution', 256)
        with torch.no_grad():
            layer_outputs = self.features({"image": torch.zeros(1, 3, resolution, resolution)})

        self.feature_layer = model_config.get('feature_layer', 'b2')
        self.attention_layer = model_config.get('attention_layer', 'b5')
        self.num_classes = model_config.get('num_classes', 2)
        self.num_shallow_features = layer_outputs[self.feature_layer].shape[1]
        self.num_attention_features = layer_outputs[self.attention_layer].shape[1]
        self.num_final_features = layer_outputs["final"].shape[1]
        self.num_attentions = model_config.get('num_attentions', 4)

        agda_config = model_config.get('AGDA', {})
        self.agda = AGDA(
            kernel_size=agda_config.get('kernel_size', 11),
            dilation=agda_config.get('dilation', 2),
            sigma=agda_config.get('sigma', 7),
            threshold=agda_config.get('threshold', [0.4, 0.6]),
            zoom=agda_config.get('zoom', [3, 5]),
            scale_factor=agda_config.get('scale_factor', 0.5),
            noise_rate=agda_config.get('noise_rate', 0.1),
        )

        self.attention_generation = AttentionMap(self.num_attention_features, self.num_attentions)
        self.attention_pooling = AttentionPooling()
        self.texture_enhance = TextureEnhanceV1(self.num_shallow_features, self.num_attentions)
        self.num_enhanced_features = self.texture_enhance.output_features
        self.num_features_d = self.texture_enhance.output_features_d

        self.projection_local = nn.Sequential(
            nn.Linear(self.num_attentions * self.num_enhanced_features, self.mid_dim),
            nn.Hardswish(),
            nn.Linear(self.mid_dim, self.mid_dim),
            nn.Hardswish(),
        )
        self.projection_final = nn.Sequential(
            nn.Linear(self.num_final_features, self.mid_dim),
            nn.Hardswish(),
        )
        self.ensemble_classifier_fc = nn.Sequential(
            nn.Linear(self.mid_dim * 2, self.mid_dim),
            nn.Hardswish(),
            nn.Linear(self.mid_dim, self.num_classes),
        )

        dropout_rate = model_config.get('dropout_rate', 0.25)
        dropout_rate_final = model_config.get('dropout_rate_final', 0.5)
        self.dropout = nn.Dropout(dropout_rate, inplace=True)
        self.dropout_final = nn.Dropout(dropout_rate_final, inplace=True)

    def features(self, data_dict: dict) -> dict:
        """
        Extract multi-layer features from backbone.

        Returns intermediate layer outputs (b1-b7), final features, and logit.
        """
        x = data_dict["image"]
        layer_output = {}
        for name, module in self.backbone.efficientnet.named_children():
            if name == "_avg_pooling":
                layer_output["final"] = x
                break
            elif name != "_blocks":
                x = module(x)
            else:
                for i in range(len(module)):
                    x = module[i](x)
                    if i == self.block_layer["b1"]:
                        layer_output["b1"] = x
                    elif i == self.block_layer["b2"]:
                        layer_output["b2"] = x
                    elif i == self.block_layer["b3"]:
                        layer_output["b3"] = x
                    elif i == self.block_layer["b4"]:
                        layer_output["b4"] = x
                    elif i == self.block_layer["b5"]:
                        layer_output["b5"] = x
                    elif i == self.block_layer["b6"]:
                        layer_output["b6"] = x
                    elif i == self.block_layer["b7"]:
                        layer_output["b7"] = x

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        layer_output["logit"] = self.backbone.last_layer(x)
        return layer_output

    def forward(self, x):
        """Not used directly - forward logic is in adapter."""
        raise NotImplementedError("Use MultiAttentionAdapter.forward instead of MultiAttentionModel.forward.")


# ============================================================================
# Attention Modules (from original multi-attention implementation)
# ============================================================================

class AttentionMap(nn.Module):
    """Generate attention maps from deep features."""

    def __init__(self, in_channels, num_attention):
        super(AttentionMap, self).__init__()
        self.register_buffer('mask', torch.zeros([1, 1, 24, 24]))
        self.mask[0, 0, 2:-2, 2:-2] = 1
        self.num_attentions = num_attention
        self.conv_extract = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv2 = nn.Conv2d(in_channels, num_attention, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_attention)

    def forward(self, x):
        if self.num_attentions == 0:
            return torch.ones([x.shape[0], 1, 1, 1], device=x.device)

        x = self.conv_extract(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x) + 1
        mask = F.interpolate(self.mask, (x.shape[2], x.shape[3]), mode='nearest')
        return x * mask


class AttentionPooling(nn.Module):
    """Bilinear Attention Pooling."""

    def __init__(self):
        super().__init__()

    def forward(self, features, attentions, norm=2):
        feature_size = features.size()[-2:]
        attention_size = attentions.size()[-2:]
        if feature_size != attention_size:
            attentions = F.interpolate(attentions, size=feature_size, mode='bilinear', align_corners=True)

        if len(features.shape) == 4:
            feature_matrix = torch.einsum('imjk,injk->imn', attentions, features)
        else:
            feature_matrix = torch.einsum('imjk,imnjk->imn', attentions, features)

        if norm == 1:
            w = torch.sum(attentions + 1e-8, dim=(2, 3)).unsqueeze(-1)
            feature_matrix = feature_matrix / w
        elif norm == 2:
            feature_matrix = F.normalize(feature_matrix, p=2, dim=-1)

        return feature_matrix


class TextureEnhanceV1(nn.Module):
    """
    Texture Enhancement V1 - DenseNet-style texture feature extraction.
    """

    def __init__(self, num_features, num_attentions):
        super().__init__()
        self.output_features = num_features * 4
        self.output_features_d = num_features
        self.conv0 = nn.Conv2d(num_features, num_features, 1)
        self.conv1 = nn.Conv2d(num_features, num_features, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_features)
        self.conv2 = nn.Conv2d(num_features * 2, num_features, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * num_features)
        self.conv3 = nn.Conv2d(num_features * 3, num_features, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(3 * num_features)
        self.conv_last = nn.Conv2d(num_features * 4, num_features * 4, 1)
        self.bn4 = nn.BatchNorm2d(4 * num_features)
        self.bn_last = nn.BatchNorm2d(num_features * 4)

    def forward(self, feature_maps, attention_maps=(1, 1)):
        _, _, H, W = feature_maps.shape
        if isinstance(attention_maps, tuple):
            attention_size = (int(H * attention_maps[0]), int(W * attention_maps[1]))
        else:
            attention_size = (attention_maps.shape[2], attention_maps.shape[3])
        feature_maps_d = F.adaptive_avg_pool2d(feature_maps, attention_size)
        feature_maps = feature_maps - F.interpolate(
            feature_maps_d, (feature_maps.shape[2], feature_maps.shape[3]), mode='nearest'
        )
        feature_maps0 = self.conv0(feature_maps)
        feature_maps1 = self.conv1(F.relu(self.bn1(feature_maps0), inplace=True))
        feature_maps1_ = torch.cat([feature_maps0, feature_maps1], dim=1)
        feature_maps2 = self.conv2(F.relu(self.bn2(feature_maps1_), inplace=True))
        feature_maps2_ = torch.cat([feature_maps1_, feature_maps2], dim=1)
        feature_maps3 = self.conv3(F.relu(self.bn3(feature_maps2_), inplace=True))
        feature_maps3_ = torch.cat([feature_maps2_, feature_maps3], dim=1)
        feature_maps = self.bn_last(self.conv_last(F.relu(self.bn4(feature_maps3_), inplace=True)))
        return feature_maps, feature_maps_d


class TextureEnhanceV2(nn.Module):
    """
    Texture Enhancement V2 - Attention-aware grouped texture extraction.
    """

    def __init__(self, num_features, num_attentions):
        super().__init__()
        self.output_features = num_features
        self.output_features_d = num_features
        self.conv_extract = nn.Conv2d(num_features, num_features, 3, padding=1)
        self.conv0 = nn.Conv2d(
            num_features * num_attentions, num_features * num_attentions, 5, padding=2, groups=num_attentions
        )
        self.conv1 = nn.Conv2d(
            num_features * num_attentions, num_features * num_attentions, 3, padding=1, groups=num_attentions
        )
        self.bn1 = nn.BatchNorm2d(num_features * num_attentions)
        self.conv2 = nn.Conv2d(
            num_features * 2 * num_attentions, num_features * num_attentions, 3, padding=1, groups=num_attentions
        )
        self.bn2 = nn.BatchNorm2d(2 * num_features * num_attentions)
        self.conv3 = nn.Conv2d(
            num_features * 3 * num_attentions, num_features * num_attentions, 3, padding=1, groups=num_attentions
        )
        self.bn3 = nn.BatchNorm2d(3 * num_features * num_attentions)
        self.conv_last = nn.Conv2d(
            num_features * 4 * num_attentions, num_features * num_attentions, 1, groups=num_attentions
        )
        self.bn4 = nn.BatchNorm2d(4 * num_features * num_attentions)
        self.bn_last = nn.BatchNorm2d(num_features * num_attentions)
        self.M = num_attentions

    def cat(self, a, b):
        B, _, H, W = a.shape
        return torch.cat(
            [a.reshape(B, self.M, -1, H, W), b.reshape(B, self.M, -1, H, W)], dim=2
        ).reshape(B, -1, H, W)

    def forward(self, feature_maps, attention_maps=(1, 1)):
        B, N, H, W = feature_maps.shape
        if isinstance(attention_maps, tuple):
            attention_size = (int(H * attention_maps[0]), int(W * attention_maps[1]))
        else:
            attention_size = (attention_maps.shape[2], attention_maps.shape[3])
        feature_maps = self.conv_extract(feature_maps)
        feature_maps_d = F.adaptive_avg_pool2d(feature_maps, attention_size)
        if feature_maps.size(2) > feature_maps_d.size(2):
            feature_maps = feature_maps - F.interpolate(
                feature_maps_d, (feature_maps.shape[2], feature_maps.shape[3]), mode='nearest'
            )
        if not isinstance(attention_maps, tuple):
            attn_weights = torch.tanh(
                F.interpolate(attention_maps.detach(), (H, W), mode='bilinear', align_corners=True)
            ).unsqueeze(2)
            feature_maps = (feature_maps.unsqueeze(1) * attn_weights).reshape(B, -1, H, W)
        else:
            feature_maps = feature_maps.unsqueeze(1).expand(B, self.M, N, H, W).reshape(B, -1, H, W)

        feature_maps0 = self.conv0(feature_maps)
        feature_maps1 = self.conv1(F.relu(self.bn1(feature_maps0), inplace=True))
        feature_maps1_ = self.cat(feature_maps0, feature_maps1)
        feature_maps2 = self.conv2(F.relu(self.bn2(feature_maps1_), inplace=True))
        feature_maps2_ = self.cat(feature_maps1_, feature_maps2)
        feature_maps3 = self.conv3(F.relu(self.bn3(feature_maps2_), inplace=True))
        feature_maps3_ = self.cat(feature_maps2_, feature_maps3)
        feature_maps = F.relu(
            self.bn_last(self.conv_last(F.relu(self.bn4(feature_maps3_), inplace=True))), inplace=True
        )
        feature_maps = feature_maps.reshape(B, -1, N, H, W)
        return feature_maps, feature_maps_d


# ============================================================================
# AGDA - Attention-Guided Data Augmentation
# ============================================================================

class AGDA(nn.Module):
    """
    Attention-Guided Data Augmentation.

    Uses attention maps to guide data augmentation during training,
    applying soft dropout based on attended regions.
    """

    def __init__(self, kernel_size, dilation, sigma, threshold, zoom, scale_factor, noise_rate):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.sigma = sigma
        self.noise_rate = noise_rate
        self.scale_factor = scale_factor
        self.threshold = threshold
        self.zoom = zoom
        self.filter = kornia.filters.GaussianBlur2d(
            (self.kernel_size, self.kernel_size), (self.sigma, self.sigma)
        )

    def mod_func(self, x):
        threshold = random.uniform(*self.threshold) if isinstance(self.threshold, list) else self.threshold
        zoom = random.uniform(*self.zoom) if isinstance(self.zoom, list) else self.zoom
        zero_t = torch.zeros((), device=x.device, dtype=x.dtype)
        thresh_t = torch.as_tensor(threshold, device=x.device, dtype=x.dtype)
        zoom_t = torch.as_tensor(zoom, device=x.device, dtype=x.dtype)
        bottom = torch.sigmoid((zero_t - thresh_t) * zoom_t)
        return (torch.sigmoid((x - thresh_t) * zoom_t) - bottom) / (1.0 - bottom)

    def soft_drop2(self, x, attention_map):
        with torch.no_grad():
            attention_map = self.mod_func(attention_map)
            _, _, H, W = x.size()
            xs = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=True)
            xs = self.filter(xs)
            xs = xs + torch.randn_like(xs) * self.noise_rate
            xs = F.interpolate(xs, (H, W), mode='bilinear', align_corners=True)
            return x * (1.0 - attention_map) + xs * attention_map

    def agda(self, X, attention_map):
        with torch.no_grad():
            attention_weight = torch.sum(attention_map, dim=(2, 3))
            attention_map = F.interpolate(attention_map, (X.size(2), X.size(3)), mode="bilinear", align_corners=True)
            attention_weight = torch.sqrt(attention_weight + 1.0)
            index = torch.distributions.categorical.Categorical(attention_weight).sample()
            index1 = index.view(-1, 1, 1, 1).repeat(1, 1, X.size(2), X.size(3))
            attention_map = torch.gather(attention_map, 1, index1)
            atten_max = torch.max(attention_map.view(attention_map.shape[0], 1, -1), 2)[0] + 1e-8
            attention_map = attention_map / atten_max.view(attention_map.shape[0], 1, 1, 1)
            return self.soft_drop2(X, attention_map), index
