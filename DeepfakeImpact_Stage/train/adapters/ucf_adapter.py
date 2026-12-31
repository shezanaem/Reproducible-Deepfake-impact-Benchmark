"""
UCF Adapter - Uncovering Common Features for Generalizable Deepfake Detection

This file contains the UCF method implementation including:
1. UCF Model with dual encoders (forgery & content) using Xception backbone
2. Conditional GAN components for reconstruction
3. Multi-task learning (common + specific features)
4. UCF Adapter for the benchmark framework

Reference:
@article{yan2023ucf,
  title={UCF: Uncovering Common Features for Generalizable Deepfake Detection},
  author={Yan, Zhiyuan and Zhang, Yong and Fan, Yanbo and Wu, Baoyuan},
  journal={arXiv preprint arXiv:2304.13949},
  year={2023}
}
"""

import logging
import os
import random
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter
from .registry import ADAPTER
from backbone import XceptionBackbone

logger = logging.getLogger(__name__)


# ============================================================================
# UCF Adapter
# ============================================================================

@ADAPTER.register_module(module_name='ucf')
class UCFAdapter(BaseAdapter):
    """
    UCF Adapter - Self-contained implementation.

    This adapter includes all components needed for UCF:
    - Xception backbone (dual encoders)
    - Conditional GAN for reconstruction
    - Multi-task learning (common + specific features)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.current_epoch = 0

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build UCF model."""
        model_config = config.get('model', {})
        backbone_config = config.get('backbone_config', {})
        dataset_config = config.get('dataset', {})

        num_classes = backbone_config.get('num_classes', model_config.get('num_classes', 2))
        encoder_feat_dim = model_config.get('encoder_feat_dim', 512)
        dropout = backbone_config.get('dropout', model_config.get('dropout', False))

        train_methods = dataset_config.get('manipulation_methods', [])
        specific_task_number = max(2, len(train_methods) + 1)

        model = UCFModel(
            num_classes=num_classes,
            encoder_feat_dim=encoder_feat_dim,
            specific_task_number=specific_task_number,
            dropout=dropout,
        )

        pretrained = model_config.get('pretrained', None)
        if pretrained is not None and pretrained != '':
            logger.info("[UCF] Loading pretrained Xception weights from %s", pretrained)
            model.load_pretrained_backbone(pretrained)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build UCF loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def set_epoch(self, epoch: int):
        """Set current epoch (for training schedule)."""
        self.current_epoch = epoch
        if hasattr(self.model, 'set_epoch'):
            self.model.set_epoch(epoch)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Expects paired training batches (B*2, C, H, W) or single images (B, C, H, W).
        """
        pred_dict = self.model(data_dict, inference=inference or not self.training)
        if 'cls' in pred_dict:
            pred_dict['prob'] = torch.softmax(pred_dict['cls'], dim=1)
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute UCF losses."""
        if self.training and 'label_spe' in data_dict and 'recontruction_imgs' in pred_dict:
            loss_dict = self._get_train_losses(data_dict, pred_dict)
        else:
            loss_dict = self._get_test_losses(data_dict, pred_dict)

        overall_loss = loss_dict.get('overall', loss_dict.get('common', None))
        if overall_loss is None:
            raise ValueError("UCF loss_dict must contain 'overall' or 'common' key")

        return overall_loss, loss_dict

    def _get_train_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute training losses."""
        images = data_dict['image']
        if images.dim() == 5:
            b, pair, c, h, w = images.shape
            cat_data = images.view(b * pair, c, h, w)
        else:
            cat_data = images

        real_img, fake_img = cat_data.chunk(2, dim=0)

        reconstruction_image_1, reconstruction_image_2, self_reconstruction_image_1, self_reconstruction_image_2 = (
            pred_dict['recontruction_imgs']
        )

        label = data_dict['label']
        label_spe = data_dict['label_spe']
        if label.dim() == 2:
            label = label.view(-1)
        if label_spe.dim() == 2:
            label_spe = label_spe.view(-1)

        pred = pred_dict['cls']
        pred_spe = pred_dict['cls_spe']

        loss_sha = self.loss_func['cls'](pred, label)
        loss_spe = self.loss_func['spe'](pred_spe, label_spe)

        loss_reconstruction = (
            self.loss_func['rec'](fake_img, self_reconstruction_image_1)
            + self.loss_func['rec'](real_img, self_reconstruction_image_2)
            + self.loss_func['rec'](fake_img, reconstruction_image_2)
            + self.loss_func['rec'](real_img, reconstruction_image_1)
        )

        common_features = pred_dict['feat']
        specific_features = pred_dict['feat_spe']
        loss_con = self.loss_func['con'](common_features, specific_features, label_spe)

        overall = loss_sha + 0.1 * loss_spe + 0.3 * loss_reconstruction + 0.05 * loss_con
        return {
            'overall': overall,
            'common': loss_sha,
            'specific': loss_spe,
            'reconstruction': loss_reconstruction,
            'contrastive': loss_con,
        }

    def _get_test_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute test/validation classification loss."""
        label = data_dict['label']
        if label.dim() == 2:
            label = label.view(-1)
        pred = pred_dict['cls']
        loss = self.loss_func['cls'](pred, label)
        return {'overall': loss, 'common': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for UCF."""
        probs = pred_dict['prob']
        preds = torch.argmax(probs, dim=1)

        labels = data_dict['label']
        if labels.dim() == 2:
            labels = labels.view(-1)

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0),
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
        """Return keys that need to be moved to device for UCF."""
        return ['image', 'label', 'label_spe']


# ============================================================================
# UCF Model
# ============================================================================

class UCFModel(nn.Module):
    """UCF Model with dual encoders and conditional GAN."""

    def __init__(self, num_classes=2, encoder_feat_dim=512, specific_task_number=5, dropout=False):
        super().__init__()
        self.num_classes = num_classes
        self.encoder_feat_dim = encoder_feat_dim
        self.half_fingerprint_dim = encoder_feat_dim // 2
        self.specific_task_number = specific_task_number

        self.encoder_f = XceptionBackbone(num_classes=num_classes, dropout=dropout)
        self.encoder_c = XceptionBackbone(num_classes=num_classes, dropout=dropout)

        self.lr = nn.LeakyReLU(inplace=True)
        self.do = nn.Dropout(0.2)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.con_gan = Conditional_UNet()

        self.head_spe = Head(
            in_f=self.half_fingerprint_dim,
            hidden_dim=self.encoder_feat_dim,
            out_f=specific_task_number,
        )
        self.head_sha = Head(
            in_f=self.half_fingerprint_dim,
            hidden_dim=self.encoder_feat_dim,
            out_f=num_classes,
        )

        self.block_spe = Conv2d1x1(
            in_f=self.encoder_feat_dim,
            hidden_dim=self.half_fingerprint_dim,
            out_f=self.half_fingerprint_dim,
        )
        self.block_sha = Conv2d1x1(
            in_f=self.encoder_feat_dim,
            hidden_dim=self.half_fingerprint_dim,
            out_f=self.half_fingerprint_dim,
        )

    def load_pretrained_backbone(self, pretrained_path):
        """Load pretrained weights for both Xception encoders."""
        if not os.path.exists(pretrained_path):
            logger.warning("Pretrained Xception weights not found at: %s", pretrained_path)
            return

        try:
            raw_sd = torch.load(pretrained_path, map_location='cpu', weights_only=True)
        except TypeError:
            raw_sd = torch.load(pretrained_path, map_location='cpu')

        state_dict = raw_sd['state_dict'] if isinstance(raw_sd, dict) and 'state_dict' in raw_sd else raw_sd
        cleaned = {}
        for name, weights in state_dict.items():
            clean_name = name.replace('module.', '')
            if 'fc' in clean_name:
                continue
            if 'pointwise' in clean_name and weights.ndim == 2:
                weights = weights.unsqueeze(-1).unsqueeze(-1)
            cleaned[clean_name] = weights

        self.encoder_f.load_state_dict(cleaned, strict=False)
        self.encoder_c.load_state_dict(cleaned, strict=False)
        logger.info("Loaded pretrained Xception weights successfully.")

    def forward(self, data_dict: dict, inference=False) -> dict:
        """Forward pass."""
        cat_data = data_dict['image']

        f_all = self.encoder_f.features(cat_data)
        c_all = self.encoder_c.features(cat_data)

        f_spe = self.block_spe(f_all)
        f_share = self.block_sha(f_all)

        if inference or not self.training:
            out_sha, sha_feat = self.head_sha(f_share)
            return {'cls': out_sha, 'feat': sha_feat}

        bs = f_share.size(0)
        if random.random() < 0.7 and bs > 1:
            idx_list = list(range(bs))
            random.shuffle(idx_list)
            f_spe = f_spe[idx_list]

        f2, f1 = f_spe.chunk(2, dim=0)
        c2, c1 = c_all.chunk(2, dim=0)

        self_reconstruction_image_1 = self.con_gan(f1, c1)
        self_reconstruction_image_2 = self.con_gan(f2, c2)
        reconstruction_image_1 = self.con_gan(f1, c2)
        reconstruction_image_2 = self.con_gan(f2, c1)

        out_spe, spe_feat = self.head_spe(f_spe)
        out_sha, sha_feat = self.head_sha(f_share)

        return {
            'cls': out_sha,
            'cls_spe': out_spe,
            'feat': sha_feat,
            'feat_spe': spe_feat,
            'recontruction_imgs': (
                reconstruction_image_1,
                reconstruction_image_2,
                self_reconstruction_image_1,
                self_reconstruction_image_2,
            ),
        }


# ============================================================================
# Network Components
# ============================================================================

class Conv2d1x1(nn.Module):
    """1x1 Convolution block."""

    def __init__(self, in_f, hidden_dim, out_f):
        super().__init__()
        self.conv2d = nn.Sequential(
            nn.Conv2d(in_f, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_f, 1, 1),
        )

    def forward(self, x):
        return self.conv2d(x)


class Head(nn.Module):
    """Classification head."""

    def __init__(self, in_f, hidden_dim, out_f):
        super().__init__()
        self.do = nn.Dropout(0.2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_f, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, out_f),
        )

    def forward(self, x):
        bs = x.size(0)
        x_feat = self.pool(x).view(bs, -1)
        x = self.do(self.mlp(x_feat))
        return x, x_feat


class AdaIN(nn.Module):
    """Adaptive Instance Normalization."""

    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def c_norm(self, x, bs, ch):
        x_var = x.var(dim=-1) + self.eps
        x_std = x_var.sqrt().view(bs, ch, 1, 1)
        x_mean = x.mean(dim=-1).view(bs, ch, 1, 1)
        return x_std, x_mean

    def forward(self, x, y):
        assert x.size(0) == y.size(0)
        size = x.size()
        bs, ch = size[:2]
        x_ = x.view(bs, ch, -1)
        y_ = y.reshape(bs, ch, -1)
        x_std, x_mean = self.c_norm(x_, bs, ch)
        y_std, y_mean = self.c_norm(y_, bs, ch)
        return ((x - x_mean.expand(size)) / x_std.expand(size)) * y_std.expand(size) + y_mean.expand(size)


def r_double_conv(in_channels, out_channels):
    """Double convolution block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class Conditional_UNet(nn.Module):
    """Conditional U-Net for image reconstruction."""

    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dropout = nn.Dropout(p=0.3)

        self.adain3 = AdaIN()
        self.adain2 = AdaIN()
        self.adain1 = AdaIN()

        self.dconv_up3 = r_double_conv(512, 256)
        self.dconv_up2 = r_double_conv(256, 128)
        self.dconv_up1 = r_double_conv(128, 64)

        self.conv_last = nn.Conv2d(64, 3, 1)
        self.up_last = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.activation = nn.Tanh()

    def forward(self, c, x):
        """c is style, x is content."""
        x = self.dconv_up3(self.dropout(self.upsample(self.adain3(x, c))))
        c = self.dconv_up3(self.dropout(self.upsample(c)))

        x = self.dconv_up2(self.dropout(self.upsample(self.adain2(x, c))))
        c = self.dconv_up2(self.dropout(self.upsample(c)))

        x = self.dconv_up1(self.dropout(self.upsample(self.adain1(x, c))))
        return self.activation(self.up_last(self.conv_last(x)))
