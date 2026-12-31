"""
UIA-ViT Adapter - Self-Contained Implementation

This file contains the complete UIA-ViT method implementation including:
1. Vision Transformer backbone (Patch Embedding, Attention, Block, etc.)
2. UIA-ViT specific forward logic (progressive localization, MVG statistics)
3. UIA-ViT Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{zhuang2020UIA,
  title={UIA-ViT: Unsupervised Inconsistency-Aware Method based on Vision Transformer
         for Face Forgery Detection},
  author={Zhuang, Wanyi and Chu, Qi and Tan, Zhentao and Liu, Qiankun and Yuan, Haojie
          and Miao, Changtao and Luo, Zixiang and Yu, Nenghai},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022},
}

Codes are based on GitHub repo https://github.com/wany0824/UIA-ViT
"""

import logging
import math
import os
from functools import partial
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf

try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# Feature Reservoir for efficient MVG feature accumulation
# ============================================================================

class _FeatureReservoir:
    """
    Fixed-size CPU reservoir for feature vectors using reservoir sampling.
    """

    def __init__(self, max_size: int, feature_dim: int):
        self.max_size = max_size
        self.feature_dim = feature_dim
        self.buffer = torch.empty(max_size, feature_dim)
        self.filled = 0
        self.total_seen = 0

    def add(self, features: torch.Tensor):
        """Add a batch of features using vectorized reservoir sampling."""
        features = features.detach().cpu().float()
        n = features.shape[0]
        if n == 0:
            return

        if self.filled < self.max_size:
            space = min(n, self.max_size - self.filled)
            self.buffer[self.filled:self.filled + space] = features[:space]
            self.filled += space
            self.total_seen += space
            features = features[space:]
            n = features.shape[0]

        if n == 0:
            return

        indices = torch.arange(n, dtype=torch.float64) + self.total_seen + 1
        probs = self.max_size / indices
        keep_mask = torch.rand(n, dtype=torch.float64) < probs
        kept = features[keep_mask]
        if kept.shape[0] > 0:
            positions = torch.randint(0, self.max_size, (kept.shape[0],))
            self.buffer[positions] = kept
        self.total_seen += n

    def get_features(self) -> torch.Tensor:
        """Return the collected feature vectors."""
        return self.buffer[:self.filled]

    def clear(self):
        """Reset the reservoir."""
        self.filled = 0
        self.total_seen = 0

    def __len__(self):
        return self.filled


# ============================================================================
# UIA-ViT Adapter
# ============================================================================

@ADAPTER.register_module(module_name='uia_vit')
class UIAViTAdapter(BaseAdapter):
    """
    UIA-ViT Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        self.batch_cnt = 0
        self.real_inv_covariance, self.fake_inv_covariance = None, None
        self.real_feature_mean, self.fake_feature_mean = None, None

        super().__init__(config)

        self._batch_per_epoch = config.get('batch_per_epoch', None)
        self._num_epochs = config.get('training', {}).get('num_epochs', 10)
        self._current_epoch = 0

        self._max_mvg_features = config.get('uia_vit', {}).get('max_mvg_features', 10000)
        feat_dim = config.get('model', {}).get('embed_dim', 768)
        self._real_reservoir = _FeatureReservoir(self._max_mvg_features, feat_dim)
        self._fake_reservoir = _FeatureReservoir(self._max_mvg_features, feat_dim)

        pcl_weights = config.get('loss', {}).get('pcl_weights', [0.06, 0.05, 0.5])
        self.loss_weight = pcl_weights

    def set_epoch(self, epoch):
        """Called at the start of each epoch to auto-detect batch_per_epoch if unset."""
        if epoch > 0 and self._batch_per_epoch is None and self.batch_cnt > 0:
            self._batch_per_epoch = self.batch_cnt
            logger.info("[UIA-ViT] Auto-detected batch_per_epoch = %d", self._batch_per_epoch)
        self._current_epoch = epoch

    @property
    def batch_per_epoch(self):
        if self._batch_per_epoch is None:
            raise RuntimeError(
                "[UIA-ViT] batch_per_epoch not set. "
                "Ensure the training loop sets adapter.batch_per_epoch = len(train_loader) before training."
            )
        return self._batch_per_epoch

    @batch_per_epoch.setter
    def batch_per_epoch(self, value):
        self._batch_per_epoch = value

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build VisionTransformer backbone with UIA-ViT modifications."""
        model_config = config.get('model', {})
        dataset_config = config.get('dataset', {})

        model = VisionTransformer(
            img_size=dataset_config.get('resolution', model_config.get('resolution', 224)),
            patch_size=model_config.get('patch_size', 16),
            embed_dim=model_config.get('embed_dim', 768),
            depth=model_config.get('depth', 12),
            num_heads=model_config.get('num_heads', 12),
            mlp_ratio=model_config.get('mlp_ratio', 4.0),
            qkv_bias=model_config.get('qkv_bias', True),
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=model_config.get('num_class', model_config.get('num_classes', 2)),
        )

        pretrained = model_config.get('pretrained', None)
        if pretrained is not None and str(pretrained) != '':
            logger.info("[UIA-ViT] Loading pretrained weights from %s", pretrained)
            try:
                if str(pretrained).startswith(('http://', 'https://')):
                    try:
                        state_dict = torch.hub.load_state_dict_from_url(pretrained, map_location='cpu', weights_only=True)
                    except TypeError:
                        state_dict = torch.hub.load_state_dict_from_url(pretrained, map_location='cpu')
                elif os.path.exists(pretrained):
                    try:
                        state_dict = torch.load(pretrained, map_location='cpu', weights_only=True)
                    except TypeError:
                        state_dict = torch.load(pretrained, map_location='cpu')
                else:
                    logger.warning("[UIA-ViT] Pretrained source not found: %s", pretrained)
                    return model

                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head.')}
                model.load_state_dict(state_dict, strict=False)
                logger.info("[UIA-ViT] Pretrained weights loaded successfully")
            except Exception as exc:
                logger.warning("[UIA-ViT] Failed to load pretrained weights (%s): %s", pretrained, exc)

        return model

    def build_loss(self, config: Dict[str, Any]):
        """Build classification loss and PatchConsistencyLoss for UIA-ViT."""
        from loss import get_loss_function
        from loss.patch_consistency_loss import PatchConsistencyLoss

        cls_loss_func = get_loss_function(config)
        pcl_loss_func = PatchConsistencyLoss(
            c_real=self.model.c_real,
            c_fake=self.model.c_fake,
            c_cross=self.model.c_cross,
        )
        return {"cls": cls_loss_func, "pcl": pcl_loss_func}

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass for UIA-ViT."""
        uia_config = self.config.get('uia_vit', {})
        attn_blk = uia_config.get('attn_blk', [8, 9, 10, 11, 12])
        feat_blk = uia_config.get('feat_blk', 6)
        k = uia_config.get('k', 12)
        thr = uia_config.get('thr', 0.7)
        is_progressive = uia_config.get('is_progressive', 1)

        half_epoch = max(1, self.batch_per_epoch // 2) if (self.model.training and not inference) else None
        if half_epoch is not None and self.batch_cnt != 0 and self.batch_cnt % half_epoch == 0:
            if len(self._real_reservoir) > 1:
                real_feature_tensor = self._real_reservoir.get_features()
                self.real_inv_covariance = fit_inv_covariance(real_feature_tensor).cpu()
                self.real_feature_mean = real_feature_tensor.mean(dim=0).cpu()
                self._real_reservoir.clear()

            if len(self._fake_reservoir) > 1:
                fake_feature_tensor = self._fake_reservoir.get_features()
                self.fake_inv_covariance = fit_inv_covariance(fake_feature_tensor).cpu()
                self.fake_feature_mean = fake_feature_tensor.mean(dim=0).cpu()
                self._fake_reservoir.clear()

        total_steps = max(1, self.batch_per_epoch * max(1, self._num_epochs))
        step = (self.batch_cnt / total_steps) if (self.model.training and not inference) else 1.0

        pred, feature_patch, attention_map = self.model(
            data_dict["image"],
            step=step,
            attn_blk=attn_blk,
            feat_blk=feat_blk,
            k=k,
            thr=thr,
            is_progressive=is_progressive,
        )

        labels = data_dict.get("label", None)
        real_indices = torch.where(labels == 0)[0] if labels is not None else torch.empty(0, dtype=torch.long, device=pred.device)
        fake_indices = torch.where(labels == 1)[0] if labels is not None else torch.empty(0, dtype=torch.long, device=pred.device)

        if self.model.training and not inference:
            if len(real_indices) > 0:
                feature_patch_real = feature_patch[real_indices[:4]]
                b_r, h_r, w_r, c_r = feature_patch_real.size()
                self._real_reservoir.add(feature_patch_real.reshape(b_r * h_r * w_r, c_r))

            if len(fake_indices) > 0:
                h_grid, w_grid = feature_patch.shape[1], feature_patch.shape[2]
                h_start, h_end = max(0, min(3, h_grid)), max(0, min(11, h_grid))
                w_start, w_end = max(0, min(3, w_grid)), max(0, min(11, w_grid))
                feature_patch_fake = feature_patch[fake_indices[:4], h_start:h_end, w_start:w_end, :]
                if feature_patch_fake.numel() > 0:
                    b_f, h_f, w_f, c_f = feature_patch_fake.size()
                    self._fake_reservoir.add(feature_patch_fake.reshape(b_f * h_f * w_f, c_f))

        attention_map_real = (
            torch.sigmoid(torch.mean(attention_map[real_indices, :, 1:, 1:], dim=1))
            if len(real_indices) > 0
            else torch.empty(0, device=pred.device)
        )
        attention_map_fake = (
            torch.sigmoid(torch.mean(attention_map[fake_indices, :, 1:, 1:], dim=1))
            if len(fake_indices) > 0
            else torch.empty(0, device=pred.device)
        )

        prob = torch.softmax(pred, dim=1)[:, 1]
        pred_dict = {
            "cls": pred,
            "prob": prob,
            "feat": feature_patch,
            "attention_map_real": attention_map_real,
            "attention_map_fake": attention_map_fake,
        }

        if self.model.training and not inference:
            self.batch_cnt += 1

        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute classification loss and optional Patch Consistency Loss."""
        label = data_dict["label"].long()
        pred = pred_dict["cls"]
        ce_loss = self.loss_func["cls"](pred, label)
        loss_dict = {"ce_loss": ce_loss}

        has_mvg = (
            self.real_feature_mean is not None
            and self.real_inv_covariance is not None
            and self.fake_feature_mean is not None
            and self.fake_inv_covariance is not None
        )

        if self.batch_cnt > self.batch_per_epoch and self.model.training and has_mvg:
            pcl_loss = self.loss_func["pcl"](
                pred_dict["attention_map_real"],
                pred_dict["attention_map_fake"],
                pred_dict["feat"],
                self.real_feature_mean,
                self.real_inv_covariance,
                self.fake_feature_mean,
                self.fake_inv_covariance,
                label,
            )
            overall_loss = (
                ce_loss
                + self.loss_weight[0] * pcl_loss
                + self.loss_weight[1] * (1.0 / (torch.abs(self.model.c_real) + 1e-6) + 1.0 / (torch.abs(self.model.c_fake) + 1e-6))
                + self.loss_weight[2] * torch.abs(self.model.c_cross)
            )
            loss_dict["pcl_loss"] = pcl_loss
            loss_dict["c_real"] = self.model.c_real
            loss_dict["c_fake"] = self.model.c_fake
            loss_dict["c_cross"] = self.model.c_cross
        else:
            overall_loss = ce_loss

        loss_dict["overall"] = overall_loss
        return overall_loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for MetricsCalculator."""
        labels = data_dict['label']
        pred = pred_dict['cls']
        probs = torch.softmax(pred, dim=1)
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
        """Return keys that need to be moved to device for UIA-ViT."""
        return ['image', 'label']


# ============================================================================
# Vision Transformer Components
# ============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_qk = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn_qk.softmax(dim=-1))

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x, attn_qk


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x_attn, attn = self.attn(self.norm1(x))
        x = x + self.drop_path(x_attn)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, attn


class PatchEmbed(nn.Module):
    """Image to Patch Embedding."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Vision Transformer for UIA-ViT."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.c_real = nn.Parameter(torch.tensor(0.6))
        self.c_fake = nn.Parameter(torch.tensor(0.6))
        self.c_cross = nn.Parameter(torch.tensor(0.2))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.norm_middle = norm_layer(embed_dim)
        self.head = nn.Linear(embed_dim * 2, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def forward_features(self, x, attn_blk, feat_blk=None):
        if feat_blk is None:
            feat_blk = (attn_blk - 1) if isinstance(attn_blk, int) else (min(attn_blk) - 1)

        batch = x.shape[0]
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        tokens = self.pos_drop(torch.cat((cls_tokens, tokens), dim=1) + self.pos_embed)

        x_block = None
        attn_block = None
        attn_list = []

        for idx, blk in enumerate(self.blocks):
            if idx == feat_blk:
                x_block = self.norm_middle(tokens)
            tokens, attn = blk(tokens)
            if isinstance(attn_blk, int):
                if idx == attn_blk or idx == attn_blk - 1:
                    attn_block = attn
            elif isinstance(attn_blk, list) and (idx in attn_blk or (idx + 1) in attn_blk):
                attn_list.append(attn)

        tokens = self.norm(tokens)
        if x_block is None:
            x_block = tokens
        if isinstance(attn_blk, list):
            attn_block = torch.cat(attn_list, dim=1) if attn_list else attn

        grid_size = int(math.sqrt(x_block.size(1) - 1))
        x_patch_grid = x_block[:, 1:].reshape(x_block.size(0), grid_size, grid_size, x_block.size(2))
        return tokens, x_patch_grid, attn_block

    def forward(self, x, step=1.0, attn_blk=[8, 9, 10, 11, 12], feat_blk=6, k=12, thr=0.7, is_progressive=1):
        tokens, feat_block, attn_block = self.forward_features(x, attn_blk, feat_blk)

        x_cls, x_patch = tokens[:, 0], tokens[:, 1:]
        batch, num_patches, _ = x_patch.shape
        localization_map = torch.sigmoid(torch.mean(attn_block[:, :, 0, 1:], dim=1))

        if is_progressive:
            if step < 1.0 / 8.0:
                weights = torch.full((batch, 1, num_patches), 1.0 / num_patches, device=x_patch.device, dtype=x_patch.dtype)
            else:
                w = torch.sigmoid(torch.tensor(-k * (step - thr), device=x_patch.device, dtype=x_patch.dtype))
                uniform = torch.ones((batch, 1, num_patches), device=x_patch.device, dtype=x_patch.dtype)
                weights = (w * uniform + (1.0 - w) * localization_map.reshape(batch, 1, num_patches)) / num_patches
        else:
            weights = localization_map.reshape(batch, 1, num_patches) / num_patches

        fused = torch.cat([x_cls, torch.bmm(weights, x_patch).squeeze(1)], dim=-1)
        return self.head(fused), feat_block, attn_block


# ============================================================================
# Utility Functions
# ============================================================================

def fit_inv_covariance(samples: torch.Tensor) -> torch.Tensor:
    """Estimate precision (inverse covariance) matrix using Ledoit-Wolf shrinkage."""
    precision = LedoitWolf().fit(samples.detach().cpu().numpy()).precision_
    return torch.tensor(precision, device=samples.device, dtype=torch.float32)
