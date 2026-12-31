"""
MINTIME Adapter - Multi-Identity Size-Invariant TimeSformer (CVPR 2023).

Video-level deepfake detection method that:
1. Extracts spatial features using EfficientNet-B0 (frozen or fine-tuned)
2. Feeds features to a Divided Space-Time Attention Transformer
3. Uses size embeddings, positional embeddings, and identity masks

Simplified for Gen_Deepfake benchmark (single identity per video):
- Identity mask: all frames attend to all frames (single identity)
- Size embedding: fixed mid-range value (pre-cropped faces)
- Mask: all frames valid (no padding)

Reference: MINTIME-Multi-Identity-size-iNvariant-TIMEsformer-for-Video-Deepfake-Detection-main/
"""

import os
import logging
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.nn.init import trunc_normal_

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)

try:
    from efficientnet_pytorch import EfficientNet
    EFFICIENTNET_AVAILABLE = True
except ImportError:
    EFFICIENTNET_AVAILABLE = False
    logger.warning(
        "efficientnet_pytorch not installed. Install with: pip install efficientnet_pytorch"
    )


# ============================================================================
# Helper modules (from original MINTIME code)
# ============================================================================

def exists(val):
    return val is not None


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim)
        )

    def forward(self, x):
        return self.net(x)


def _attn(q, k, v, mask=None):
    sim = torch.einsum('b i d, b j d -> b i j', q, k)
    if exists(mask):
        max_neg_value = -torch.finfo(sim.dtype).max
        sim.masked_fill_(~mask, max_neg_value)
    attn = sim.softmax(dim=-1)
    out = torch.einsum('b i j, b j d -> b i d', attn, v)
    return out, attn


class MINTIMEAttention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, dropout=0.):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        inner_dim = dim_head * heads
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, einops_from, einops_to, mask=None, cls_mask=None,
                identities_mask=None, rot_emb=None, **einops_dims):
        h = self.heads
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))
        q = q * self.scale

        (cls_q, q_), (cls_k, k_), (cls_v, v_) = map(lambda t: (t[:, :1], t[:, 1:]), (q, k, v))

        cls_out, cls_attentions = _attn(cls_q, k, v, mask=cls_mask)

        q_, k_, v_ = map(
            lambda t: rearrange(t, f'{einops_from} -> {einops_to}', **einops_dims),
            (q_, k_, v_)
        )

        r = q_.shape[0] // cls_k.shape[0]
        cls_k, cls_v = map(lambda t: repeat(t, 'b () d -> (b r) () d', r=r), (cls_k, cls_v))
        k_ = torch.cat((cls_k, k_), dim=1)
        v_ = torch.cat((cls_v, v_), dim=1)

        out, attentions = _attn(q_, k_, v_, mask=mask)
        out = rearrange(out, f'{einops_to} -> {einops_from}', **einops_dims)
        out = torch.cat((cls_out, out), dim=1)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out), cls_attentions


# ============================================================================
# Size Invariant TimeSformer
# ============================================================================

class SizeInvariantTimeSformer(nn.Module):
    """Divided Space-Time Attention Transformer for video deepfake detection."""

    def __init__(self, dim=512, num_frames=16, num_patches=49, num_classes=1,
                 channels=1280, depth=9, heads=8, dim_head=64,
                 attn_dropout=0., ff_dropout=0.,
                 enable_size_emb=True, enable_pos_emb=True):
        super().__init__()
        self.dim = dim
        self.num_frames = num_frames
        self.num_patches = num_patches
        self.channels = channels
        self.enable_size_emb = enable_size_emb
        self.enable_pos_emb = enable_pos_emb

        num_positions = num_frames * channels
        self.to_patch_embedding = nn.Linear(channels, dim)
        self.cls_token = nn.Parameter(torch.randn(1, dim))
        self.pos_emb = nn.Embedding(num_positions + 1, dim)
        if enable_size_emb:
            self.size_emb = nn.Embedding(num_positions + 1, dim)

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            ff = FeedForward(dim, dropout=ff_dropout)
            time_attn = MINTIMEAttention(dim, dim_head=dim_head, heads=heads, dropout=attn_dropout)
            spatial_attn = MINTIMEAttention(dim, dim_head=dim_head, heads=heads, dropout=attn_dropout)
            time_attn, spatial_attn, ff = map(lambda t: PreNorm(dim, t), (time_attn, spatial_attn, ff))
            self.layers.append(nn.ModuleList([time_attn, spatial_attn, ff]))

        self.to_out = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

        trunc_normal_(self.pos_emb.weight, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        if enable_size_emb:
            trunc_normal_(self.size_emb.weight, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, mask=None, identities_mask=None, size_embedding=None, positions=None):
        b, f, c, h, w = x.shape
        device = x.device
        n = h * w

        x = rearrange(x, 'b f c h w -> b (f h w) c')
        tokens = self.to_patch_embedding(x)

        cls_token = repeat(self.cls_token, 'n d -> b n d', b=b)
        x = torch.cat((cls_token, tokens), dim=1)

        if self.enable_pos_emb and positions is not None:
            x = x + self.pos_emb(positions)
        else:
            x = x + self.pos_emb(torch.arange(x.shape[1], device=device))

        if self.enable_size_emb and size_embedding is not None:
            size_emb = repeat(size_embedding, 'b f -> b f p', p=self.num_patches)
            size_emb = rearrange(size_emb, 'b f p -> b (f p)')
            cls_zeros = torch.zeros(b, 1, device=device, dtype=torch.long)
            size_emb = torch.cat((cls_zeros, size_emb.long()), dim=1)
            x = x + self.size_emb(size_emb)

        heads = self.layers[0][0].fn.heads
        frame_mask = repeat(mask, 'b f1 -> b f2 f1', f2=self.num_frames)
        if identities_mask is not None:
            frame_mask = torch.logical_and(frame_mask, identities_mask)
        frame_mask = F.pad(frame_mask, (1, 0), value=True)
        frame_mask = repeat(frame_mask, 'b f1 f2 -> (b h n) f1 f2', n=n, h=heads)

        cls_attn_mask = repeat(mask, 'b f -> (b h) () (f n)', n=n, h=heads)
        cls_attn_mask = F.pad(cls_attn_mask, (1, 0), value=True)

        for (time_attn, spatial_attn, ff) in self.layers:
            y, _ = time_attn(x, 'b (f n) d', '(b n) f d', n=n,
                             mask=frame_mask, cls_mask=cls_attn_mask)
            x = x + y
            y, _ = spatial_attn(x, 'b (f n) d', '(b f) n d', f=f,
                                cls_mask=cls_attn_mask)
            x = x + y
            x = ff(x) + x

        cls_token = x[:, 0]
        return self.to_out(cls_token)


# ============================================================================
# Combined Model (Feature Extractor + Transformer)
# ============================================================================

class MINTIMEModel(nn.Module):
    """Combined EfficientNet-B0 feature extractor + SizeInvariantTimeSformer."""

    def __init__(self, model_config):
        super().__init__()
        self.num_frames = model_config.get('num_frames', 16)
        self.num_patches = model_config.get('num_patches', 49)
        channels = model_config.get('channels', 1280)
        freeze_backbone = model_config.get('freeze_backbone', False)

        pretrained_backbone = model_config.get('pretrained_backbone', 'imagenet')
        if pretrained_backbone == 'imagenet':
            self.feature_extractor = EfficientNet.from_pretrained('efficientnet-b0')
        else:
            self.feature_extractor = EfficientNet.from_name('efficientnet-b0')
            if pretrained_backbone and pretrained_backbone != 'none' and os.path.exists(pretrained_backbone):
                self.feature_extractor.load_state_dict(
                    torch.load(pretrained_backbone, map_location='cpu'), strict=False
                )

        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.transformer = SizeInvariantTimeSformer(
            dim=model_config.get('dim', 512),
            num_frames=self.num_frames,
            num_patches=self.num_patches,
            num_classes=model_config.get('num_classes', 1),
            channels=channels,
            depth=model_config.get('depth', 9),
            heads=model_config.get('heads', 8),
            dim_head=model_config.get('dim_head', 64),
            attn_dropout=model_config.get('attn_dropout', 0.),
            ff_dropout=model_config.get('ff_dropout', 0.),
            enable_size_emb=model_config.get('enable_size_emb', True),
            enable_pos_emb=model_config.get('enable_pos_emb', True),
        )

    def forward(self, x, mask, identities_mask, size_embedding, positions):
        b, f = x.shape[:2]
        x = rearrange(x, 'b f c h w -> (b f) c h w')
        features = self.feature_extractor.extract_features(x)
        features = rearrange(features, '(b f) c h w -> b f c h w', b=b, f=f)

        return self.transformer(features, mask=mask, identities_mask=identities_mask,
                                size_embedding=size_embedding, positions=positions)


# ============================================================================
# MINTIME Adapter
# ============================================================================

MINTIME_SIZE_RANGE = 5
MINTIME_SIZE_EMB_DICT = [
    (1 + i * MINTIME_SIZE_RANGE, (i + 1) * MINTIME_SIZE_RANGE) if i != 0
    else (0, MINTIME_SIZE_RANGE) for i in range(20)
]


@ADAPTER.register_module(module_name='mintime')
class MINTIMEAdapter(BaseAdapter):
    """
    MINTIME Adapter - Multi-Identity Size-Invariant TimeSformer.
    """

    def __init__(self, config: Dict[str, Any]):
        if not EFFICIENTNET_AVAILABLE:
            raise ImportError(
                "MINTIME requires efficientnet_pytorch. "
                "Install with: pip install efficientnet_pytorch"
            )
        super().__init__(config)
        model_config = config.get('model', {})
        self.num_frames = model_config.get('num_frames', 16)
        self.num_patches = model_config.get('num_patches', 49)
        self.default_size_emb_value = model_config.get('default_size_emb_value', 10)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        model_config = config.get('model', {})
        model = MINTIMEModel(model_config)

        pretrained = model_config.get('pretrained', None)
        if pretrained:
            logger.info(f"[MINTIME] Loading pretrained weights from {pretrained}")
            checkpoint = torch.load(pretrained, map_location='cpu')
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=False)
            elif isinstance(checkpoint, dict) and 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        from loss import get_loss_function
        return get_loss_function(config)

    def _build_metadata(self, batch_size: int, device: torch.device):
        F_ = self.num_frames
        P = self.num_patches

        mask = torch.ones(batch_size, F_, dtype=torch.bool, device=device)
        identities_mask = torch.ones(batch_size, F_, F_, dtype=torch.bool, device=device)
        size_embedding = torch.full((batch_size, F_), self.default_size_emb_value,
                                    dtype=torch.long, device=device)

        positions = torch.zeros(batch_size, F_ * P + 1, dtype=torch.long, device=device)
        for f_idx in range(F_):
            for p_idx in range(P):
                positions[:, f_idx * P + p_idx + 1] = f_idx * P + p_idx + 1

        return mask, identities_mask, size_embedding, positions

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        images = data_dict['image']
        b = images.size(0)
        device = images.device

        mask, identities_mask, size_embedding, positions = self._build_metadata(b, device)

        logits = self.model(images, mask=mask, identities_mask=identities_mask,
                            size_embedding=size_embedding, positions=positions)
        prob = torch.sigmoid(logits.squeeze(1))

        return {'cls': logits, 'prob': prob}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        labels = data_dict['label']
        logits = pred_dict['cls']
        loss = self.loss_func(logits, labels)
        return loss, {'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        labels = data_dict['label']
        prob = pred_dict['prob']
        preds = (prob > 0.5).long()
        probs_2class = torch.stack([1 - prob, prob], dim=1)
        return {
            'predictions': preds,
            'probabilities': probs_2class,
            'labels': labels,
            'batch_size': labels.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)
        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']
        return metrics_dict

    def get_device_keys(self) -> List[str]:
        return ['image', 'label']
