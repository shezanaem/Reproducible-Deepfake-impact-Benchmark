"""
TALL Adapter - Thumbnail Layout for Deepfake Video Detection

This file contains the complete TALL method implementation including:
1. SwinTransformer backbone with thumbnail layout
2. All Swin components (WindowAttention, SwinTransformerBlock, PatchMerging, etc.)
3. Pretrained weight loading utilities
4. TALL Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{xu2023tall,
  title={TALL: Thumbnail Layout for Deepfake Video Detection},
  author={Xu, Yuting and Liang, Jian and Jia, Gengyun and Yang, Ziming
          and Zhang, Yanhao and He, Ran},
  booktitle={Proceedings of the IEEE/CVF International Conference on
             Computer Vision},
  pages={22658--22668},
  year={2023}
}
"""

import os
import math
import logging
from typing import Dict, Any, List, Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from torch.hub import load_state_dict_from_url

try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# Swin Transformer Components (from TALL / Swin Transformer)
# ============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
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


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True,
                 qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(
            B_, N, 3, self.num_heads, C // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = self.softmax(attn.view(-1, self.num_heads, N, N))
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}'


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7,
                 shift_size=0, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, bottleneck=False,
                 use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size),
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward_attn(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = self.norm1(x).view(B, H, W, C)
        shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)) if self.shift_size > 0 else x
        x_windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=self.attn_mask).view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted_x
        return x.view(B, H * W, C)

    def forward_mlp(self, x):
        return self.drop_path(self.mlp(self.norm2(x)))

    def forward(self, x):
        shortcut = x
        attn_out = checkpoint.checkpoint(self.forward_attn, x, use_reentrant=False) if self.use_checkpoint else self.forward_attn(x)
        x = shortcut + self.drop_path(attn_out)
        mlp_out = checkpoint.checkpoint(self.forward_mlp, x, use_reentrant=False) if self.use_checkpoint else self.forward_mlp(x)
        return x + mlp_out

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, input_resolution={self.input_resolution}, "
                f"num_heads={self.num_heads}, window_size={self.window_size}, "
                f"shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}")


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)
        x = torch.cat([
            x[:, 0::2, 0::2, :],
            x[:, 1::2, 0::2, :],
            x[:, 0::2, 1::2, :],
            x[:, 1::2, 1::2, :],
        ], -1).view(B, -1, 4 * C)
        return self.reduction(self.norm(x))

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 downsample=None, use_checkpoint=False, bottleneck=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution,
                num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                bottleneck=bottleneck if i == depth - 1 else False,
                use_checkpoint=use_checkpoint)
            for i in range(depth)
        ])

        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x):
        for blk in self.blocks:
            x = checkpoint.checkpoint(blk, x, use_reentrant=False) if self.use_checkpoint else blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"


class PatchEmbed(nn.Module):
    def __init__(self, img_size=(224, 224), patch_size=4, in_chans=3,
                 embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], (
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        )
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x) if self.norm is not None else x


class SwinTransformer(nn.Module):
    """
    Swin Transformer with TALL's Thumbnail Layout.
    """

    def __init__(self, duration=8, img_size=224, patch_size=4, in_chans=3,
                 num_classes=1000, embed_dim=96, depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24], window_size=7, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, thumbnail_rows=1, bottleneck=False,
                 **kwargs):
        super().__init__()

        self.duration = duration
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.thumbnail_rows = max(1, thumbnail_rows)
        self.img_size = img_size
        self.window_size = [window_size for _ in depths] if not isinstance(window_size, list) else window_size

        self.frame_padding = self.duration % self.thumbnail_rows
        if self.frame_padding != 0:
            self.frame_padding = self.thumbnail_rows - self.frame_padding
            self.duration += self.frame_padding

        self.patch_embed = PatchEmbed(
            img_size=(img_size, img_size), patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        if self.ape:
            self.frame_pos_embed = nn.Parameter(torch.zeros(1, self.duration, embed_dim))
            trunc_normal_(self.frame_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList([
            BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                  patches_resolution[1] // (2 ** i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=self.window_size[i_layer],
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                bottleneck=bottleneck)
            for i_layer in range(self.num_layers)
        ])

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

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
        return {'absolute_pos_embed', 'frame_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def create_thumbnail(self, x):
        input_size = x.shape[-2:]
        if input_size != to_2tuple(self.img_size):
            x = nn.functional.interpolate(x, size=self.img_size, mode='bilinear', align_corners=False)
        th = self.thumbnail_rows
        tw = max(1, self.duration // th)
        expected_c = th * tw * 3
        if x.shape[1] != expected_c:
            x = x[:, :expected_c, :, :]
        return rearrange(x, 'b (th tw c) h w -> b c (th h) (tw w)', th=th, tw=tw, c=3)

    def pad_frames(self, x):
        frame_num = self.duration - self.frame_padding
        x = x.reshape((-1, 3 * frame_num) + x.shape[2:])
        x_padding = torch.zeros((x.shape[0], 3 * self.frame_padding) + x.shape[2:], device=x.device, dtype=x.dtype)
        return torch.cat((x, x_padding), dim=1)

    def create_image_pos_embed(self):
        img_rows, img_cols = self.patches_resolution
        th = self.thumbnail_rows
        tw = max(1, self.duration // th)
        rows = max(1, img_rows // th)
        cols = max(1, img_cols // tw)
        c_dim = self.frame_pos_embed.shape[-1]
        img_pos_embed = torch.zeros((img_rows, img_cols, c_dim), device=self.frame_pos_embed.device, dtype=self.frame_pos_embed.dtype)
        for i in range(min(self.duration, self.frame_pos_embed.shape[1])):
            r_idx = min(img_rows - 1, (i // tw) * rows)
            c_idx = min(img_cols - 1, (i % tw) * cols)
            img_pos_embed[r_idx:min(img_rows, r_idx + rows), c_idx:min(img_cols, c_idx + cols)] = self.frame_pos_embed[0, i]
        return img_pos_embed.reshape(-1, c_dim).unsqueeze(0)

    def forward_features(self, x):
        if x.ndim == 5:
            # Handle (B, T, C, H, W) input cleanly as well as (B, T*C, H, W)
            b, t, c, h, w = x.shape
            x = x.reshape(b, t * c, h, w)

        if self.frame_padding > 0:
            x = self.pad_frames(x)
        else:
            x = x.reshape((-1, 3 * self.duration) + x.shape[2:])

        x = self.create_thumbnail(x)
        x = nn.functional.interpolate(x, size=to_2tuple(self.img_size), mode='bilinear', align_corners=False)

        x = self.patch_embed(x)
        if self.ape:
            x = x + self.create_image_pos_embed()
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        x = self.avgpool(x.transpose(1, 2))
        return torch.flatten(x, 1)

    def forward(self, x):
        return self.head(self.forward_features(x))


# ============================================================================
# Pretrained Weight Loading
# ============================================================================

def _conv_filter(state_dict, patch_size=4):
    out_dict = {}
    for k, v in state_dict.items():
        if 'patch_embed.proj.weight' in k and v.ndim == 4:
            if v.shape[-1] != patch_size:
                patch_size = v.shape[-1]
            v = v.reshape((v.shape[0], 3, patch_size, patch_size))
        out_dict[k] = v
    return out_dict


def load_pretrained(model, cfg=None, num_classes=1000, in_chans=3,
                    filter_fn=None, img_size=224, num_patches=196,
                    pretrained_window_size=7, pretrained_model="",
                    strict=False):
    if cfg is None:
        cfg = getattr(model, 'default_cfg', None)
    url = cfg.get('url', None) if isinstance(cfg, dict) else None

    if not pretrained_model and not url:
        logger.warning("No pretrained path or URL provided; using random initialization.")
        return

    try:
        if pretrained_model:
            if not os.path.exists(pretrained_model):
                logger.warning("Pretrained checkpoint not found at: %s", pretrained_model)
                return
            try:
                raw_sd = torch.load(pretrained_model, map_location='cpu', weights_only=True)
            except TypeError:
                raw_sd = torch.load(pretrained_model, map_location='cpu')
        else:
            raw_sd = load_state_dict_from_url(url, map_location='cpu')
    except Exception as exc:
        logger.warning("Failed to load TALL pretrained weights: %s", exc)
        return

    state_dict = raw_sd['model'] if isinstance(raw_sd, dict) and 'model' in raw_sd else raw_sd
    if filter_fn is not None:
        state_dict = filter_fn(state_dict)

    model_sd = model.state_dict()
    filtered_sd = {}
    for k, v in state_dict.items():
        if any(skip in k for skip in ('attn_mask', 'relative_position_index', 'head.weight', 'head.bias')):
            continue
        if k in model_sd and model_sd[k].shape == v.shape:
            filtered_sd[k] = v

    logger.info("Loaded %d/%d matching TALL parameters.", len(filtered_sd), len(model_sd))
    model.load_state_dict(filtered_sd, strict=strict)


# ============================================================================
# TALL Adapter
# ============================================================================

@ADAPTER.register_module(module_name='tall')
class TALLAdapter(BaseAdapter):
    """
    TALL Adapter - Thumbnail Layout for Deepfake Video Detection.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        model_config = config.get('model', {})
        dataset_config = config.get('dataset', {})
        clip_size = dataset_config.get('clip_size', model_config.get('clip_size', 4))
        resolution = dataset_config.get('resolution', model_config.get('resolution', 224))

        num_classes = model_config.get('num_classes', 2)
        embed_dim = model_config.get('embed_dim', 96)
        mlp_ratio = model_config.get('mlp_ratio', 4.0)
        patch_size = model_config.get('patch_size', 4)
        window_size = model_config.get('window_size', 7)
        depths = model_config.get('depths', [2, 2, 6, 2])
        num_heads = model_config.get('num_heads', [3, 6, 12, 24])
        ape = model_config.get('ape', True)
        thumbnail_rows = model_config.get('thumbnail_rows', max(1, int(clip_size ** 0.5)))
        drop_rate = model_config.get('drop_rate', 0.0)
        drop_path_rate = model_config.get('drop_path_rate', 0.1)
        pretrained = model_config.get('pretrained', None)

        from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

        pretrained_path = ""
        pretrained_url = None
        if isinstance(pretrained, str) and pretrained:
            if pretrained.startswith(('http://', 'https://')):
                pretrained_url = pretrained
            else:
                pretrained_path = pretrained

        model_kwargs = dict(
            num_classes=num_classes,
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            patch_size=patch_size,
            window_size=window_size,
            depths=depths,
            num_heads=num_heads,
            ape=ape,
            thumbnail_rows=thumbnail_rows,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=False,
            bottleneck=False,
            duration=clip_size,
        )

        backbone = SwinTransformer(img_size=resolution, **model_kwargs)
        backbone.default_cfg = {
            'url': pretrained_url,
            'num_classes': 1000,
            'input_size': (3, 224, 224),
            'pool_size': None,
            'crop_pct': .9,
            'interpolation': 'bicubic',
            'mean': IMAGENET_DEFAULT_MEAN,
            'std': IMAGENET_DEFAULT_STD,
            'first_conv': 'patch_embed.proj',
            'classifier': 'head',
        }

        load_pretrained(
            backbone,
            num_classes=num_classes,
            in_chans=model_kwargs.get('in_chans', 3),
            filter_fn=_conv_filter,
            img_size=resolution,
            pretrained_window_size=7,
            pretrained_model=pretrained_path,
            strict=False,
        )

        return backbone

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        pred = self.model(data_dict['image'])
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': prob}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        label = data_dict['label'].long()
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        return loss, {'overall': loss, 'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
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
