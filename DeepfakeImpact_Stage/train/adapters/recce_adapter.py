"""
RECCE Adapter - Self-Contained Implementation

This file contains the complete RECCE method implementation including:
1. Recce model (encoder-decoder with reconstruction-classification)
2. GraphReasoning module (graph-based multi-scale feature aggregation)
3. GuidedAttention module (reconstruction-guided attention)
4. RecceAdapter for the benchmark framework

All model components are self-contained in this single file.
The encoder uses timm's pretrained Xception; the decoder reuses
SeparableConv2d and Block from backbone.xception.

Reference:
@inproceedings{cao2022end,
  title={End-to-end reconstruction-classification learning for face forgery detection},
  author={Cao, Junyi and Ma, Chao and Yao, Taiping and Chen, Shen and Ding, Shouhong and Yang, Xiaokang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={4113--4122},
  year={2022}
}
"""

import logging
import os
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model

from .base_adapter import BaseAdapter
from .registry import ADAPTER
from backbone.xception import SeparableConv2d, Block

logger = logging.getLogger(__name__)


# ============================================================================
# RECCE Adapter
# ============================================================================

@ADAPTER.register_module(module_name='recce')
class RecceAdapter(BaseAdapter):
    """
    RECCE Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build Recce model."""
        from utils import resolve_path
        model_config = config.get('model', {})
        num_classes = model_config.get('num_classes', 2)
        drop_rate = model_config.get('drop_rate', 0.2)
        pretrained = model_config.get('pretrained', None)

        if pretrained:
            pretrained = resolve_path(pretrained)

        return Recce(num_classes=num_classes, drop_rate=drop_rate, pretrained=pretrained)

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass for single frames."""
        features = self.model.features(data_dict['image'])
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
        return ['image', 'label']


# ============================================================================
# Encoder parameters (timm xception)
# ============================================================================

encoder_params = {
    "xception": {
        "features": 2048,
    }
}


# ============================================================================
# Recce Model
# ============================================================================

class Recce(nn.Module):
    """End-to-End Reconstruction-Classification Learning for Face Forgery Detection."""

    def __init__(self, num_classes, drop_rate=0.2, pretrained=None):
        super(Recce, self).__init__()
        self.name = "xception"
        self.loss_inputs = dict()

        if pretrained and os.path.exists(pretrained):
            self.encoder = create_model("xception", pretrained=False)
            try:
                state_dict = torch.load(pretrained, map_location='cpu', weights_only=True)
            except TypeError:
                state_dict = torch.load(pretrained, map_location='cpu')
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            for name, weights in list(state_dict.items()):
                if 'pointwise' in name and weights.ndim == 2:
                    state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
            state_dict = {k: v for k, v in state_dict.items() if 'fc' not in k}
            self.encoder.load_state_dict(state_dict, strict=False)
            logger.info(f'Loaded pretrained xception weights from: {pretrained}')
        else:
            self.encoder = create_model("xception", pretrained=True)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(drop_rate)
        self.fc = nn.Linear(encoder_params[self.name]["features"], num_classes)

        self.attention = GuidedAttention(depth=728, drop_rate=drop_rate)
        self.reasoning = GraphReasoning(728, 256, 256, 256, 128, 256, [2, 4], drop_rate)

        self.decoder1 = nn.Sequential(
            nn.UpsamplingNearest2d(scale_factor=2),
            SeparableConv2d(728, 256, 3, 1, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.decoder2 = Block(256, 256, 3, 1)
        self.decoder3 = nn.Sequential(
            nn.UpsamplingNearest2d(scale_factor=2),
            SeparableConv2d(256, 128, 3, 1, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.decoder4 = Block(128, 128, 3, 1)
        self.decoder5 = nn.Sequential(
            nn.UpsamplingNearest2d(scale_factor=2),
            SeparableConv2d(128, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.decoder6 = nn.Sequential(
            nn.Conv2d(64, 3, 1, 1, bias=False),
            nn.Tanh(),
        )

    def norm_n_corr(self, x):
        pooled = self.global_pool(x).flatten(1)
        norm_embed = F.normalize(pooled, p=2, dim=1)
        corr = (torch.matmul(norm_embed, norm_embed.T) + 1.0) / 2.0
        return norm_embed, corr

    @staticmethod
    def add_white_noise(tensor, mean=0.0, std=1e-6):
        rand = torch.where(
            torch.rand([tensor.shape[0], 1, 1, 1], device=tensor.device) > 0.5,
            1.0,
            0.0,
        )
        white_noise = torch.normal(mean, std, size=tensor.shape, device=tensor.device)
        return torch.clip(tensor + white_noise * rand, -1.0, 1.0)

    def features(self, x):
        self.loss_inputs = dict(recons=[], contra=[])
        noise_x = self.add_white_noise(x) if self.training else x

        out = self.encoder.conv1(noise_x)
        out = self.encoder.bn1(out)
        out = self.encoder.act1(out)
        out = self.encoder.conv2(out)
        out = self.encoder.bn2(out)
        out = self.encoder.act2(out)
        out = self.encoder.block1(out)
        out = self.encoder.block2(out)
        out = self.encoder.block3(out)
        embedding = self.encoder.block4(out)

        _, corr = self.norm_n_corr(embedding)
        self.loss_inputs['contra'].append(corr)

        out = self.decoder1(self.dropout(embedding))
        out_d2 = self.decoder2(out)

        _, corr = self.norm_n_corr(out_d2)
        self.loss_inputs['contra'].append(corr)

        out = self.decoder3(out_d2)
        out_d4 = self.decoder4(out)

        _, corr = self.norm_n_corr(out_d4)
        self.loss_inputs['contra'].append(corr)

        out = self.decoder5(out_d4)
        pred = self.decoder6(out)

        recons_x = F.interpolate(pred, size=x.shape[-2:], mode='bilinear', align_corners=True)
        self.loss_inputs['recons'].append(recons_x)

        embedding = self.encoder.block5(embedding)
        embedding = self.encoder.block6(embedding)
        embedding = self.encoder.block7(embedding)

        fusion = self.reasoning(embedding, out_d2, out_d4) + embedding

        embedding = self.encoder.block8(fusion)
        img_att = self.attention(x, recons_x, embedding)

        embedding = self.encoder.block9(img_att)
        embedding = self.encoder.block10(embedding)
        embedding = self.encoder.block11(embedding)
        embedding = self.encoder.block12(embedding)

        embedding = self.encoder.act3(self.encoder.bn3(self.encoder.conv3(embedding)))
        embedding = self.encoder.act4(self.encoder.bn4(self.encoder.conv4(embedding)))

        embedding = self.global_pool(embedding).flatten(1)
        return self.dropout(embedding)

    def classifier(self, embedding):
        return self.fc(embedding)

    def forward(self, x):
        return self.classifier(self.features(x))


# ============================================================================
# GraphReasoning Module
# ============================================================================

class GraphReasoning(nn.Module):
    """Graph Reasoning Module for multi-scale information aggregation."""

    def __init__(self, va_in, va_out, vb_in, vb_out, vc_in, vc_out, spatial_ratio, drop_rate):
        super(GraphReasoning, self).__init__()
        self.ratio = spatial_ratio
        self.va_embedding = nn.Sequential(
            nn.Conv2d(va_in, va_out, 1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(va_out, va_out, 1, bias=False),
        )
        self.va_gated_b = nn.Sequential(
            nn.Conv2d(va_in, va_out, 1, bias=False),
            nn.Sigmoid(),
        )
        self.va_gated_c = nn.Sequential(
            nn.Conv2d(va_in, va_out, 1, bias=False),
            nn.Sigmoid(),
        )
        self.vb_embedding = nn.Sequential(
            nn.Linear(vb_in, vb_out, bias=False),
            nn.ReLU(True),
            nn.Linear(vb_out, vb_out, bias=False),
        )
        self.vc_embedding = nn.Sequential(
            nn.Linear(vc_in, vc_out, bias=False),
            nn.ReLU(True),
            nn.Linear(vc_out, vc_out, bias=False),
        )
        self.unfold_b = nn.Unfold(kernel_size=spatial_ratio[0], stride=spatial_ratio[0])
        self.unfold_c = nn.Unfold(kernel_size=spatial_ratio[1], stride=spatial_ratio[1])
        self.reweight_ab = nn.Sequential(
            nn.Linear(va_out + vb_out, 1, bias=False),
            nn.ReLU(True),
            nn.Softmax(dim=1),
        )
        self.reweight_ac = nn.Sequential(
            nn.Linear(va_out + vc_out, 1, bias=False),
            nn.ReLU(True),
            nn.Softmax(dim=1),
        )
        self.reproject = nn.Sequential(
            nn.Conv2d(va_out + vb_out + vc_out, va_in, kernel_size=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(va_in, va_in, kernel_size=1, bias=False),
            nn.Dropout(drop_rate) if drop_rate is not None else nn.Identity(),
        )

    def forward(self, vert_a, vert_b, vert_c):
        emb_vert_a = self.va_embedding(vert_a)
        emb_vert_a = emb_vert_a.reshape(emb_vert_a.shape[0], emb_vert_a.shape[1], -1)

        gate_vert_b = (1.0 - self.va_gated_b(vert_a)).reshape(*emb_vert_a.shape)
        gate_vert_c = (1.0 - self.va_gated_c(vert_a)).reshape(*emb_vert_a.shape)

        vert_b = self.unfold_b(vert_b).reshape(
            vert_b.shape[0], vert_b.shape[1], self.ratio[0] * self.ratio[0], -1
        ).permute(0, 2, 3, 1)
        emb_vert_b = self.vb_embedding(vert_b)

        vert_c = self.unfold_c(vert_c).reshape(
            vert_c.shape[0], vert_c.shape[1], self.ratio[1] * self.ratio[1], -1
        ).permute(0, 2, 3, 1)
        emb_vert_c = self.vc_embedding(vert_c)

        agg_vb = []
        agg_vc = []
        for j in range(emb_vert_a.shape[-1]):
            emb_v_a_b = torch.stack([emb_vert_a[:, :, j]] * (self.ratio[0] ** 2), dim=1)
            emb_v_ab = torch.cat([emb_v_a_b, emb_vert_b[:, :, j, :]], dim=-1)
            w_ab = self.reweight_ab(emb_v_ab)
            agg_vb.append(torch.bmm(emb_vert_b[:, :, j, :].transpose(1, 2), w_ab).squeeze(-1) * gate_vert_b[:, :, j])

            emb_v_a_c = torch.stack([emb_vert_a[:, :, j]] * (self.ratio[1] ** 2), dim=1)
            emb_v_ac = torch.cat([emb_v_a_c, emb_vert_c[:, :, j, :]], dim=-1)
            w_ac = self.reweight_ac(emb_v_ac)
            agg_vc.append(torch.bmm(emb_vert_c[:, :, j, :].transpose(1, 2), w_ac).squeeze(-1) * gate_vert_c[:, :, j])

        agg_vert_b = torch.stack(agg_vb, dim=-1)
        agg_vert_c = torch.stack(agg_vc, dim=-1)
        agg_vert_abc = torch.sigmoid(torch.cat([agg_vert_b, agg_vert_c, emb_vert_a], dim=1))
        agg_vert_abc = agg_vert_abc.reshape(vert_a.shape[0], -1, vert_a.shape[2], vert_a.shape[3])
        return self.reproject(agg_vert_abc)


# ============================================================================
# GuidedAttention Module
# ============================================================================

class GuidedAttention(nn.Module):
    """Reconstruction Guided Attention."""

    def __init__(self, depth=728, drop_rate=0.2):
        super(GuidedAttention, self).__init__()
        self.depth = depth
        self.gated = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(3, 1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.h = nn.Sequential(
            nn.Conv2d(depth, depth, 1, 1, bias=False),
            nn.BatchNorm2d(depth),
            nn.ReLU(True),
        )
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x, pred_x, embedding):
        residual_full = torch.abs(x - pred_x)
        residual_x = F.interpolate(
            residual_full, size=embedding.shape[-2:], mode='bilinear', align_corners=True
        )
        res_map = self.gated(residual_x)
        return res_map * self.h(embedding) + self.dropout(embedding)
