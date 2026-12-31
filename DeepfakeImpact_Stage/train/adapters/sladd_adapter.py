"""
SLADD Adapter - Self-Contained Implementation

Self-supervised Learning of Adversarial Example: Towards Good Generalizations
for Deepfake Detection (CVPR 2022)

This file contains the complete SLADD method implementation including:
1. Xception_SLADD backbone (with auxiliary heads: type_fc, mag_fc, RegressionMap)
2. Synthesizer module (adversarial example generator with REINFORCE)
3. SLADD Adapter for the benchmark framework

All model components are self-contained in this single file.

Reference:
@inproceedings{chen2022self,
  title={Self-supervised learning of adversarial example: Towards good generalizations
         for deepfake detection},
  author={Chen, Liang and Zhang, Yong and Song, Yibing and Liu, Lingqiao and Wang, Jue},
  booktitle={CVPR},
  pages={18710--18719},
  year={2022}
}
"""

import os
import math
import logging
import random
from typing import Dict, Any, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from skimage import measure
from skimage.transform import PiecewiseAffineTransform, warp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms as T

from .base_adapter import BaseAdapter
from .registry import ADAPTER
from loss.am_softmax import AMSoftmaxLoss

logger = logging.getLogger(__name__)


# ============================================================================
# SLADD Adapter
# ============================================================================

@ADAPTER.register_module(module_name='sladd')
class SLADDAdapter(BaseAdapter):
    """
    SLADD Adapter - Self-contained implementation.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.synthesizer = synthesizer(config=config)

        params_synthesizer = list(self.synthesizer.parameters())
        opt_config = config.get('training', {}).get('optimizer', {})
        syn_lr = opt_config.get('lr', 0.0002) / 4
        syn_beta1 = opt_config.get('betas', [0.9, 0.999])[0] / 4
        syn_wd = opt_config.get('weight_decay', 0.0005)
        self.optimizer_synthesizer = optim.Adam(
            params_synthesizer,
            lr=syn_lr,
            betas=(syn_beta1, 0.999),
            weight_decay=syn_wd,
        )

        self.l1loss = nn.MSELoss()
        self.cls_criterion = AMSoftmaxLoss()

    def parameters(self, recurse=True):
        """
        Exclude synthesizer parameters from the main backbone optimizer;
        the synthesizer is updated independently via REINFORCE.
        """
        for name, param in self.named_parameters(recurse=recurse):
            if 'synthesizer' not in name:
                yield param

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build Xception_SLADD backbone."""
        model_config = config.get('model', {})
        xception_config = {
            'num_classes': model_config.get('num_classes', 2),
            'inc': model_config.get('inc', 3),
            'dropout': model_config.get('dropout', False),
        }
        model = Xception_SLADD(xception_config)

        pretrained_path = model_config.get('pretrained', None)
        if pretrained_path and pretrained_path != 'None' and os.path.exists(pretrained_path):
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
            model.load_state_dict(state_dict, strict=False)
            logger.info('Loaded pretrained model successfully.')
        elif pretrained_path and pretrained_path != 'None':
            logger.warning(f'Pretrained weights not found at: {pretrained_path}')
        else:
            logger.info('No pretrained model.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build main classification loss (cross entropy)."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass for training (with adversarial synthesis) and inference."""
        if inference or not self.training:
            new_img = data_dict['image']
            label = data_dict['label']
            features, _ = self.model.features(new_img)
            pred, _ = self.model.classifier(features)
            prob = torch.softmax(pred, dim=1)[:, 1]
            return {'cls': pred, 'prob': prob, 'feat': features, 'label': label}

        new_img, alt_mask, label, type_label, mag_label, mag_mask, log_prob, entropy = (
            self.syn_preprocess(data_dict)
        )
        features, map_fea = self.model.features(new_img)
        pred, x = self.model.classifier(features)
        est_map = self.model.estimateMap(map_fea)
        type_out = self.model.type_fc(x)
        mag_out = self.model.mag_fc(x)
        prob = torch.softmax(pred, dim=1)[:, 1]

        return {
            'cls': pred,
            'prob': prob,
            'feat': features,
            'map': est_map,
            'type': type_out,
            'mag': mag_out,
            'log_prob': log_prob,
            'label': label,
            'entropy': entropy,
            'alt_mask': alt_mask,
            'type_label': type_label,
            'mag_label': mag_label,
            'mag_mask': mag_mask,
        }

    def syn_preprocess(self, batch):
        """Preprocessing with adversarial synthesis (training only)."""
        device = next(self.parameters()).device
        imgs = batch['image'].to(device)
        lmks = batch['landmark'].to(device)
        msks = batch['mask'].to(device)
        lbs = batch['label'].to(device)

        half = len(imgs) // 2
        img, fake_img = imgs[:half].clone(), imgs[half:].clone()
        real_lmk, fake_lmk = lmks[:half].clone(), lmks[half:].clone()
        real_mask, fake_mask = msks[:half].clone(), msks[half:].clone()
        real_lb, fake_lb = lbs[:half].clone(), lbs[half:].clone()

        switch_mask = torch.randint(0, 2, (img.shape[0],), device=device).bool()
        img[switch_mask], fake_img[switch_mask] = fake_img[switch_mask], img[switch_mask]
        real_lmk[switch_mask], fake_lmk[switch_mask] = fake_lmk[switch_mask], real_lmk[switch_mask]
        real_mask[switch_mask], fake_mask[switch_mask] = fake_mask[switch_mask], real_mask[switch_mask]
        real_lb[switch_mask], fake_lb[switch_mask] = fake_lb[switch_mask], real_lb[switch_mask]

        log_prob, entropy, new_img, alt_mask, label, type_label, mag_label, mag_mask = (
            self.synthesizer(img, fake_img, real_lmk, fake_lmk, real_mask, fake_mask, label=real_lb)
        )

        new_img = new_img.to(device)
        label = label.to(device)
        type_label = type_label.to(device)
        mag_label = mag_label.to(device)
        mag_mask = mag_mask.to(device)
        alt_mask = alt_mask.to(device)

        img_flip = torch.flip(new_img, (3,)).detach().clone()
        mask_flip = torch.flip(alt_mask, (3,)).detach().clone()
        new_img = torch.cat((new_img, img_flip))
        alt_mask = torch.cat((alt_mask, mask_flip))
        label = torch.cat((label, label))
        type_label = torch.cat((type_label, type_label))
        mag_label = torch.cat((mag_label, mag_label))
        mag_mask = torch.cat((mag_mask, mag_mask))
        return new_img, alt_mask, label, type_label, mag_label, mag_mask, log_prob, entropy

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute SLADD losses."""
        label = pred_dict['label']
        pred = pred_dict['cls']
        ce_loss = self.loss_func(pred, label)

        if 'map' in pred_dict:
            loss_type = self.cls_criterion(pred_dict['type'], pred_dict['type_label']).mean()
            mag = pred_dict['mag'].squeeze(-1)
            loss_mag = self.l1loss(mag * pred_dict['mag_mask'], pred_dict['mag_label'] * pred_dict['mag_mask']).mean()
            loss_maps = self.l1loss(pred_dict['map'], pred_dict['alt_mask'])
            overall = ce_loss + 0.1 * loss_maps + 0.05 * loss_type + 0.1 * loss_mag
            synthesizer_loss, entropy_penalty = self.get_syn_loss(overall, pred_dict)
        else:
            loss_type = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            loss_mag = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            loss_maps = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            overall = ce_loss
            synthesizer_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
            entropy_penalty = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        loss_dict = {
            'overall': overall,
            'synthesizer_loss': synthesizer_loss,
            'loss_type': loss_type,
            'loss_mag': loss_mag,
            'loss_maps': loss_maps,
            'entropy_penalty': entropy_penalty,
        }
        return overall, loss_dict

    def get_syn_loss(self, loss, pred_dict):
        """Compute and backpropagate synthesizer loss using REINFORCE."""
        entropy = pred_dict['entropy']
        log_prob = pred_dict['log_prob']
        reward = loss.detach()
        if log_prob is not None:
            self.optimizer_synthesizer.zero_grad()
            score_loss = torch.mean(-log_prob * reward)
            entropy_penalty = torch.mean(entropy)
            synthesizer_loss = score_loss - (1e-5) * entropy_penalty
            if synthesizer_loss.requires_grad:
                synthesizer_loss.backward()
                self.optimizer_synthesizer.step()
            return synthesizer_loss, entropy_penalty
        zero = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
        return zero, zero

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        label = pred_dict['label']
        pred = pred_dict['cls']
        probs = torch.softmax(pred, dim=1)
        preds = torch.argmax(probs, dim=1)
        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': label,
            'batch_size': label.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with optional video-level metadata."""
        label = data_dict['label']
        pred = pred_dict['cls']
        probs = torch.softmax(pred, dim=1)
        preds = torch.argmax(probs, dim=1)

        metrics_dict = {
            'predictions': preds,
            'probabilities': probs,
            'labels': label,
            'batch_size': label.size(0),
        }
        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']
        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Keys in data_dict that need to be moved to device."""
        return ['image', 'label', 'landmark', 'mask']


# ============================================================================
# Xception SLADD Backbone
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


class RegressionMap(nn.Module):
    """Regression map for estimating manipulation mask."""
    def __init__(self, c_in):
        super(RegressionMap, self).__init__()
        self.c = SeparableConv2d(c_in, 1, 3, stride=1, padding=1, bias=False)
        self.s = nn.Sigmoid()

    def forward(self, x):
        return self.s(self.c(x))


class Block(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super(Block, self).__init__()
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None

        self.relu = nn.ReLU(inplace=False)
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


class Xception_SLADD(nn.Module):
    """Xception backbone for SLADD with auxiliary heads."""
    def __init__(self, config):
        super(Xception_SLADD, self).__init__()
        num_classes = config["num_classes"]
        inc = config["inc"]
        dropout = config["dropout"]

        self.conv1 = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=False)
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
        if dropout:
            self.last_linear = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(final_channel, num_classes))
        else:
            self.last_linear = nn.Linear(final_channel, num_classes)

        self.type_fc = nn.Linear(2048, 5)
        self.mag_fc = nn.Linear(2048, 1)
        self.map = RegressionMap(728)
        self.pecent = 1.0 / 1.5

    def fea_part1(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))

    def fea_part2(self, x):
        return self.block3(self.block2(self.block1(x)))

    def fea_part3(self, x):
        return self.block7(self.block6(self.block5(self.block4(x))))

    def fea_part4(self, x):
        return self.block12(self.block11(self.block10(self.block9(self.block8(x)))))

    def fea_part5(self, x):
        x = self.relu(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

    def features(self, input):
        x = self.fea_part1(input)
        x = self.fea_part2(x)
        x3 = self.fea_part3(x)
        x = self.fea_part4(x3)
        x = self.fea_part5(x)
        return x, x3

    def classifier(self, x):
        x = self.relu(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return self.last_linear(x), x

    def estimateMap(self, x):
        return self.map(x)

    def forward(self, x):
        x, x3 = self.features(x)
        out, fea = self.classifier(x)
        return out, fea, self.estimateMap(x3), self.type_fc(fea), self.mag_fc(fea)


# ============================================================================
# Synthesizer Components
# ============================================================================

class SeparableConv2d_Syn(nn.Module):
    def __init__(self, c_in, c_out, ks, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d_Syn, self).__init__()
        self.c = nn.Conv2d(c_in, c_in, ks, stride, padding, dilation, groups=c_in, bias=bias)
        self.pointwise = nn.Conv2d(c_in, c_out, 1, 1, 0, 1, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.c(x))


class Block_Syn(nn.Module):
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super(Block_Syn, self).__init__()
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
            rep.append(SeparableConv2d_Syn(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters

        for _ in range(reps - 1):
            rep.append(self.relu)
            rep.append(SeparableConv2d_Syn(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))

        if not grow_first:
            rep.append(self.relu)
            rep.append(SeparableConv2d_Syn(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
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


class Xception_SLADDSyn(nn.Module):
    def __init__(self, num_classes=2, num_region=7, num_type=2, num_mag=1, inc=6):
        super(Xception_SLADDSyn, self).__init__()
        dropout = 0.5
        self.iniconv = nn.Conv2d(inc, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, 3, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.block1 = Block_Syn(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block_Syn(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block_Syn(256, 728, 2, 2, start_with_relu=True, grow_first=True)
        self.block4 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block8 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block_Syn(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block12 = Block_Syn(728, 1024, 2, 2, start_with_relu=True, grow_first=False)
        self.conv3 = SeparableConv2d_Syn(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.conv4 = SeparableConv2d_Syn(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)
        self.fc_region = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(2048, num_region))
        self.fc_type = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(2048, num_type))
        self.fc_mag = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(2048, num_mag))

    def features(self, x):
        x = self.relu(self.bn1(self.iniconv(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.block3(self.block2(self.block1(x)))
        x = self.block7(self.block6(self.block5(self.block4(x))))
        x = self.block12(self.block11(self.block10(self.block9(self.block8(x)))))
        x = self.relu(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

    def forward(self, x):
        feat = self.relu(self.features(x))
        pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        return self.fc_region(pooled), self.fc_type(pooled), self.fc_mag(pooled)


def mask_postprocess(mask):
    if np.random.rand() < 0.3:
        erode_k = 2 * np.random.randint(1, 10) + 1
        mask = cv2.erode(mask, np.ones((erode_k, erode_k), np.uint8))
    elif np.random.rand() < 0.6:
        dilate_k = 2 * np.random.randint(1, 10) + 1
        mask = cv2.dilate(mask, np.ones((dilate_k, dilate_k), np.uint8))
    if np.random.rand() < 0.9:
        blur_k = 2 * np.random.randint(1, 10) - 1
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    return mask


def dist(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def generate_random_mask(mask, res=256):
    randwl = np.random.randint(10, 60)
    randwr = np.random.randint(10, 60)
    randhu = np.random.randint(10, 60)
    randhd = np.random.randint(10, 60)
    newmask = np.zeros_like(mask, dtype=np.float32)
    binary_mask = np.where(mask > 0.1, 1, 0)
    props = measure.regionprops(binary_mask)
    if not props:
        return newmask
    center_x, center_y = map(lambda v: int(round(v)), props[0].centroid)
    newmask[
        max(center_x - randwl, 0):min(center_x + randwr, res - 1),
        max(center_y - randhu, 0):min(center_y + randhd, res - 1),
    ] = 1.0
    return newmask * binary_mask


def random_deform(mask, nrows, ncols, mean=0, std=10):
    h, w = mask.shape[:2]
    rows = np.linspace(0, h - 1, nrows).astype(np.int32)
    cols = np.linspace(0, w - 1, ncols).astype(np.int32)
    rows = np.clip(rows + np.random.normal(mean, std, size=rows.shape).astype(np.int32), 0, h - 1)
    cols = np.clip(cols + np.random.normal(mean, std, size=cols.shape).astype(np.int32), 0, w - 1)
    grid_r, grid_c = np.meshgrid(rows, cols)
    anchors = np.vstack([grid_r.flat, grid_c.flat]).T
    deformed = anchors + np.random.normal(mean, std, size=anchors.shape)
    deformed[:, 0] = np.clip(deformed[:, 0], 0, h - 1)
    deformed[:, 1] = np.clip(deformed[:, 1], 0, w - 1)
    trans = PiecewiseAffineTransform()
    trans.estimate(anchors, deformed.astype(np.int32))
    warped = warp(mask, trans) * mask
    return cv2.GaussianBlur(warped.astype(np.float32), (5, 5), 3)


def get_five_key(landmarks_68):
    leye_center = (landmarks_68[36] + landmarks_68[39]) * 0.5
    reye_center = (landmarks_68[42] + landmarks_68[45]) * 0.5
    nose = landmarks_68[33]
    lmouth = landmarks_68[48]
    rmouth = landmarks_68[54]
    leye_left, leye_right = landmarks_68[36], landmarks_68[39]
    reye_left, reye_right = landmarks_68[42], landmarks_68[45]
    return [
        tuple(x.astype('int32'))
        for x in [leye_center, reye_center, nose, lmouth, rmouth, leye_left, leye_right, reye_left, reye_right]
    ]


def remove_eyes(image, landmarks, opt):
    if opt == 'l':
        (x1, y1), (x2, y2) = landmarks[5:7]
    elif opt == 'r':
        (x1, y1), (x2, y2) = landmarks[7:9]
    elif opt == 'b':
        (x1, y1), (x2, y2) = landmarks[:2]
    else:
        return np.zeros_like(image[..., 0], dtype=np.float32)
    mask = np.zeros_like(image[..., 0], dtype=np.uint8)
    line = cv2.line(mask, (x1, y1), (x2, y2), color=1, thickness=2)
    w = dist((x1, y1), (x2, y2))
    dilation = int(w // 4) * (4 if opt != 'b' else 1)
    return binary_dilation(line, iterations=max(1, dilation)).astype(np.float32)


def remove_nose(image, landmarks):
    (x1, y1), (x2, y2) = landmarks[:2]
    x3, y3 = landmarks[2]
    mask = np.zeros_like(image[..., 0], dtype=np.uint8)
    line = cv2.line(mask, (x1, y1), (x2, y2), color=1, thickness=2)
    w = dist((x1, y1), (x2, y2))
    dilation = max(1, int(w // 4))
    line = binary_dilation(line, iterations=dilation)
    line = cv2.line(line.astype(np.uint8), (int((x1 + x2) / 2), int((y1 + y2) / 2)), (x3, y3), color=1, thickness=2)
    return binary_dilation(line, iterations=dilation).astype(np.float32)


def remove_mouth(image, landmarks):
    x1, y1 = landmarks[3]
    x2, y2 = landmarks[4]
    mask = np.zeros_like(image[..., 0], dtype=np.uint8)
    line = cv2.line(mask, (x1, y1), (x2, y2), color=1, thickness=2)
    w = dist((x1, y1), (x2, y2))
    return binary_dilation(line, iterations=max(1, int(w // 2))).astype(np.float32)


def remove_hair(image, landmarks):
    (x1, y1), (x2, y2) = landmarks[:2]
    h_img, w_img = image.shape[:2]
    top_y = max(0, min(y1, y2) - int(0.45 * h_img))
    mask = np.zeros((h_img, w_img), dtype=np.float32)
    mask[top_y:max(y1, y2), max(0, min(x1, x2) - 20):min(w_img, max(x1, x2) + 20)] = 1.0
    return mask


def remove_face(image, landmarks):
    pts = np.array(landmarks[:5], dtype=np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros_like(image[..., 0], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(np.float32)


def select_mask(image, landmarks, r_id):
    if r_id == 0:
        return remove_eyes(image, landmarks, 'l')
    if r_id == 1:
        return remove_eyes(image, landmarks, 'r')
    if r_id == 2:
        return remove_eyes(image, landmarks, 'b')
    if r_id == 3:
        return remove_nose(image, landmarks)
    if r_id == 4:
        return remove_mouth(image, landmarks)
    if r_id == 5:
        return remove_hair(image, landmarks)
    return remove_face(image, landmarks)


class synthesizer(nn.Module):
    """REINFORCE-guided adversarial example synthesizer for SLADD."""

    def __init__(self, config):
        super(synthesizer, self).__init__()
        self.config = config
        self.model = Xception_SLADDSyn(num_region=7, num_type=2, num_mag=1, inc=6)
        self.to_tensor = T.ToTensor()
        self.map_res = config.get('model', {}).get('map_res', 16)

    def forward(self, img, fake_img, real_lmk, fake_lmk, real_mask, fake_mask, label=None):
        device = img.device
        batch_size, _, h, w = img.shape

        syn_in = torch.cat([img, fake_img], dim=1)
        region_logits, type_logits, mag_out = self.model(syn_in)

        region_dist = torch.distributions.Categorical(logits=region_logits)
        type_dist = torch.distributions.Categorical(logits=type_logits)

        region_actions = region_dist.sample()
        type_actions = type_dist.sample()
        mag_actions = torch.sigmoid(mag_out.squeeze(-1))

        log_prob = region_dist.log_prob(region_actions) + type_dist.log_prob(type_actions)
        entropy = region_dist.entropy() + type_dist.entropy()

        imgs_np = ((img.detach().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        fakes_np = ((fake_img.detach().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        lmks_np = real_lmk.detach().cpu().numpy()
        masks_np = real_mask.detach().cpu().numpy()

        new_imgs = []
        alt_masks = []
        type_labels = []
        mag_labels = []
        mag_masks = []

        for i in range(batch_size):
            img_i = imgs_np[i]
            fake_i = fakes_np[i]
            lmk_i = lmks_np[i]
            mask_i = masks_np[i, 0] if masks_np.ndim == 4 else masks_np[i]

            if lmk_i.shape[0] >= 68:
                five_pts = get_five_key(lmk_i[:68])
            elif lmk_i.shape[0] >= 5:
                five_pts = [tuple(p.astype('int32')) for p in lmk_i[:5]] * 2
            else:
                five_pts = [(w // 3, h // 3), (2 * w // 3, h // 3), (w // 2, h // 2), (w // 3, 2 * h // 3), (2 * w // 3, 2 * h // 3)] * 2

            r_act = int(region_actions[i].item())
            t_act = int(type_actions[i].item())
            m_act = float(mag_actions[i].item())

            reg_mask = select_mask(img_i, five_pts, r_act)
            if reg_mask.max() <= 0:
                reg_mask = np.ones((h, w), dtype=np.float32)

            if t_act == 0:
                blend_mask = mask_postprocess(generate_random_mask(reg_mask, res=h))
            else:
                blend_mask = mask_postprocess(random_deform(reg_mask, nrows=4, ncols=4))

            alpha = np.clip(blend_mask * m_act, 0.0, 1.0)[..., None]
            blended_np = np.clip(img_i.astype(np.float32) * (1.0 - alpha) + fake_i.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

            combined_mask = np.clip(mask_i + alpha[..., 0], 0.0, 1.0)
            down_mask = cv2.resize(combined_mask, (self.map_res, self.map_res), interpolation=cv2.INTER_LINEAR)

            new_imgs.append(self.to_tensor(Image.fromarray(blended_np)) * 2.0 - 1.0)
            alt_masks.append(torch.from_numpy(down_mask).float().unsqueeze(0))
            type_labels.append(t_act)
            mag_labels.append(m_act)
            mag_masks.append(1.0 if alpha.mean() > 0 else 0.0)

        out_imgs = torch.stack(new_imgs, dim=0).to(device)
        out_masks = torch.stack(alt_masks, dim=0).to(device)
        out_type_labels = torch.tensor(type_labels, dtype=torch.long, device=device)
        out_mag_labels = torch.tensor(mag_labels, dtype=torch.float32, device=device)
        out_mag_masks = torch.tensor(mag_masks, dtype=torch.float32, device=device)

        out_label = label if label is not None else torch.ones(batch_size, dtype=torch.long, device=device)
        return log_prob, entropy, out_imgs, out_masks, out_label, out_type_labels, out_mag_labels, out_mag_masks
