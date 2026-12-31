"""
LSDA Adapter - Latent Space Data Augmentation for Generalizable Deepfake Detection.

This file contains the complete LSDA method implementation including:
1. EfficientNet feature extractor (teacher/student)
2. IResNet100 real encoder
3. Generator (core LSDA model with domain-specific encoders, augmentation, distillation)
4. LSDA Adapter for the benchmark framework

This is a frame-level method: each frame is processed independently at inference time.
During training, data is organized in groups of (1 real + 4 fake methods) for
domain-aware latent space augmentation and knowledge distillation.

Reference:
@article{yan2023transcending,
  title={Transcending forgery specificity with latent space augmentation for generalizable deepfake detection},
  author={Yan, Zhiyuan and Luo, Yuhao and Lyu, Siwei and Liu, Qingshan and Wu, Baoyuan},
  journal={arXiv preprint arXiv:2311.11278},
  year={2023}
}
"""

import os
import random
import logging
from collections import defaultdict
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# LSDA Adapter
# ============================================================================

@ADAPTER.register_module(module_name='lsda')
class LSDAAdapter(BaseAdapter):
    """
    LSDA Adapter - Latent Space Data Augmentation for Generalizable Deepfake Detection.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    @staticmethod
    def adjust_config(config: Dict[str, Any], dataloaders: Dict) -> None:
        """
        Adjust forgery_num in config based on the actual number of fake methods
        detected from the training dataset.
        """
        train_loader = dataloaders.get('train')
        if train_loader is None:
            return
        train_dataset = train_loader.dataset
        actual_forgery_num = getattr(train_dataset, 'forgery_num', None)
        if actual_forgery_num is None:
            return
        old_forgery_num = config.get('model', {}).get('forgery_num', 4)
        if actual_forgery_num != old_forgery_num:
            config['model']['forgery_num'] = actual_forgery_num
            logger.info(
                f"[LSDA] Adjusted forgery_num: {old_forgery_num} -> {actual_forgery_num} "
                f"(videos_per_group={1 + actual_forgery_num})"
            )

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build LSDA generator model."""
        model_config = config.get('model', {})

        forgery_num = model_config.get('forgery_num', 4)
        encoder_feat_dim = model_config.get('encoder_feat_dim', 512)
        teacher = model_config.get('teacher', 'efficientnetb4')
        student = model_config.get('student', 'efficientnetb4')
        real_encoder = model_config.get('real_encoder', None)
        pretrained_path = model_config.get('pretrained', None)

        auto_download = (pretrained_path == 'auto')
        if pretrained_path and pretrained_path != 'auto' and not os.path.isabs(pretrained_path):
            from utils import find_project_root
            project_root = find_project_root()
            pretrained_path = os.path.join(project_root, pretrained_path)

        if pretrained_path and pretrained_path != 'auto' and not os.path.exists(pretrained_path):
            logger.warning(f'Pretrained weights not found at: {pretrained_path}. Training from scratch.')
            pretrained_path = None

        model = LSDAGenerator(
            num_classes=forgery_num + 1,
            encoder_feat_dim=encoder_feat_dim,
            num_domains=forgery_num + 1,
            teacher=teacher,
            student=student,
            real_encoder=real_encoder,
            pretrained_path=pretrained_path,
        )

        if auto_download:
            logger.info('Auto-downloading EfficientNet pretrained weights via efficientnet_pytorch.')
        elif pretrained_path:
            logger.info(f'Using EfficientNet pretrained weights from: {pretrained_path}')
        else:
            logger.info('No pretrained model. Training from scratch.')

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build fallback CE loss for framework interface compatibility."""
        return nn.CrossEntropyLoss()

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass for training (grouped) and inference (frame-level)."""
        if inference:
            model_output = self.model(data_dict['image'], label=None, inference=True)
            prob = torch.softmax(model_output, dim=1)[:, 1]
            return {'cls': model_output, 'prob': prob, 'feat': prob}

        model_output = self.model(data_dict['image'], data_dict['label'], inference=False)
        pred, deepfake_loss, total_loss_distillation, domain_loss, loss_real, student_feature = model_output
        loss = (deepfake_loss, total_loss_distillation, domain_loss, loss_real)
        prob = torch.softmax(pred, dim=1)[:, 1]
        return {'cls': pred, 'prob': prob, 'feat': student_feature, 'pred_loss': loss}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Combine LSDA losses computed inside LSDAGenerator.forward."""
        try:
            deepfake_loss, total_loss_distillation, domain_loss, loss_real = pred_dict['pred_loss']
            loss = (
                1.0 * domain_loss
                + 0.5 * deepfake_loss
                + 1.0 * total_loss_distillation
                + 1.0 * loss_real
            )
            loss_dict = {
                'overall': loss,
                'domain': domain_loss,
                'deepfake': deepfake_loss,
                'distillation': total_loss_distillation,
                'real_loss': loss_real,
            }
        except (KeyError, TypeError):
            loss = torch.tensor(0.0, device=pred_dict['cls'].device)
            loss_dict = {'overall': loss}

        return loss_dict['overall'], loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics."""
        label = data_dict['label']
        binary_label = torch.where(label == 0, 0, 1).reshape(-1)

        prob = pred_dict['prob'].reshape(-1)
        probs_2d = torch.stack([1 - prob, prob], dim=1)
        preds = (prob > 0.5).long()

        return {
            'predictions': preds,
            'probabilities': probs_2d,
            'labels': binary_label,
            'batch_size': binary_label.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics with video-level metadata."""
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
# IResNet Components (real encoder)
# ============================================================================

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding."""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution."""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


def set_requires_grad(model, val):
    for p in model.parameters():
        p.requires_grad = val


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None,
                 groups=1, base_width=64, dilation=1):
        super(IBasicBlock, self).__init__()
        if groups != 1 or base_width != 64:
            raise ValueError('BasicBlock only supports groups=1 and base_width=64')
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return out


class IResNet(nn.Module):
    def __init__(self,
                 block, layers, dropout=0, num_features=512, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None, fp16=False, fc_scale=7*7):
        super(IResNet, self).__init__()
        self.fp16 = fp16
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError(f"replace_stride_with_dilation should be None or a 3-element tuple, got {replace_stride_with_dilation}")
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.inplanes, eps=1e-05)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        set_requires_grad(self.layer1, False)
        set_requires_grad(self.layer2, False)
        set_requires_grad(self.layer3, False)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.bn2 = nn.BatchNorm2d(512 * block.expansion, eps=1e-05)
        self.dropout = nn.Dropout(p=dropout, inplace=True)
        self.fc = nn.Linear(512 * block.expansion * fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.1)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, IBasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion, eps=1e-05),
            )
        layers = [
            block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation)
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation)
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        with torch.cuda.amp.autocast(self.fp16):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.prelu(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.bn2(x)
            x = self.dropout(x)
            x = F.avg_pool2d(x, kernel_size=2, stride=2, padding=0)
        return x


def iresnet100(pretrained=False, progress=True, **kwargs):
    if pretrained:
        raise ValueError("Pretrained IResNet100 is not supported here.")
    return IResNet(IBasicBlock, [3, 13, 30, 3], **kwargs)


# ============================================================================
# EfficientNet Feature Extractor for LSDA
# ============================================================================

class LSDAEfficientNet(nn.Module):
    """EfficientNet feature extractor used by LSDA as teacher/student encoder."""

    def __init__(self, pretrain='efficientnet-b4', pretrained_path=None):
        super(LSDAEfficientNet, self).__init__()
        from efficientnet_pytorch import EfficientNet

        if pretrained_path == 'auto':
            self.model = EfficientNet.from_pretrained(pretrain)
        elif pretrained_path and os.path.exists(pretrained_path):
            self.model = EfficientNet.from_pretrained(pretrain, weights_path=pretrained_path)
        else:
            self.model = EfficientNet.from_name(pretrain)

        channel_map = {
            'efficientnet-b1': 1280,
            'efficientnet-b3': 1536,
            'efficientnet-b4': 1792,
            'efficientnet-b5': 2048,
            'efficientnet-b6': 2304,
        }
        if pretrain not in channel_map:
            raise ValueError(f'pretrain is not supported: {pretrain}')
        self.conv = nn.Conv2d(channel_map[pretrain], 512, 1)

    def features(self, x):
        x = self.model.extract_features(x)
        return self.conv(x)

    def forward(self, x):
        return self.features(x)


# ============================================================================
# LSDA Generator (Core Model)
# ============================================================================

class LSDAGenerator(nn.Module):
    """
    LSDA Generator: implements domain-specific encoding, latent space
    augmentation, domain classification, and student knowledge distillation.
    """

    def __init__(self,
                 num_classes,
                 encoder_feat_dim,
                 num_domains=5,
                 teacher='efficientnetb4',
                 student='efficientnetb4',
                 real_encoder=None,
                 pretrained_path=None) -> None:
        super(LSDAGenerator, self).__init__()
        self.num_domains = num_domains
        self.num_classes = num_classes
        self.encoder_feat_dim = encoder_feat_dim
        self.half_fingerprint_dim = encoder_feat_dim // 2

        self.lr = nn.LeakyReLU(inplace=True)
        self.do = nn.Dropout(0.2)
        self.pool = nn.AdaptiveAvgPool2d(1)

        if teacher == 'xception':
            raise NotImplementedError("Xception teacher not supported in this benchmark. Use efficientnetb4.")
        elif teacher == 'efficientnetb4':
            self.encoders_f = nn.ModuleList([self._init_efficient(pretrained_path) for _ in range(self.num_domains - 1)])
        else:
            raise ValueError(f"Unsupported teacher: {teacher}")

        if real_encoder is None:
            self.encoder_c = iresnet100(pretrained=False, fp16=False)
        elif real_encoder == 'efficientnetb4':
            logger.info('real encoder: efficientnetb4')
            self.encoder_c = self._init_efficient(pretrained_path)
        else:
            raise ValueError(f"Unsupported real_encoder: {real_encoder}")

        if student == 'xception':
            raise NotImplementedError("Xception student not supported in this benchmark. Use efficientnetb4.")
        elif student == 'efficientnetb4':
            self.student_encoder = self._init_efficient(pretrained_path)
        else:
            raise ValueError(f"Unsupported student: {student}")

        self.fc_weights = nn.Sequential(
            nn.Conv2d(in_channels=encoder_feat_dim * 2, out_channels=encoder_feat_dim, kernel_size=1, stride=1, padding=0),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels=encoder_feat_dim, out_channels=encoder_feat_dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels=encoder_feat_dim, out_channels=encoder_feat_dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
        )

        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.half_fingerprint_dim * 2, self.half_fingerprint_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(self.half_fingerprint_dim, num_domains),
        )

        self.binary_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.encoder_feat_dim, 512),
            nn.LeakyReLU(inplace=True),
            nn.Linear(512, 2),
        )

        self.cls_criterion = nn.CrossEntropyLoss()

    def _init_efficient(self, pretrained_path=None):
        return LSDAEfficientNet(pretrain='efficientnet-b4', pretrained_path=pretrained_path)

    def features(self, cat_data):
        return self.student_encoder.features(cat_data)

    def classifier(self, fea):
        out = self.binary_classifier(fea)
        return out, None

    def real_fake_feature_extract(self, cat_data):
        _, video_per_group, _, _, _ = cat_data.shape
        domain_f_chunks = defaultdict(list)
        domain_c_chunks = defaultdict(list)

        for domain_id in range(video_per_group):
            domain_data_tensor = cat_data[:, domain_id]
            c_chunk = self.encoder_c(domain_data_tensor)
            if domain_id > 0:
                f_chunk = self.encoders_f[domain_id - 1].features(domain_data_tensor)
                domain_f_chunks[domain_id - 1] = f_chunk
            domain_c_chunks[domain_id] = c_chunk

        all_f_outputs = torch.stack(list(domain_f_chunks.values())).transpose(1, 0)
        all_c_outputs = torch.stack(list(domain_c_chunks.values())).transpose(1, 0)
        return all_f_outputs, all_c_outputs

    def augment_domains(self, groups_feature_maps):
        def hard_example_interpolation(z_i, hard_example, lambda_1):
            return z_i + lambda_1 * (hard_example - z_i)

        def hard_example_extrapolation(z_i, mean_latent, lambda_2):
            return z_i + lambda_2 * (z_i - mean_latent)

        def add_gaussian_noise(z_i, sigma, lambda_3):
            epsilon = torch.randn_like(z_i) * sigma
            return z_i + lambda_3 * epsilon

        def difference_transform(z_i, z_j, z_k, lambda_4):
            return z_i + lambda_4 * (z_j - z_k)

        def distance(z_i, z_j):
            return torch.norm(z_i - z_j)

        domain_number = len(groups_feature_maps[0])
        domain_means = []
        for domain_idx in range(domain_number):
            all_samples_in_domain = torch.cat([group[domain_idx] for group in groups_feature_maps], dim=0)
            domain_means.append(torch.mean(all_samples_in_domain, dim=0))

        hard_examples = []
        for domain_idx in range(domain_number):
            all_samples_in_domain = torch.cat([group[domain_idx] for group in groups_feature_maps], dim=0)
            distances = torch.tensor([distance(z, domain_means[domain_idx]) for z in all_samples_in_domain])
            hard_examples.append(all_samples_in_domain[torch.argmax(distances)])

        augmented_groups = []
        for group_feature_maps in groups_feature_maps:
            augmented_domains = []
            for domain_idx, domain_feature_maps in enumerate(group_feature_maps):
                augmentations = [
                    lambda z, d=domain_idx: hard_example_interpolation(z, hard_examples[d], random.random()),
                    lambda z, d=domain_idx: hard_example_extrapolation(z, domain_means[d], random.random()),
                    lambda z: add_gaussian_noise(z, random.random(), random.random()),
                    lambda z, df=domain_feature_maps: difference_transform(z, df[0], df[-1], random.random()),
                ]
                chosen_aug = random.choice(augmentations)
                augmented = torch.stack([chosen_aug(z) for z in domain_feature_maps])
                augmented_domains.append(augmented)
            augmented_groups.append(torch.stack(augmented_domains))

        return torch.stack(augmented_groups)

    def mixup_in_latent_space(self, data):
        bs, num_domains = data.shape[0], data.shape[1]
        mixed_data = torch.zeros_like(data)

        for i in range(bs):
            shuffled_idxs = torch.randperm(num_domains, device=data.device)
            alpha = torch.rand(1, device=data.device) * 1.5 + 0.5
            lambda_ = torch.distributions.beta.Beta(alpha.cpu(), alpha.cpu()).sample().to(data.device)
            while lambda_.ndim < data.ndim - 1:
                lambda_ = lambda_.unsqueeze(-1)
            mixed_data[i] = lambda_ * data[i] + (1 - lambda_) * data[i, shuffled_idxs]

        return mixed_data

    def rotate_trans(self, fake_fs, rotation_degree_range=(-30, 30)):
        rotation_degree = torch.rand(1, device=fake_fs.device) * (rotation_degree_range[1] - rotation_degree_range[0]) + rotation_degree_range[0]
        rotation_radians = rotation_degree * (torch.pi / 180.0)
        cos_r = torch.cos(rotation_radians).squeeze()
        sin_r = torch.sin(rotation_radians).squeeze()

        identity_affine = torch.tensor([
            [cos_r, -sin_r, 0.0],
            [sin_r, cos_r, 0.0],
        ], dtype=torch.float32, device=fake_fs.device)
        theta = identity_affine.unsqueeze(0).repeat(fake_fs.size(0), 1, 1)
        grid = F.affine_grid(theta, fake_fs.size(), align_corners=False)
        return F.grid_sample(fake_fs, grid, align_corners=False)

    @staticmethod
    def cosine_similarity_loss(x, y, dim=1, eps=1e-8):
        x_norm = x / (x.norm(dim=dim, keepdim=True) + eps)
        y_norm = y / (y.norm(dim=dim, keepdim=True) + eps)
        cos_sim = (x_norm * y_norm).sum(dim=dim)
        return 1 - cos_sim

    @staticmethod
    def js_loss(inputs, targets):
        inputs_prob = F.softmax(inputs, dim=1)
        targets_prob = F.softmax(targets, dim=1)
        avg_prob = (inputs_prob + targets_prob) / 2

        kl_div_loss = nn.KLDivLoss(reduction='batchmean')
        kl_inputs = kl_div_loss(inputs_prob.clamp_min(1e-8).log(), avg_prob.clamp_min(1e-8))
        kl_targets = kl_div_loss(targets_prob.clamp_min(1e-8).log(), avg_prob.clamp_min(1e-8))
        return 0.5 * (kl_inputs + kl_targets)

    def forward(self, cat_data, label=None, inference=False):
        if inference:
            student_feature = self.student_encoder.features(cat_data)
            return self.binary_classifier(student_feature)

        number_of_groups, video_per_group, c, h, w = cat_data.shape

        f_outputs, c_outputs = self.real_fake_feature_extract(cat_data)
        f_outputs_aug = self.augment_domains(f_outputs)
        mix_f_outputs = self.mixup_in_latent_space(f_outputs)

        _, _, _, ch, fh, fw = f_outputs_aug.shape
        aug_fake = torch.cat([f_outputs_aug, mix_f_outputs], dim=2).reshape(-1, ch * 2, fh, fw)
        fc = self.fc_weights(aug_fake).reshape(number_of_groups, video_per_group - 1, ch, fh, fw)

        real = c_outputs[:, 0]
        loss_real_parts = [
            self.cosine_similarity_loss(real, c_outputs[:, d_idx]).mean()
            for d_idx in range(1, video_per_group)
        ]
        loss_real = sum(loss_real_parts) / len(loss_real_parts) if loss_real_parts else torch.tensor(0.0, device=cat_data.device)

        flat_images = cat_data.reshape(-1, c, h, w)
        student_feature = self.student_encoder.features(flat_images)
        pred = self.binary_classifier(student_feature)

        flat_label = label.contiguous().reshape(-1)
        binary_label = torch.where(flat_label == 0, 0, 1)
        deepfake_loss = self.cls_criterion(pred, binary_label)

        # Reshape student features per group to match teacher/augmented fake features
        sf_grouped = student_feature.reshape(number_of_groups, video_per_group, *student_feature.shape[1:])
        student_fake = sf_grouped[:, 1:]
        target_fake = 0.5 * (f_outputs[:, :, 0] + fc[:, :, 0]) if fc.shape[2] >= 1 else f_outputs[:, :, 0]

        distill_losses = [
            F.mse_loss(student_fake[:, d_idx], target_fake[:, d_idx])
            for d_idx in range(video_per_group - 1)
        ]
        total_loss_distillation = sum(distill_losses) / len(distill_losses) if distill_losses else torch.tensor(0.0, device=cat_data.device)

        # Domain classification on pooled features
        pooled_feat = F.adaptive_avg_pool2d(student_feature, (1, 1)).flatten(1)
        if pooled_feat.shape[1] >= self.half_fingerprint_dim * 2:
            domain_inp = pooled_feat[:, :self.half_fingerprint_dim * 2].unsqueeze(-1).unsqueeze(-1)
            domain_logits = self.mlp(domain_inp)
            domain_targets = flat_label % self.num_domains
            domain_loss = self.cls_criterion(domain_logits, domain_targets)
        else:
            domain_loss = torch.tensor(0.0, device=cat_data.device)

        return pred, deepfake_loss, total_loss_distillation, domain_loss, loss_real, student_feature
