"""
Capsule Network Adapter - Self-Contained Implementation

This file contains the complete Capsule Network method implementation including:
1. VggExtractor (VGG19-based feature extractor)
2. FeatureExtractor (Capsule feature extractor with 10 capsules)
3. RoutingLayer (Dynamic routing for capsule networks)
4. Capsule Adapter for the benchmark framework

Reference:
@inproceedings{nguyen2019capsule,
  title={Capsule-forensics: Using capsule networks to detect forged images and videos},
  author={Nguyen, Huy H and Yamagishi, Junichi and Echizen, Isao},
  booktitle={ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={2307--2311},
  year={2019},
  organization={IEEE}
}

GitHub Reference:
https://github.com/niyunsheng/CORE
"""

import numpy as np
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .base_adapter import BaseAdapter
from .registry import ADAPTER


# ============================================================================
# Capsule Adapter
# ============================================================================

@ADAPTER.register_module(module_name='capsule')
class CapsuleAdapter(BaseAdapter):
    """
    Capsule Network Adapter - Self-contained implementation.

    This adapter includes all components needed for Capsule Network:
- VggExtractor (VGG19 feature extractor)
- FeatureExtractor (10 capsules for feature extraction)
- RoutingLayer (Dynamic routing layer)
- Loss and metric computation
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build the Capsule Network model."""
        model_config = config.get('model', {})

        # Get model parameters
        num_classes = model_config.get('num_classes', 2)

        # Build Capsule Network model
        model = CapsuleNetModel(num_classes=num_classes)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function for Capsule Network."""
        from loss.capsule_loss import CapsuleLoss
        return CapsuleLoss()

    def train(self, mode: bool = True):
        """
        Set training mode, but keep VGG in eval mode.

        This matches the original Capsule-forensics paper design where
        VGG BatchNorm uses running statistics (eval mode) while parameters
        are still updated during training.
        """
        super().train(mode)
        # Keep VGG in eval mode (original paper design)
        if hasattr(self.model, 'vgg_ext'):
            self.model.vgg_ext.vgg_1.eval()
        return self

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            data_dict: Dictionary containing 'image' tensor of shape (B, C, H, W)
            inference: Whether in inference mode

        Returns:
            Dictionary containing predictions:
- 'cls': classification logits (B, num_classes)
- 'prob': probability of fake class (B,)
- 'feat': extracted features
- 'classes': per-capsule class predictions (B, data_out, num_classes)
        """
        pred_dict = self.model(data_dict['image'])
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute losses.

        Args:
            data_dict: Dictionary containing ground truth
            pred_dict: Dictionary containing predictions

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        label = data_dict['label']
        classes = pred_dict['classes']  # (B, data_out, num_classes)

        # Compute capsule loss
        loss = self.loss_func(classes, label)
        loss_dict = {'overall': loss}

        return loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract training metrics.

        Args:
            data_dict: Dictionary containing ground truth
            pred_dict: Dictionary containing predictions

        Returns:
            Dictionary containing metrics information
        """
        # Get predictions and labels
        prob = pred_dict['prob']
        labels = data_dict['label']

        # Convert to numpy
        if isinstance(prob, torch.Tensor):
            prob = prob.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()

        # Compute predicted labels (threshold at 0.5)
        predictions = (prob >= 0.5).astype(np.int32)

        return {
            'predictions': predictions,
            'probabilities': prob,
            'labels': labels,
            'batch_size': len(labels)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract testing metrics.

        Args:
            data_dict: Dictionary containing ground truth
            pred_dict: Dictionary containing predictions

        Returns:
            Dictionary containing metrics information with video names for aggregation
        """
        # Get base metrics
        metrics = self.get_train_metrics(data_dict, pred_dict)

        # Add video names for video-level aggregation
        if 'video_name' in data_dict:
            metrics['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics['methods'] = data_dict['method']

        return metrics

    def get_device_keys(self) -> List[str]:
        """Return list of keys that need to be moved to device."""
        return ['image', 'label']


# ============================================================================
# Capsule Network Model
# ============================================================================

class CapsuleNetModel(nn.Module):
    """
    Capsule Network Model for Deepfake Detection.

    Architecture:
1. VggExtractor: Extract features using VGG19 (layers 0-18)
2. FeatureExtractor: 10 parallel capsule branches
3. RoutingLayer: Dynamic routing between capsules

    Note: VGG is initialized in eval mode (BatchNorm uses running stats)
    but all parameters remain trainable. This is the original paper's design.
    """

    def __init__(self, num_classes: int = 2):
        super(CapsuleNetModel, self).__init__()
        self.num_classes = num_classes

        # VGG feature extractor - train=False means eval mode for BatchNorm
        # but parameters are still trainable (original paper design)
        self.vgg_ext = VggExtractor(train=False)

        # Capsule feature extractor
        self.fea_ext = FeatureExtractor()
        self.fea_ext.apply(self.weights_init)

        # Routing layer
        self.NO_CAPS = 10
        self.routing_stats = RoutingLayer(
            num_input_capsules=self.NO_CAPS,
            num_output_capsules=self.num_classes,
            data_in=8,
            data_out=4,
            num_iterations=2
        )

    def weights_init(self, m):
        """Initialize weights for the network."""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            m.weight.data.normal_(0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            m.weight.data.normal_(1.0, 0.02)
            m.bias.data.fill_(0)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features using VGG and capsule extractor."""
        input = self.vgg_ext(x)
        feature = self.fea_ext(input)
        return feature

    def classifier(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Classify using routing layer."""
        z = self.routing_stats(features, random=False, dropout=0.0)
        # z[b, data, out_caps]
        classes = F.softmax(z, dim=-1)
        class_ = classes.detach()
        class_ = class_.mean(dim=1)
        return classes, class_

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Dictionary containing:
- 'cls': classification logits averaged over capsules (B, num_classes)
- 'prob': probability of fake class (B,)
- 'feat': extracted features
- 'classes': per-capsule class predictions (B, data_out, num_classes)
        """
        # Extract features
        features = self.features(x)

        # Get predictions
        preds, pred = self.classifier(features)

        # Get probability of fake class (class 1)
        prob = torch.softmax(pred, dim=1)[:, 1]

        # Build prediction dict
        pred_dict = {
            'cls': pred,
            'prob': prob,
            'feat': features,
            'classes': preds
        }

        return pred_dict


# ============================================================================
# VGG Extractor
# ============================================================================

class VggExtractor(nn.Module):
    """
    VGG19-based feature extractor.

    Uses the first 19 layers (0-18) of VGG19 pretrained on ImageNet.
    Output: Feature maps of shape (B, 256, H/8, W/8)

    Note: Default train=False sets VGG to eval mode (BatchNorm uses running
    statistics instead of batch statistics), but all parameters remain
    trainable. This is the original Capsule-forensics paper design.
    """

    def __init__(self, train=False):
        super(VggExtractor, self).__init__()
        # Use new torchvision API to avoid deprecation warning
        self.vgg_1 = self.Vgg(models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1), 0, 18)
        if train:
            self.vgg_1.train(mode=True)
            self.freeze_gradient()
        else:
            # Eval mode: BatchNorm uses running stats, but params are trainable
            self.vgg_1.eval()

    def Vgg(self, vgg, begin, end):
        """Extract layers from VGG."""
        features = nn.Sequential(*list(vgg.features.children())[begin:(end+1)])
        return features

    def freeze_gradient(self, begin=0, end=9):
        """Freeze gradients for specified layers (first 10 layers by default)."""
        for i in range(begin, end+1):
            for param in self.vgg_1[i].parameters():
                param.requires_grad = False

    def forward(self, input):
        return self.vgg_1(input)


# ============================================================================
# Feature Extractor (Capsule Branches)
# ============================================================================

class FeatureExtractor(nn.Module):
    """
    Capsule-based feature extractor.

    Contains 10 parallel capsule branches, each processing the VGG features
    through convolutions and statistics computation.
    """

    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.NO_CAPS = 10  # Number of capsules
        self.capsules = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(256, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 16, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                StatsNet(),
                nn.Conv1d(2, 8, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(8),
                nn.Conv1d(8, 1, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(1),
                View(-1, 8),
            )
            for _ in range(self.NO_CAPS)
        ])

    def squash(self, tensor, dim):
        """Squash function for capsule networks."""
        squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
        scale = squared_norm / (1 + squared_norm)
        return scale * tensor / (torch.sqrt(squared_norm))

    def forward(self, x):
        """Forward pass through all capsule branches."""
        outputs = [capsule(x) for capsule in self.capsules]
        output = torch.stack(outputs, dim=-1)
        return self.squash(output, dim=-1)


# ============================================================================
# Helper Modules
# ============================================================================

class StatsNet(nn.Module):
    """
    Statistics computation module.

    Computes mean and standard deviation across spatial dimensions.
    """

    def __init__(self):
        super(StatsNet, self).__init__()

    def forward(self, x):
        # x: (B, C, H, W)
        x = x.view(x.data.shape[0], x.data.shape[1], x.data.shape[2]*x.data.shape[3])
        # x: (B, C, H*W)

        mean = torch.mean(x, 2)
        std = torch.std(x, 2)

        return torch.stack((mean, std), dim=1)  # (B, 2, C)


class View(nn.Module):
    """Reshape module for use in nn.Sequential."""

    def __init__(self, *shape):
        super(View, self).__init__()
        self.shape = shape

    def forward(self, input):
        return input.view(self.shape)


# ============================================================================
# Routing Layer (Dynamic Routing)
# ============================================================================

class RoutingLayer(nn.Module):
    """
    Dynamic Routing Layer for Capsule Networks.

    Implements the dynamic routing algorithm between capsule layers.
    """

    def __init__(self, num_input_capsules, num_output_capsules, data_in, data_out, num_iterations):
        super(RoutingLayer, self).__init__()

        self.num_iterations = num_iterations
        self.route_weights = nn.Parameter(
            torch.randn(num_output_capsules, num_input_capsules, data_out, data_in)
        )

    def squash(self, tensor, dim):
        """Squash function for capsule networks."""
        squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
        scale = squared_norm / (1 + squared_norm)
        return scale * tensor / (torch.sqrt(squared_norm))

    def forward(self, x, random, dropout):
        """
        Forward pass with dynamic routing.

        Args:
            x: Input tensor of shape (B, data, in_caps)
            random: Whether to add noise to routing weights
            dropout: Dropout probability

        Returns:
            Output tensor of shape (B, data_out, out_caps)
        """
        # x[b, data, in_caps]
        x = x.transpose(2, 1)
        # x[b, in_caps, data]

        if random:
            noise = torch.Tensor(0.01*torch.randn(*self.route_weights.size())).cuda()
            route_weights = self.route_weights + noise
        else:
            route_weights = self.route_weights

        priors = route_weights[:, None, :, :, :] @ x[None, :, :, :, None]
        # route_weights [out_caps , 1 , in_caps , data_out , data_in]
        # x             [   1     , b , in_caps , data_in ,    1    ]
        # priors        [out_caps , b , in_caps , data_out,    1    ]

        priors = priors.transpose(1, 0)
        # priors[b, out_caps, in_caps, data_out, 1]

        if dropout > 0.0:
            drop = torch.Tensor(torch.FloatTensor(*priors.size()).bernoulli(1.0 - dropout)).cuda()
            priors = priors * drop

        # logits = torch.Tensor(torch.zeros(*priors.size())).cuda()
        logits = torch.Tensor(torch.zeros(*priors.size())).to(priors.device)
        # logits[b, out_caps, in_caps, data_out, 1]

        num_iterations = self.num_iterations

        for i in range(num_iterations):
            probs = F.softmax(logits, dim=2)
            outputs = self.squash((probs * priors).sum(dim=2, keepdim=True), dim=3)

            if i != self.num_iterations - 1:
                delta_logits = priors * outputs
                logits = logits + delta_logits

        # outputs[b, out_caps, 1, data_out, 1]
        outputs = outputs.squeeze()

        if len(outputs.shape) == 3:
            outputs = outputs.transpose(2, 1).contiguous()
        else:
            outputs = outputs.unsqueeze_(dim=0).transpose(2, 1).contiguous()
        # outputs[b, data_out, out_caps]

        return outputs
