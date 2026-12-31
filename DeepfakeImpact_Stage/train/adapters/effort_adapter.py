"""
Effort Adapter - Effective Forgery Detection using SVD Residual Learning

This file contains the complete Effort method implementation including:
1. CLIP-ViT backbone with SVD residual learning
2. Effort Model wrapper
3. Effort Adapter for the benchmark framework

Reference: Based on Effort implementation
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER


# ============================================================================
# Effort Adapter
# ============================================================================

@ADAPTER.register_module(module_name='effort')
class EffortAdapter(BaseAdapter):
    """
    Effort Adapter - CLIP-ViT with SVD residual learning.

    This adapter includes all components needed for Effort:
- CLIP-ViT backbone with SVD decomposition
- Classification head
- Loss computation with optional per-class losses
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build Effort model."""
        model_config = config['model']

        model = EffortModel(
            clip_model_path=model_config.get('clip_model_path', None),
            svd_rank=model_config.get('svd_rank', 1023),
            num_classes=model_config.get('num_classes', 2),
            freeze_backbone=model_config.get('freeze_backbone', True)
        )

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        pred_dict = self.model(data_dict)
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses."""
        labels = data_dict['label']
        logits = pred_dict['cls']

        overall_loss = self.loss_func(logits, labels)
        loss_dict = {'cls': overall_loss}

        mask_real = labels == 0
        mask_fake = labels == 1

        if mask_real.sum() > 0:
            pred_real = logits[mask_real]
            label_real = labels[mask_real]
            loss_dict['real_loss'] = self.loss_func(pred_real, label_real)

        if mask_fake.sum() > 0:
            pred_fake = logits[mask_fake]
            label_fake = labels[mask_fake]
            loss_dict['fake_loss'] = self.loss_func(pred_fake, label_fake)

        return overall_loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for Effort."""
        labels = data_dict['label']
        probs = pred_dict['prob']
        preds = torch.argmax(probs, dim=1)

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': labels.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics for Effort."""
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)

        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']

        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Return keys that need to be moved to device for Effort."""
        return ['image', 'label']


# ============================================================================
# Effort Model Components
# ============================================================================

class EffortModel(nn.Module):
    """
    Effort Model - CLIP-ViT with SVD residual learning.
    """

    def __init__(self, 
                 clip_model_path: str = None,
                 svd_rank: int = 1023,
                 num_classes: int = 2,
                 freeze_backbone: bool = True):
        super().__init__()

        self.svd_rank = svd_rank
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone

        self.backbone = self._build_backbone(clip_model_path)
        self.head = nn.Linear(1024, num_classes)

        print(f"[Effort] Model initialized with SVD rank={svd_rank}")
        self._print_trainable_parameters()

    def _build_backbone(self, clip_model_path: str):
        """Build CLIP-ViT backbone with SVD decomposition."""
        try:
            from transformers import CLIPModel
        except ImportError:
            raise ImportError(
                "transformers library is required for Effort. "
                "Install it with: pip install transformers"
            )

        if clip_model_path is None or not os.path.exists(clip_model_path):
            print("[Effort] Loading CLIP model from HuggingFace...")
            clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        else:
            print(f"[Effort] Loading CLIP model from {clip_model_path}")
            clip_model = CLIPModel.from_pretrained(clip_model_path)

        vision_model = clip_model.vision_model
        vision_model = apply_svd_residual_to_self_attn(vision_model, r=self.svd_rank)

        return vision_model

    def _print_trainable_parameters(self):
        """Print trainable parameter statistics."""
        num_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        num_total = sum(p.numel() for p in self.parameters())
        print(f"[Effort] Trainable parameters: {num_trainable:,} / {num_total:,} "
              f"({100.0 * num_trainable / num_total:.2f}%)")

    def features(self, data_dict: dict) -> torch.Tensor:
        """Extract features using backbone."""
        image = data_dict['image']
        feat = self.backbone(image)['pooler_output']
        return feat

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        """Apply classification head."""
        return self.head(features)

    def forward(self, data_dict: dict, inference: bool = False) -> dict:
        """Forward pass."""
        features = self.features(data_dict)
        logits = self.classifier(features)
        probs = torch.softmax(logits, dim=1)

        return {
            'cls': logits,
            'prob': probs,
            'feat': features
        }


# ============================================================================
# SVD Residual Components
# ============================================================================

class SVDResidualLinear(nn.Module):
    """
    Linear layer with SVD decomposition: W = W_main + W_residual.
    """

    def __init__(self, in_features, out_features, r, bias=True, init_weight=None):
        super(SVDResidualLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r

        self.weight_main = nn.Parameter(
            torch.Tensor(out_features, in_features), 
            requires_grad=False
        )
        if init_weight is not None:
            self.weight_main.data.copy_(init_weight)
        else:
            nn.init.kaiming_uniform_(self.weight_main, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
            nn.init.zeros_(self.bias)
        else:
            self.register_parameter('bias', None)

        self.S_residual = None
        self.U_residual = None
        self.V_residual = None

    def compute_current_weight(self):
        """Compute current weight matrix (main + residual)."""
        if self.S_residual is not None:
            residual = self.U_residual @ torch.diag(self.S_residual) @ self.V_residual
            return self.weight_main + residual
        return self.weight_main

    def forward(self, x):
        """Forward pass."""
        weight = self.compute_current_weight()
        return F.linear(x, weight, self.bias)

    def compute_orthogonal_loss(self):
        """Compute orthogonality loss for residual components."""
        if self.U_residual is None or self.V_residual is None:
            return torch.tensor(0.0, device=self.weight_main.device)

        UUT_residual = self.U_residual @ self.U_residual.t()
        UUT_identity = torch.eye(UUT_residual.size(0), device=UUT_residual.device)

        VVT_residual = self.V_residual @ self.V_residual.t()
        VVT_identity = torch.eye(VVT_residual.size(0), device=VVT_residual.device)

        return (
            0.5 * torch.norm(UUT_residual - UUT_identity, p='fro')
            + 0.5 * torch.norm(VVT_residual - VVT_identity, p='fro')
        )


def apply_svd_residual_to_self_attn(model, r):
    """Apply SVD decomposition to all Linear layers in self_attn modules."""
    for name, module in model.named_children():
        if 'self_attn' in name:
            for sub_name, sub_module in module.named_modules():
                if isinstance(sub_module, nn.Linear):
                    parent_module = module
                    sub_module_names = sub_name.split('.')
                    for module_name in sub_module_names[:-1]:
                        parent_module = getattr(parent_module, module_name)

                    new_module = replace_with_svd_residual(sub_module, r)
                    setattr(parent_module, sub_module_names[-1], new_module)
        else:
            apply_svd_residual_to_self_attn(module, r)

    for param_name, param in model.named_parameters():
        param.requires_grad = any(
            x in param_name for x in ['S_residual', 'U_residual', 'V_residual']
        )

    return model


def replace_with_svd_residual(module, r):
    """Replace a Linear module with SVDResidualLinear."""
    if not isinstance(module, nn.Linear):
        return module

    in_features = module.in_features
    out_features = module.out_features
    bias = module.bias is not None

    new_module = SVDResidualLinear(
        in_features, out_features, r, 
        bias=bias, 
        init_weight=module.weight.data.clone()
    )

    if bias and module.bias is not None:
        new_module.bias.data.copy_(module.bias.data)

    U, S, Vh = torch.linalg.svd(module.weight.data, full_matrices=False)
    r = min(r, len(S))

    weight_main = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]
    new_module.weight_main.data.copy_(weight_main)

    if len(S) > r:
        new_module.S_residual = nn.Parameter(S[r:].clone())
        new_module.U_residual = nn.Parameter(U[:, r:].clone())
        new_module.V_residual = nn.Parameter(Vh[r:, :].clone())

    return new_module
