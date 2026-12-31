"""
D3 Adapter - Discrepancy Deepfake Detector (CVPR 2025).

This file contains the complete D3 method implementation including:
1. D3Model (CLIP visual feature extraction + patch shuffling + attention head)
2. TransformerAttention module
3. D3 Adapter for the benchmark framework

This is a frame-level method: each frame is processed independently.
Output is a single logit (BCEWithLogitsLoss).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER

try:
    import clip as openai_clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: OpenAI clip package not installed. "
          "Install with: pip install git+https://github.com/openai/CLIP.git")


# ============================================================================
# D3 Adapter
# ============================================================================

@ADAPTER.register_module(module_name='d3')
class D3Adapter(BaseAdapter):
    """
    D3 Adapter - Discrepancy Deepfake Detector.

    Frame-level method using frozen CLIP backbone with
    patch shuffling + transformer attention for binary classification.

    Output: single logit -> BCEWithLogitsLoss.
    """

    def __init__(self, config: Dict[str, Any]):
        if not CLIP_AVAILABLE:
            raise ImportError(
                "D3 requires the OpenAI CLIP package. "
                "Install with: pip install git+https://github.com/openai/CLIP.git"
            )
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        model_config = config.get('model', {})
        clip_name = model_config.get('clip_model', 'ViT-L/14')
        num_classes = model_config.get('num_classes', 1)
        shuffle_times = model_config.get('shuffle_times', 1)
        original_times = model_config.get('original_times', 1)
        patch_size = model_config.get('patch_size', [14])

        model = D3Model(
            clip_name=clip_name,
            num_classes=num_classes,
            shuffle_times=shuffle_times,
            original_times=original_times,
            patch_size=patch_size,
        )

        pretrained = model_config.get('pretrained', None)
        if pretrained:
            print(f"[D3] Loading pretrained weights from {pretrained}")
            checkpoint = torch.load(pretrained, map_location='cpu')
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=False)
            elif 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            data_dict: Dictionary with 'image' [B, 3, 224, 224] and 'label' [B]

        Returns:
            dict with 'cls' (logits [B, 1]), 'prob' (probabilities [B])
        """
        logits = self.model(data_dict['image'])  # (B, 1)
        prob = torch.sigmoid(logits.squeeze(1))   # (B,)
        pred_dict = {'cls': logits, 'prob': prob}
        return pred_dict

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        labels = data_dict['label']
        logits = pred_dict['cls']  # (B, 1)
        loss = self.loss_func(logits, labels)
        loss_dict = {'cls': loss}
        return loss, loss_dict

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        labels = data_dict['label']
        prob = pred_dict['prob']  # (B,) sigmoid probabilities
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


# ============================================================================
# Transformer Attention Module
# ============================================================================

class TransformerAttention(nn.Module):
    """Transformer self-attention used to combine shuffled and original features."""

    def __init__(self, input_dim, output_dim, last_dim=1):
        super().__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.fc = nn.Linear(input_dim * output_dim, last_dim)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attention = torch.matmul(q, k.transpose(1, 2))
        attention = attention / torch.sqrt(torch.tensor(k.size(-1), dtype=torch.float32, device=x.device))
        attention = self.softmax(attention)
        output = torch.matmul(attention, v)
        output = output.view(output.shape[0], -1)
        output = self.fc(output)
        return output


# ============================================================================
# D3 Model
# ============================================================================

CLIP_CHANNELS = {
    "ViT-L/14": 1024,
    "ViT-B/16": 768,
    "ViT-B/32": 512,
    "RN50": 1024,
}


class D3Model(nn.Module):
    """
    D3: Discrepancy Deepfake Detector.

    Uses frozen CLIP backbone with dual-branch (original + shuffled)
    and transformer attention for binary classification.
    """

    def __init__(self, clip_name='ViT-L/14', num_classes=1,
                 shuffle_times=1, patch_size=None, original_times=1):
        super().__init__()
        self.clip_name = clip_name
        self.num_classes = num_classes
        self.shuffle_times = shuffle_times
        self.original_times = original_times
        self.patch_size = patch_size if patch_size is not None else [14]

        self.clip_model, _ = openai_clip.load(clip_name, device='cpu')
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.features = None
        self._register_hook()

        feat_dim = CLIP_CHANNELS.get(clip_name, 1024)
        self.attention_head = TransformerAttention(
            feat_dim,
            shuffle_times + original_times,
            last_dim=num_classes
        )

    def _register_hook(self):
        """Register forward hook on CLIP's ln_post to capture penultimate features."""
        def hook(module, input, output):
            self.features = output.clone()

        for name, module in self.clip_model.visual.named_children():
            if name == "ln_post":
                module.register_forward_hook(hook)

    def shuffle_patches(self, x, patch_size):
        """Shuffle non-overlapping patches in the image."""
        B, C, H, W = x.size()
        patches = F.unfold(x, kernel_size=patch_size, stride=patch_size, dilation=1)
        shuffled_patches = patches[:, :, torch.randperm(patches.size(-1), device=x.device)]
        shuffled_images = F.fold(
            shuffled_patches, output_size=(H, W),
            kernel_size=patch_size, stride=patch_size
        )
        return shuffled_images

    def forward(self, x, return_feature=False):
        features = []
        with torch.no_grad():
            for _ in range(self.shuffle_times):
                self.clip_model.encode_image(
                    self.shuffle_patches(x, patch_size=self.patch_size[0])
                )
                features.append(self.features)

            self.clip_model.encode_image(x)
            for _ in range(self.original_times):
                features.append(self.features.clone())

        stacked = torch.stack(features, dim=-2)
        output = self.attention_head(stacked.float())
        return output
