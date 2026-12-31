"""
TimeSformer Adapter for Gen_Deepfake Benchmark.

This adapter wraps the TimeSformer (TimesformerModel from HuggingFace transformers)
for deepfake detection. It uses the pretrained TimeSformer's space-time attention
mechanism to process video clips and output binary classification logits/probabilities.

The model processes video clips of shape (B, T, C, H, W) and outputs:
- CLS token features of shape (B, 768)
- Classification logits of shape (B, 2)

Reference:
@inproceedings{bertasius2021space,
  title={Is space-time attention all you need for video understanding?},
  author={Bertasius, Gedas and Wang, Heng and Torresani, Lorenzo},
  booktitle={ICML},
  volume={2},
  number={3},
  pages={4},
  year={2021}
}
"""

import logging
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)


# ============================================================================
# TimeSformer Adapter
# ============================================================================

@ADAPTER.register_module(module_name='timetransformer')
class TimeSformerAdapter(BaseAdapter):
    """
    TimeSformer Adapter - wraps HuggingFace TimesformerModel for deepfake detection.

    Input: (B, T, C, H, W) video clips
    Output: binary classification (real/fake)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build TimeSformer model using HuggingFace pretrained weights or config fallback."""
        model_config = config.get('model', {})
        dataset_config = config.get('dataset', {})

        pretrained = model_config.get('pretrained', 'facebook/timesformer-base-finetuned-k400')
        num_classes = model_config.get('num_classes', 2)
        clip_size = dataset_config.get('clip_size', model_config.get('num_frames', 8))
        resolution = dataset_config.get('resolution', model_config.get('image_size', 224))

        return TimeSformerDetector(
            pretrained=pretrained,
            num_classes=num_classes,
            num_frames=clip_size,
            image_size=resolution,
        )

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function from config."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass on (B, T, C, H, W) video clips."""
        return self.model(data_dict['image'])

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute classification loss."""
        label = data_dict['label'].long()
        pred = pred_dict['cls']
        loss = self.loss_func(pred, label)
        return loss, {'overall': loss, 'cls': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for MetricsCalculator."""
        labels = data_dict['label']
        probs = pred_dict['prob']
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
        """Return keys that need to be moved to device."""
        return ['image', 'label']


# ============================================================================
# TimeSformer Detector Model
# ============================================================================

class TimeSformerDetector(nn.Module):
    """
    TimeSformer-based deepfake detector.

    Wraps HuggingFace TimesformerModel with a linear classification head
    over the CLS token representation.
    """

    def __init__(
        self,
        pretrained: str = 'facebook/timesformer-base-finetuned-k400',
        num_classes: int = 2,
        num_frames: int = 8,
        image_size: int = 224,
    ):
        super().__init__()
        self.backbone = self.build_backbone(pretrained, num_frames=num_frames, image_size=image_size)
        hidden_size = getattr(self.backbone.config, 'hidden_size', 768)
        self.head = nn.Linear(hidden_size, num_classes)

    def build_backbone(self, pretrained: str, num_frames: int = 8, image_size: int = 224):
        """
        Build TimeSformer backbone from HuggingFace pretrained weights or local path.
        Falls back to random initialization if pretrained loading fails.
        """
        from transformers import TimesformerConfig, TimesformerModel

        if pretrained and str(pretrained).lower() != 'none':
            try:
                backbone = TimesformerModel.from_pretrained(pretrained, use_safetensors=True)
                logger.info("Loaded TimeSformer pretrained weights from: %s", pretrained)
                return backbone
            except Exception as exc:
                logger.warning(
                    "Failed to load pretrained TimeSformer (%s): %s. "
                    "Falling back to random initialization with TimesformerConfig.",
                    pretrained,
                    exc,
                )

        cfg = TimesformerConfig(
            image_size=image_size,
            num_frames=num_frames,
            num_channels=3,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            attention_type='divided_space_time',
        )
        return TimesformerModel(cfg)

    def features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Extract CLS token features from input clips of shape (B, T, C, H, W).
        """
        outputs = self.backbone(pixel_values=pixel_values)
        return outputs.last_hidden_state[:, 0]

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        """Classify extracted video features."""
        return self.head(features)

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass returning logits, probabilities, and CLS features."""
        features = self.features(pixel_values)
        pred = self.classifier(features)
        prob = torch.softmax(pred, dim=1)
        return {'cls': pred, 'prob': prob, 'feat': features}
