"""
EfficientNet-B4 Backbone for Gen_Deepfake Benchmark.

Original implementation from reference implementation (Zhiyuan Yan et al.)
Adapted for shared backbone usage in Gen_Deepfake Benchmark.

Depends on: efficientnet_pytorch (pip install efficientnet-pytorch)

Reference:
@inproceedings{tan2019efficientnet,
  title={Efficientnet: Rethinking model scaling for convolutional neural networks},
  author={Tan, Mingxing and Le, Quoc},
  booktitle={International conference on machine learning},
  pages={6105--6114},
  year={2019},
  organization={PMLR}
}
"""

import logging
import os
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet

logger = logging.getLogger(__name__)


class EfficientNetB4(nn.Module):
    def __init__(self, efficientnetb4_config: Dict[str, Any]):
        super(EfficientNetB4, self).__init__()
        self.num_classes = efficientnetb4_config.get("num_classes", 2)
        inc = efficientnetb4_config.get("inc", 3)
        self.dropout = efficientnetb4_config.get("dropout", False)
        self.mode = efficientnetb4_config.get("mode", "original")

        pretrained_cfg = efficientnetb4_config.get("pretrained", None)
        if pretrained_cfg:
            try:
                if os.path.exists(str(pretrained_cfg)):
                    self.efficientnet = EfficientNet.from_pretrained(
                        "efficientnet-b4", weights_path=str(pretrained_cfg)
                    )
                else:
                    self.efficientnet = EfficientNet.from_pretrained("efficientnet-b4")
            except Exception as exc:
                logger.warning("Failed to load EfficientNet-B4 pretrained weights (%s): %s", pretrained_cfg, exc)
                self.efficientnet = EfficientNet.from_name("efficientnet-b4")
        else:
            self.efficientnet = EfficientNet.from_name("efficientnet-b4")

        in_channels = self.efficientnet._conv_stem.in_channels
        out_channels = self.efficientnet._conv_stem.out_channels
        if inc != in_channels:
            new_stem = nn.Conv2d(
                inc,
                out_channels,
                kernel_size=self.efficientnet._conv_stem.kernel_size,
                stride=self.efficientnet._conv_stem.stride,
                padding=self.efficientnet._conv_stem.padding,
                bias=False,
            )
            if inc == 3 and in_channels == 3:
                with torch.no_grad():
                    new_stem.weight.copy_(self.efficientnet._conv_stem.weight)
            self.efficientnet._conv_stem = new_stem

        self.efficientnet._fc = nn.Identity()

        if self.dropout:
            self.dropout_layer = nn.Dropout(p=float(self.dropout))

        self.last_layer = nn.Linear(1792, self.num_classes)

        if self.mode == "adjust_channel":
            self.adjust_channel = nn.Sequential(
                nn.Conv2d(1792, 512, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
            )

    def _run_blocks(self, x: torch.Tensor, start_idx: int, end_idx: int) -> torch.Tensor:
        total_blocks = max(1, len(self.efficientnet._blocks))
        base_drop_rate = self.efficientnet._global_params.drop_connect_rate or 0.0
        for idx in range(start_idx, end_idx):
            block = self.efficientnet._blocks[idx]
            drop_connect_rate = base_drop_rate * float(idx) / total_blocks if base_drop_rate else None
            x = block(x, drop_connect_rate=drop_connect_rate)
        return x

    def block_part1(self, x: torch.Tensor) -> torch.Tensor:
        x = self.efficientnet._swish(self.efficientnet._bn0(self.efficientnet._conv_stem(x)))
        return self._run_blocks(x, 0, min(10, len(self.efficientnet._blocks)))

    def block_part2(self, x: torch.Tensor) -> torch.Tensor:
        return self._run_blocks(x, min(10, len(self.efficientnet._blocks)), min(22, len(self.efficientnet._blocks)))

    def block_part3(self, x: torch.Tensor) -> torch.Tensor:
        x = self._run_blocks(x, min(22, len(self.efficientnet._blocks)), len(self.efficientnet._blocks))
        return self.efficientnet._swish(self.efficientnet._bn1(self.efficientnet._conv_head(x)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.efficientnet.extract_features(x)
        if self.mode == "adjust_channel":
            x = self.adjust_channel(x)
        return x

    def end_points(self, x: torch.Tensor):
        return self.efficientnet.extract_endpoints(x)

    def classifier(self, x: torch.Tensor) -> torch.Tensor:
        x = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        if self.dropout:
            x = self.dropout_layer(x)
        self.last_emb = x
        return self.last_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
