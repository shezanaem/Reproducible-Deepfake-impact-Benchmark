"""
# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-0706

The code is for ResNet34 backbone.
"""

import logging
import os
from typing import Any, Dict

import torch
import torch.nn as nn
import torchvision

logger = logging.getLogger(__name__)


class ResNet34(nn.Module):
    def __init__(self, resnet_config: Dict[str, Any]):
        super(ResNet34, self).__init__()
        """ Constructor
        Args:
            resnet_config: configuration file with the dict format
        """
        self.num_classes = resnet_config.get("num_classes", 2)
        inc = resnet_config.get("inc", 3)
        self.mode = resnet_config.get("mode", "original")
        pretrained_cfg = resnet_config.get("pretrained", True)

        weights = None
        if pretrained_cfg:
            try:
                weights = torchvision.models.ResNet34_Weights.DEFAULT
            except AttributeError:
                weights = None

        try:
            if weights is not None:
                resnet = torchvision.models.resnet34(weights=weights)
            else:
                resnet = torchvision.models.resnet34(pretrained=bool(pretrained_cfg))
        except Exception as exc:
            logger.warning("Failed to load ResNet-34 pretrained weights: %s", exc)
            resnet = torchvision.models.resnet34(weights=None)

        if isinstance(pretrained_cfg, str) and pretrained_cfg and os.path.exists(pretrained_cfg):
            try:
                raw_sd = torch.load(pretrained_cfg, map_location="cpu", weights_only=True)
            except TypeError:
                raw_sd = torch.load(pretrained_cfg, map_location="cpu")
            state_dict = raw_sd["state_dict"] if isinstance(raw_sd, dict) and "state_dict" in raw_sd else raw_sd
            cleaned = {k.replace("module.", ""): v for k, v in state_dict.items() if not k.startswith("fc.")}
            resnet.load_state_dict(cleaned, strict=False)
            logger.info("Loaded ResNet-34 checkpoint from %s", pretrained_cfg)

        if inc != 3:
            old_conv1 = resnet.conv1
            new_conv1 = nn.Conv2d(
                inc,
                old_conv1.out_channels,
                kernel_size=old_conv1.kernel_size,
                stride=old_conv1.stride,
                padding=old_conv1.padding,
                bias=False,
            )
            with torch.no_grad():
                if inc > 3:
                    repeat = (inc + 2) // 3
                    new_conv1.weight.copy_(old_conv1.weight.repeat(1, repeat, 1, 1)[:, :inc, :, :] / float(repeat))
                else:
                    new_conv1.weight.copy_(old_conv1.weight[:, :inc, :, :])
            resnet.conv1 = new_conv1

        self.resnet = nn.Sequential(*list(resnet.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, self.num_classes)

        if self.mode == "adjust_channel":
            self.adjust_channel = nn.Sequential(
                nn.Conv2d(512, 512, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
            )

    def features(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.resnet(inp)
        if self.mode == "adjust_channel":
            x = self.adjust_channel(x)
        return x

    def classifier(self, features: torch.Tensor) -> torch.Tensor:
        x = self.avgpool(features).flatten(1)
        return self.fc(x)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inp))
