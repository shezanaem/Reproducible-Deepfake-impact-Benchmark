"""
Backbone models for Gen_Deepfake Benchmark.
"""

from .efficientnet import EfficientNetB4
from .resnet34 import ResNet34
from .xception import Block, SeparableConv2d, XceptionBackbone

__all__ = [
    "XceptionBackbone",
    "SeparableConv2d",
    "Block",
    "EfficientNetB4",
    "ResNet34",
]
