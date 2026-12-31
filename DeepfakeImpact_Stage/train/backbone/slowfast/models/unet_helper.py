#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""3D U-Net decoder helpers and parameter freeze/unfreeze utilities."""

from typing import Iterable, Optional

import torch.nn as nn

from .resnet_helper import ResBlock, get_trans_func

try:
    from inplace_abn import InPlaceABN  # type: ignore
except ImportError:
    InPlaceABN = None


class Conv3dReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        padding: int = 0,
        stride: int = 1,
        use_batchnorm=True,
    ):
        if use_batchnorm == "inplace" and InPlaceABN is None:
            raise RuntimeError(
                "In order to use `use_batchnorm='inplace'`, the `inplace_abn` "
                "package must be installed. See: https://github.com/mapillary/inplace_abn"
            )

        use_bias = not bool(use_batchnorm)
        conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=use_bias,
        )
        relu = nn.ReLU(inplace=True)

        if use_batchnorm == "inplace":
            bn = InPlaceABN(out_channels, activation="leaky_relu", activation_param=0.0)
            relu = nn.Identity()
        elif use_batchnorm:
            bn = nn.BatchNorm3d(out_channels)
        else:
            bn = nn.Identity()

        super(Conv3dReLU, self).__init__(conv, bn, relu)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_batchnorm=True,
    ):
        super().__init__()
        self.conv1 = Conv3dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv3dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x)


class LightDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_batchnorm=True,
    ):
        super().__init__()
        self.conv1 = Conv3dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )

    def forward(self, x):
        return self.conv1(x)


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_batchnorm=True,
    ):
        super().__init__()
        trans_func = get_trans_func("bottleneck_transform")
        norm_module = nn.BatchNorm3d if use_batchnorm else nn.Identity
        dim_inner = max(1, out_channels // 2)

        self.conv1 = ResBlock(
            in_channels + skip_channels,
            out_channels,
            temp_kernel_size=3,
            stride=1,
            trans_func=trans_func,
            dim_inner=dim_inner,
            num_groups=1,
            stride_1x1=False,
            inplace_relu=True,
            eps=1e-5,
            bn_mmt=0.1,
            dilation=1,
            norm_module=norm_module,
        )
        self.conv2 = ResBlock(
            out_channels,
            out_channels,
            temp_kernel_size=3,
            stride=1,
            trans_func=trans_func,
            dim_inner=dim_inner,
            num_groups=1,
            stride_1x1=False,
            inplace_relu=True,
            eps=1e-5,
            bn_mmt=0.1,
            dilation=1,
            norm_module=norm_module,
        )

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x)


def freeze_net(model: nn.Module, freeze_prefixs: Iterable[str]) -> None:
    prefix_set = set(freeze_prefixs)
    matched = False
    for name, param in model.named_parameters():
        parts = name.split(".")
        prefix = parts[1] if parts and parts[0] == "module" and len(parts) > 1 else parts[0]
        if prefix in prefix_set:
            if param.requires_grad:
                param.requires_grad = False
            matched = True
    assert matched, f"No parameters matched freeze prefixes: {sorted(prefix_set)}"


def unfreeze_net(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True
