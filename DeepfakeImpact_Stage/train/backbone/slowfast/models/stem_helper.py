#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""ResNe(X)t 3D stem helper."""

from typing import List, Sequence

import torch
import torch.nn as nn


class VideoModelStem(nn.Module):
    """
    Video 3D stem module. Provides stem operations of Conv, BN, ReLU, MaxPool
    on input data tensors for one or multiple pathways.
    """

    def __init__(
        self,
        dim_in: Sequence[int],
        dim_out: Sequence[int],
        kernel: Sequence[Sequence[int]],
        stride: Sequence[Sequence[int]],
        padding: Sequence[Sequence[int]],
        inplace_relu: bool = True,
        eps: float = 1e-5,
        bn_mmt: float = 0.1,
        norm_module=nn.BatchNorm3d,
    ):
        super(VideoModelStem, self).__init__()

        assert (
            len({len(dim_in), len(dim_out), len(kernel), len(stride), len(padding)})
            == 1
        ), "Input pathway dimensions are not consistent."
        self.num_pathways = len(dim_in)
        self.kernel = list(kernel)
        self.stride = list(stride)
        self.padding = list(padding)
        self.inplace_relu = inplace_relu
        self.eps = eps
        self.bn_mmt = bn_mmt
        self._construct_stem(list(dim_in), list(dim_out), norm_module)

    def _construct_stem(self, dim_in: List[int], dim_out: List[int], norm_module) -> None:
        for pathway in range(self.num_pathways):
            stem = ResNetBasicStem(
                dim_in[pathway],
                dim_out[pathway],
                self.kernel[pathway],
                self.stride[pathway],
                self.padding[pathway],
                self.inplace_relu,
                self.eps,
                self.bn_mmt,
                norm_module,
            )
            self.add_module(f"pathway{pathway}_stem", stem)

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        assert len(x) == self.num_pathways, (
            f"Input tensor does not contain {self.num_pathways} pathway"
        )
        outputs: List[torch.Tensor] = []
        for pathway in range(self.num_pathways):
            stem = getattr(self, f"pathway{pathway}_stem")
            outputs.append(stem(x[pathway]))
        return outputs


class ResNetBasicStem(nn.Module):
    """
    ResNe(X)t 3D stem module.
    Performs spatiotemporal Convolution, BN, and ReLU followed by MaxPool.
    """

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        kernel: Sequence[int],
        stride: Sequence[int],
        padding: Sequence[int],
        inplace_relu: bool = True,
        eps: float = 1e-5,
        bn_mmt: float = 0.1,
        norm_module=nn.BatchNorm3d,
    ):
        super(ResNetBasicStem, self).__init__()
        self.kernel = list(kernel)
        self.stride = list(stride)
        self.padding = list(padding)
        self.inplace_relu = inplace_relu
        self.eps = eps
        self.bn_mmt = bn_mmt
        self._construct_stem(dim_in, dim_out, norm_module)

    def _construct_stem(self, dim_in: int, dim_out: int, norm_module) -> None:
        self.conv = nn.Conv3d(
            dim_in,
            dim_out,
            self.kernel,
            stride=self.stride,
            padding=self.padding,
            bias=False,
        )
        self.bn = norm_module(num_features=dim_out, eps=self.eps, momentum=self.bn_mmt)
        self.relu = nn.ReLU(inplace=self.inplace_relu)
        self.pool_layer = nn.MaxPool3d(
            kernel_size=[1, 3, 3], stride=[1, 2, 2], padding=[0, 1, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.pool_layer(x)
