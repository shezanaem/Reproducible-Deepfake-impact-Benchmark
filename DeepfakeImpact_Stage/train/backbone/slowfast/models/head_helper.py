#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""ResNe(X)t Head helper."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn


class ResNetBasicHead(nn.Module):
    """
    ResNe(X)t 3D head.
    Performs a fully-connected projection over pooled spatial-temporal features
    concatenated across one or more pathways.
    """

    def __init__(
        self,
        dim_in: Sequence[int],
        num_classes: int,
        pool_size: Sequence[Optional[Sequence[int]]],
        dropout_rate: float = 0.0,
        act_func: str = "softmax",
    ):
        super(ResNetBasicHead, self).__init__()
        assert len({len(pool_size), len(dim_in)}) == 1, (
            "pathway dimensions are not consistent."
        )
        self.num_pathways = len(pool_size)

        for pathway in range(self.num_pathways):
            if pool_size[pathway] is None:
                avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            else:
                avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.add_module(f"pathway{pathway}_avgpool", avg_pool)

        if dropout_rate > 0.0:
            self.dropout = nn.Dropout(dropout_rate)

        self.projection = nn.Linear(sum(dim_in), num_classes, bias=True)

        if act_func == "softmax":
            self.act = nn.Softmax(dim=-1)
        elif act_func == "sigmoid":
            self.act = nn.Sigmoid()
        elif act_func is None or act_func == "none":
            self.act = nn.Identity()
        else:
            raise NotImplementedError(
                f"{act_func} is not supported as an activation function."
            )

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        assert len(inputs) == self.num_pathways, (
            f"Input tensor does not contain {self.num_pathways} pathway"
        )
        pool_out = []
        for pathway in range(self.num_pathways):
            pool_layer = getattr(self, f"pathway{pathway}_avgpool")
            pool_out.append(pool_layer(inputs[pathway]))

        x = torch.cat(pool_out, dim=1)
        # (N, C, T, H, W) -> (N, T, H, W, C)
        x = x.permute(0, 2, 3, 4, 1)

        if hasattr(self, "dropout"):
            x = self.dropout(x)

        x = self.projection(x)
        x = self.act(x)
        return x.flatten(1)
