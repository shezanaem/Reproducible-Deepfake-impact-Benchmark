#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Non-local helper."""

from typing import Optional, Sequence

import torch
import torch.nn as nn


class Nonlocal(nn.Module):
    """
    Non-local 3D block for capturing long-range spatial-temporal dependencies
    (https://arxiv.org/pdf/1711.07971.pdf).
    """

    def __init__(
        self,
        dim: int,
        dim_inner: int,
        pool_size: Optional[Sequence[int]] = None,
        instantiation: str = "softmax",
        zero_init_final_conv: bool = False,
        zero_init_final_norm: bool = True,
        norm_eps: float = 1e-5,
        norm_momentum: float = 0.1,
        norm_module=nn.BatchNorm3d,
    ):
        super(Nonlocal, self).__init__()
        self.dim = dim
        self.dim_inner = dim_inner
        self.pool_size = list(pool_size) if pool_size is not None else None
        self.instantiation = instantiation
        self.use_pool = (
            False
            if self.pool_size is None
            else any(size > 1 for size in self.pool_size)
        )
        self.norm_eps = norm_eps
        self.norm_momentum = norm_momentum
        self._construct_nonlocal(
            zero_init_final_conv, zero_init_final_norm, norm_module
        )

    def _construct_nonlocal(
        self, zero_init_final_conv: bool, zero_init_final_norm: bool, norm_module
    ) -> None:
        self.conv_theta = nn.Conv3d(
            self.dim, self.dim_inner, kernel_size=1, stride=1, padding=0
        )
        self.conv_phi = nn.Conv3d(
            self.dim, self.dim_inner, kernel_size=1, stride=1, padding=0
        )
        self.conv_g = nn.Conv3d(
            self.dim, self.dim_inner, kernel_size=1, stride=1, padding=0
        )

        self.conv_out = nn.Conv3d(
            self.dim_inner, self.dim, kernel_size=1, stride=1, padding=0
        )
        self.conv_out.zero_init = zero_init_final_conv

        self.bn = norm_module(
            num_features=self.dim,
            eps=self.norm_eps,
            momentum=self.norm_momentum,
        )
        self.bn.transform_final_bn = zero_init_final_norm

        if self.use_pool and self.pool_size is not None:
            self.pool = nn.MaxPool3d(
                kernel_size=self.pool_size,
                stride=self.pool_size,
                padding=[0, 0, 0],
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_identity = x
        n, _, t, h, w = x.size()

        theta = self.conv_theta(x).view(n, self.dim_inner, -1)

        x_pooled = self.pool(x) if self.use_pool else x
        phi = self.conv_phi(x_pooled).view(n, self.dim_inner, -1)
        g = self.conv_g(x_pooled).view(n, self.dim_inner, -1)

        # (N, C, P_q) x (N, C, P_k) -> (N, P_q, P_k)
        theta_phi = torch.einsum("nct,ncp->ntp", (theta, phi))

        if self.instantiation == "softmax":
            theta_phi = theta_phi * (self.dim_inner ** -0.5)
            theta_phi = nn.functional.softmax(theta_phi, dim=2)
        elif self.instantiation == "dot_product":
            spatial_temporal_dim = max(1, theta_phi.shape[2])
            theta_phi = theta_phi / spatial_temporal_dim
        else:
            raise NotImplementedError(f"Unknown norm type {self.instantiation}")

        # (N, P_q, P_k) x (N, C, P_k) -> (N, C, P_q)
        theta_phi_g = torch.einsum("ntg,ncg->nct", (theta_phi, g))
        theta_phi_g = theta_phi_g.view(n, self.dim_inner, t, h, w)

        p = self.bn(self.conv_out(theta_phi_g))
        return x_identity + p
