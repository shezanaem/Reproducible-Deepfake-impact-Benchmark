#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""bn helper."""

import itertools
import torch


@torch.no_grad()
def compute_and_update_bn_stats(model, data_loader, num_batches=200):
    """
    Compute and update BatchNorm running mean and running variance across
    `num_batches` batches without updating model weights.
    """
    bn_layers = [
        m
        for m in model.modules()
        if isinstance(
            m,
            (
                torch.nn.BatchNorm1d,
                torch.nn.BatchNorm2d,
                torch.nn.BatchNorm3d,
            ),
        )
        and m.track_running_stats
    ]

    if not bn_layers:
        return

    was_training = model.training
    model.train()

    momentum_actual = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.momentum = 1.0

    running_mean = [torch.zeros_like(bn.running_mean) for bn in bn_layers]
    running_square_mean = [torch.zeros_like(bn.running_var) for bn in bn_layers]

    # Infer target device from model parameters if available.
    model_device = next(model.parameters(), torch.empty(0)).device
    use_cuda = model_device.type == "cuda"

    seen_batches = 0
    for batch in itertools.islice(data_loader, num_batches):
        if isinstance(batch, (list, tuple)):
            inputs = batch[0]
        else:
            inputs = batch

        if isinstance(inputs, (list, tuple)):
            moved = []
            for item in inputs:
                t = item.float()
                if use_cuda:
                    t = t.cuda(device=model_device, non_blocking=True)
                moved.append(t)
            inputs = moved
        else:
            inputs = inputs.float()
            if use_cuda:
                inputs = inputs.cuda(device=model_device, non_blocking=True)

        model(inputs)
        seen_batches += 1

        for i, bn in enumerate(bn_layers):
            running_mean[i] += (bn.running_mean - running_mean[i]) / seen_batches
            cur_square_mean = bn.running_var + bn.running_mean ** 2
            running_square_mean[i] += (
                cur_square_mean - running_square_mean[i]
            ) / seen_batches

    if seen_batches > 0:
        for i, bn in enumerate(bn_layers):
            bn.running_mean.copy_(running_mean[i])
            bn.running_var.copy_(torch.clamp(running_square_mean[i] - bn.running_mean ** 2, min=0.0))

    for i, bn in enumerate(bn_layers):
        bn.momentum = momentum_actual[i]

    if not was_training:
        model.eval()
