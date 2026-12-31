#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Optimizer."""

import torch

import slowfast.utils.lr_policy as lr_policy


def construct_optimizer(model, cfg):
    """
    Construct an SGD or Adam optimizer with separate weight decay for
    BatchNorm vs. non-BatchNorm parameters.
    """
    bn_params = []
    non_bn_parameters = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bn" in name:
            bn_params.append(p)
        else:
            non_bn_parameters.append(p)

    trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
    assert trainable_count == len(non_bn_parameters) + len(bn_params), (
        f"Trainable parameter size does not match: {len(non_bn_parameters)} + "
        f"{len(bn_params)} != {trainable_count}"
    )

    optim_params = []
    if bn_params:
        optim_params.append({"params": bn_params, "weight_decay": cfg.BN.WEIGHT_DECAY})
    if non_bn_parameters:
        optim_params.append(
            {"params": non_bn_parameters, "weight_decay": cfg.SOLVER.WEIGHT_DECAY}
        )

    method = cfg.SOLVER.OPTIMIZING_METHOD.lower()
    if method == "sgd":
        return torch.optim.SGD(
            optim_params,
            lr=cfg.SOLVER.BASE_LR,
            momentum=cfg.SOLVER.MOMENTUM,
            weight_decay=cfg.SOLVER.WEIGHT_DECAY,
            dampening=cfg.SOLVER.DAMPENING,
            nesterov=cfg.SOLVER.NESTEROV,
        )
    elif method == "adam":
        return torch.optim.Adam(
            optim_params,
            lr=cfg.SOLVER.BASE_LR,
            betas=(0.9, 0.999),
            weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        )
    elif method == "adamw":
        return torch.optim.AdamW(
            optim_params,
            lr=cfg.SOLVER.BASE_LR,
            betas=(0.9, 0.999),
            weight_decay=cfg.SOLVER.WEIGHT_DECAY,
        )
    else:
        raise NotImplementedError(
            f"Does not support {cfg.SOLVER.OPTIMIZING_METHOD} optimizer"
        )


def get_epoch_lr(cur_epoch, cfg):
    """Retrieve the learning rate for `cur_epoch` under `cfg.SOLVER.LR_POLICY`."""
    return lr_policy.get_lr_at_epoch(cfg, cur_epoch)


def get_iter_lr(cur_iter, cfg):
    """Retrieve the learning rate for `cur_iter` under `cfg.SOLVER.LR_POLICY`."""
    return lr_policy.get_lr_at_iter(cfg, cur_iter)


def set_lr(optimizer, new_lr):
    """Set `new_lr` across all parameter groups in `optimizer`."""
    for param_group in optimizer.param_groups:
        param_group["lr"] = new_lr
