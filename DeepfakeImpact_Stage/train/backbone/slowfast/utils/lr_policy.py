#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Learning rate policy."""

import math


def get_lr_at_epoch(cfg, cur_epoch):
    """
    Retrieve the learning rate for `cur_epoch` with optional linear warm-up.
    """
    lr = get_lr_func(cfg.SOLVER.LR_POLICY)(cfg, cur_epoch)
    if cfg.SOLVER.WARMUP_EPOCHS > 0 and cur_epoch < cfg.SOLVER.WARMUP_EPOCHS:
        lr_start = cfg.SOLVER.WARMUP_START_LR
        lr_end = get_lr_func(cfg.SOLVER.LR_POLICY)(cfg, cfg.SOLVER.WARMUP_EPOCHS)
        alpha = (lr_end - lr_start) / cfg.SOLVER.WARMUP_EPOCHS
        lr = cur_epoch * alpha + lr_start
    return lr


def get_lr_at_iter(cfg, cur_iter):
    """Retrieve the learning rate at `cur_iter` using polynomial decay after `start_step`."""
    start_step = cfg.SOLVER.TOTAL_STEP - cfg.SOLVER.LR_STEP
    duration_step = max(1, cfg.SOLVER.LR_STEP)
    base_lr = float(cfg.SOLVER.BASE_LR)
    if cur_iter <= start_step:
        return base_lr
    this_step = cur_iter - start_step
    return base_lr * ((this_step / duration_step) ** 2.0)


def lr_func_cosine(cfg, cur_epoch):
    """Half-cosine decay learning rate schedule."""
    max_epoch = max(1, cfg.SOLVER.MAX_EPOCH)
    return (
        cfg.SOLVER.BASE_LR
        * (math.cos(math.pi * cur_epoch / max_epoch) + 1.0)
        * 0.5
    )


def lr_func_steps_with_relative_lrs(cfg, cur_epoch):
    """Step-wise learning rate schedule using relative multipliers in `cfg.SOLVER.LRS`."""
    ind = get_step_index(cfg, cur_epoch)
    return cfg.SOLVER.LRS[ind] * cfg.SOLVER.BASE_LR


def get_step_index(cfg, cur_epoch):
    """Retrieve the step multiplier index for `cur_epoch`."""
    steps = list(cfg.SOLVER.STEPS) + [cfg.SOLVER.MAX_EPOCH]
    ind = 0
    for idx, step in enumerate(steps):
        ind = idx
        if cur_epoch < step:
            break
    return max(0, ind - 1)


def get_lr_func(lr_policy):
    """Return the learning rate helper function matching `lr_policy`."""
    policy_name = f"lr_func_{lr_policy}"
    func = globals().get(policy_name)
    if not callable(func):
        raise NotImplementedError(f"Unknown LR policy: {lr_policy}")
    return func
