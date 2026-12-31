#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Model construction functions."""

from typing import Optional

import torch
import torch.distributed as dist
from fvcore.common.registry import Registry

MODEL_REGISTRY = Registry("MODEL")
MODEL_REGISTRY.__doc__ = """
Registry for video model.

The registered object will be called with `obj(cfg)`.
The call should return a `torch.nn.Module` object.
"""


def build_model(cfg, gpu_id: Optional[int] = None) -> torch.nn.Module:
    """
    Build the video model from `cfg.MODEL.MODEL_NAME` and place it on the
    target device (GPU or CPU).
    """
    if cfg.NUM_GPUS > 0:
        assert torch.cuda.is_available(), (
            "CUDA is not available. Please set `cfg.NUM_GPUS = 0` for running on CPUs."
        )
        assert cfg.NUM_GPUS <= torch.cuda.device_count(), (
            f"Cannot use more GPU devices ({cfg.NUM_GPUS}) than available ({torch.cuda.device_count()})"
        )

    name = cfg.MODEL.MODEL_NAME
    model_builder = MODEL_REGISTRY.get(name)
    model = model_builder(cfg)

    cur_device: Optional[int] = None
    if cfg.NUM_GPUS > 0:
        cur_device = torch.cuda.current_device() if gpu_id is None else gpu_id
        model = model.cuda(device=cur_device)

    if cfg.NUM_GPUS > 1 and dist.is_available() and dist.is_initialized():
        assert cur_device is not None
        model = torch.nn.parallel.DistributedDataParallel(
            module=model,
            device_ids=[cur_device],
            output_device=cur_device,
            find_unused_parameters=True,
        )

    return model
