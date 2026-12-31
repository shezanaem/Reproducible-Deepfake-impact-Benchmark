#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Loss functions."""

from typing import Type

import torch.nn as nn

_LOSSES = {
    "cross_entropy": nn.CrossEntropyLoss,
    "bce": nn.BCELoss,
    "bce_logit": nn.BCEWithLogitsLoss,
}


def get_loss_func(loss_name: str) -> Type[nn.Module]:
    """
    Retrieve the loss class given `loss_name`.

    Args:
        loss_name (str): Name of the loss function ("cross_entropy", "bce", or "bce_logit").

    Returns:
        Type[nn.Module]: Uninstantiated PyTorch loss class.
    """
    key = loss_name.lower() if isinstance(loss_name, str) else loss_name
    if key not in _LOSSES:
        supported = ", ".join(sorted(_LOSSES.keys()))
        raise NotImplementedError(f"Loss '{loss_name}' is not supported. Supported losses: {supported}")
    return _LOSSES[key]
