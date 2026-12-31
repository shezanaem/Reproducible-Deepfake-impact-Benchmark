#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Caffe2 to PyTorch checkpoint name converting utility."""

import re
from typing import Callable, List, Tuple


def get_name_convert_func() -> Callable[[str], str]:
    """
    Get a converter function mapping Caffe2 parameter names to PyTorch
    SlowFast/ResNet parameter names.
    """
    pairs: List[Tuple[str, str]] = [
        # ------------------------------------------------------------
        # Non-local blocks
        (
            r"^nonlocal_conv([0-9]+)_([0-9]+)_(.*)",
            r"s\1.pathway0_nonlocal\2_\3",
        ),
        (r"^(.*)_nonlocal([0-9]+)_(theta)(.*)", r"\1_nonlocal\2.conv_\3\4"),
        (r"^(.*)_nonlocal([0-9]+)_(g)(.*)", r"\1_nonlocal\2.conv_\3\4"),
        (r"^(.*)_nonlocal([0-9]+)_(phi)(.*)", r"\1_nonlocal\2.conv_\3\4"),
        (r"^(.*)_nonlocal([0-9]+)_(out)(.*)", r"\1_nonlocal\2.conv_\3\4"),
        (r"^(.*)_nonlocal([0-9]+)_(bn)_(.*)", r"\1_nonlocal\2.\3.\4"),
        # ------------------------------------------------------------
        # Fast-to-Slow lateral fusion subsampling
        (r"^t_pool1_subsample_bn_(.*)", r"s1_fuse.bn.\1"),
        (r"^t_pool1_subsample_(.*)", r"s1_fuse.conv_f2s.\1"),
        (
            r"^t_res([0-9]+)_([0-9]+)_branch2c_bn_subsample_bn_(.*)",
            r"s\1_fuse.bn.\3",
        ),
        (
            r"^t_res([0-9]+)_([0-9]+)_branch2c_bn_subsample_(.*)",
            r"s\1_fuse.conv_f2s.\3",
        ),
        # ------------------------------------------------------------
        # Pathway 0 (Slow / single-pathway) residual and stem layers
        (
            r"^res([0-9]+)_([0-9]+)_branch([0-9]+)([a-z])_(.*)",
            r"s\1.pathway0_res\2.branch\3.\4_\5",
        ),
        (r"^res_conv1_bn_(.*)", r"s1.pathway0_stem.bn.\1"),
        (r"^conv1_(.*)", r"s1.pathway0_stem.conv.\1"),
        (
            r"^res([0-9]+)_([0-9]+)_branch([0-9]+)_(.*)",
            r"s\1.pathway0_res\2.branch\3_\4",
        ),
        (r"^res_conv1_(.*)", r"s1.pathway0_stem.conv.\1"),
        # ------------------------------------------------------------
        # Pathway 1 (Fast) residual and stem layers
        (
            r"^t_res([0-9]+)_([0-9]+)_branch([0-9]+)([a-z])_(.*)",
            r"s\1.pathway1_res\2.branch\3.\4_\5",
        ),
        (r"^t_res_conv1_bn_(.*)", r"s1.pathway1_stem.bn.\1"),
        (r"^t_conv1_(.*)", r"s1.pathway1_stem.conv.\1"),
        (
            r"^t_res([0-9]+)_([0-9]+)_branch([0-9]+)_(.*)",
            r"s\1.pathway1_res\2.branch\3_\4",
        ),
        (r"^t_res_conv1_(.*)", r"s1.pathway1_stem.conv.\1"),
        # ------------------------------------------------------------
        # Classification head and BN/weight suffixes
        (r"pred_(.*)", r"head.projection.\1"),
        (r"(.*)bn\.b\Z", r"\1bn.bias"),
        (r"(.*)bn\.s\Z", r"\1bn.weight"),
        (r"(.*)bn\.rm\Z", r"\1bn.running_mean"),
        (r"(.*)bn\.riv\Z", r"\1bn.running_var"),
        (r"(.*)[\._]b\Z", r"\1.bias"),
        (r"(.*)[\._]w\Z", r"\1.weight"),
    ]

    compiled_pairs = [(re.compile(src), dst) for src, dst in pairs]

    def convert_caffe2_name_to_pytorch(caffe2_layer_name: str) -> str:
        name = caffe2_layer_name
        for pattern, dest in compiled_pairs:
            name = pattern.sub(dest, name)
        return name

    return convert_caffe2_name_to_pytorch
