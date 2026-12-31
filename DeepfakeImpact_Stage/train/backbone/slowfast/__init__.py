#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""
SlowFast backbone package for I3D and other video models.

This package provides the SlowFast/I3D video model builder and utilities.
"""

import os
import sys

current_file_path = os.path.abspath(__file__)
slowfast_pkg_dir = os.path.dirname(current_file_path)

if slowfast_pkg_dir not in sys.path:
    sys.path.insert(0, slowfast_pkg_dir)

from .config.defaults import get_cfg
from .models.video_model_builder import ResNet, SlowFast

__all__ = ["ResNet", "SlowFast", "get_cfg"]
