#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Logging."""

import builtins
import decimal
import functools
import json
import logging
import os
import sys

from fvcore.common.file_io import PathManager

import slowfast.utils.distributed as du

try:
    import simplejson as _json_mod  # type: ignore
except ImportError:
    _json_mod = json


def _suppress_print():
    """Suppresses printing from non-master processes."""

    def print_pass(*objects, sep=" ", end="\n", file=sys.stdout, flush=False):
        pass

    builtins.print = print_pass


@functools.lru_cache(maxsize=None)
def _cached_log_stream(filename):
    parent = os.path.dirname(os.path.abspath(filename))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return PathManager.open(filename, "a")


def setup_logging(output_dir=None):
    """
    Sets up logging for single- or multi-process execution. Enables handlers on
    the master process and suppresses non-master print output.
    """
    if du.is_master_proc():
        logging.root.handlers = []
    else:
        _suppress_print()

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.handlers = []

    plain_formatter = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(name)s: %(lineno)4d: %(message)s",
        datefmt="%m/%d %H:%M:%S",
    )

    if du.is_master_proc():
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(plain_formatter)
        logger.addHandler(ch)

    if output_dir is not None and du.is_master_proc(du.get_world_size()):
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, "stdout.log")
        fh = logging.StreamHandler(_cached_log_stream(filename))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(plain_formatter)
        logger.addHandler(fh)


def get_logger(name):
    """Retrieve the logger with `name`, or the root logger if `name` is None."""
    return logging.getLogger(name)


def log_json_stats(stats):
    """Log a dictionary of statistics as a formatted JSON string."""
    formatted = {
        k: decimal.Decimal(f"{v:.6f}") if isinstance(v, float) else v
        for k, v in stats.items()
    }
    if _json_mod is json:
        serializable = {
            k: float(v) if isinstance(v, decimal.Decimal) else v
            for k, v in formatted.items()
        }
        json_stats = json.dumps(serializable, sort_keys=True)
    else:
        json_stats = _json_mod.dumps(formatted, sort_keys=True, use_decimal=True)
    logger = get_logger(__name__)
    logger.info("json_stats: %s", json_stats)
