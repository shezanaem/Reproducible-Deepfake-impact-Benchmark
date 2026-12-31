#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Functions for benchmarks."""

import os
import pprint

from fvcore.common.timer import Timer
import numpy as np
import torch
import tqdm

from slowfast.datasets import loader
from slowfast.utils.env import setup_environment
import slowfast.utils.logging as logging
import slowfast.utils.misc as misc

logger = logging.get_logger(__name__)


def benchmark_data_loading(cfg):
    """
    Benchmark the speed of data loading in PySlowFast.

    Args:
        cfg (CfgNode): Configs. Details can be found in
            slowfast/config/defaults.py.
    """
    setup_environment()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)

    logging.setup_logging(cfg.OUTPUT_DIR)

    logger.info("Benchmark data loading with config:")
    logger.info(pprint.pformat(cfg))

    timer = Timer()
    dataloader = loader.construct_loader(cfg, "train")
    logger.info("Initialize loader using %.2f seconds.", timer.seconds())

    batch_size = cfg.TRAIN.BATCH_SIZE * cfg.NUM_SHARDS
    log_period = max(1, cfg.BENCHMARK.LOG_PERIOD)
    epoch_times = []

    for cur_epoch in range(cfg.BENCHMARK.NUM_EPOCHS):
        timer = Timer()
        timer_epoch = Timer()
        iter_times = []
        if cfg.BENCHMARK.SHUFFLE:
            loader.shuffle_dataset(dataloader, cur_epoch)

        for cur_iter, _ in enumerate(tqdm.tqdm(dataloader)):
            if cur_iter > 0 and cur_iter % log_period == 0:
                iter_times.append(timer.seconds())
                ram_usage, ram_total = misc.cpu_mem_usage()
                logger.info(
                    "Epoch %d: %d iters (%d videos) in %.2f seconds. "
                    "RAM Usage: %.2f/%.2f GB.",
                    cur_epoch,
                    log_period,
                    log_period * batch_size,
                    iter_times[-1],
                    ram_usage,
                    ram_total,
                )
                timer.reset()

        epoch_times.append(timer_epoch.seconds())
        ram_usage, ram_total = misc.cpu_mem_usage()
        logger.info(
            "Epoch %d: in total %d iters (%d videos) in %.2f seconds. "
            "RAM Usage: %.2f/%.2f GB.",
            cur_epoch,
            len(dataloader),
            len(dataloader) * batch_size,
            epoch_times[-1],
            ram_usage,
            ram_total,
        )

        if iter_times:
            logger.info(
                "Epoch %d: on average every %d iters (%d videos) take %.2f/%.2f "
                "(avg/std) seconds.",
                cur_epoch,
                log_period,
                log_period * batch_size,
                float(np.mean(iter_times)),
                float(np.std(iter_times)),
            )

    if epoch_times:
        logger.info(
            "On average every epoch (%d videos) takes %.2f/%.2f "
            "(avg/std) seconds.",
            len(dataloader) * batch_size,
            float(np.mean(epoch_times)),
            float(np.std(epoch_times)),
        )
