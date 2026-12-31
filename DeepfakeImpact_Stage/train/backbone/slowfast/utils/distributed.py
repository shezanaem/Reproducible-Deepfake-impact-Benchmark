#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Distributed helpers."""

import functools
import logging
import pickle

import torch
import torch.distributed as dist

_LOCAL_PROCESS_GROUP = None


def all_gather(tensors):
    """All-gather tensors across all distributed processes along dim 0."""
    if not dist.is_available() or not dist.is_initialized():
        return [torch.cat([t], dim=0) for t in tensors]

    world_size = dist.get_world_size()
    if world_size == 1:
        return [t.clone() for t in tensors]

    output_tensor = []
    for tensor in tensors:
        tensor_placeholder = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensor_placeholder, tensor, async_op=False)
        output_tensor.append(torch.cat(tensor_placeholder, dim=0))
    return output_tensor


def all_reduce(tensors, average=True):
    """All-reduce tensors across all distributed processes."""
    if not dist.is_available() or not dist.is_initialized():
        return tensors

    world_size = dist.get_world_size()
    if world_size == 1:
        return tensors

    for tensor in tensors:
        dist.all_reduce(tensor, async_op=False)
        if average:
            tensor.mul_(1.0 / world_size)
    return tensors


def init_process_group(
    local_rank,
    local_world_size,
    shard_id,
    num_shards,
    init_method,
    dist_backend="nccl",
):
    """Initialize the default distributed process group."""
    if dist_backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    proc_rank = local_rank + shard_id * local_world_size
    world_size = local_world_size * num_shards
    dist.init_process_group(
        backend=dist_backend,
        init_method=init_method,
        world_size=world_size,
        rank=proc_rank,
    )


def is_master_proc(num_gpus=8):
    """Determine if the current process is the master process."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() % max(1, num_gpus) == 0
    return True


def get_world_size():
    """Get the total world size across all ranks."""
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get the global rank of the current process."""
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


def synchronize():
    """Synchronize all processes when running distributed training."""
    if not dist.is_available() or not dist.is_initialized():
        return
    if dist.get_world_size() == 1:
        return
    dist.barrier()


@functools.lru_cache()
def _get_global_gloo_group():
    """Return a Gloo process group covering all ranks."""
    if dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl":
        return dist.new_group(backend="gloo")
    return dist.group.WORLD


def _serialize_to_tensor(data, group):
    """Serialize arbitrary picklable data into a 1D uint8 tensor."""
    backend = dist.get_backend(group)
    assert backend in ["gloo", "nccl"], f"Unsupported backend: {backend}"
    device = torch.device("cpu" if backend == "gloo" else "cuda")

    buffer = pickle.dumps(data)
    if len(buffer) > 1024 ** 3:
        log = logging.getLogger(__name__)
        log.warning(
            "Rank %d trying to all-gather %.2f GB of data on device %s",
            get_rank(),
            len(buffer) / (1024 ** 3),
            device,
        )
    storage = torch.ByteStorage.from_buffer(buffer)
    return torch.tensor(storage, dtype=torch.uint8, device=device)


def _pad_to_largest_tensor(tensor, group):
    """Pad 1D byte tensors across ranks to the maximum element count."""
    world_size = dist.get_world_size(group=group)
    assert world_size >= 1, "all_gather requires at least one rank in group."
    local_size = torch.tensor([tensor.numel()], dtype=torch.int64, device=tensor.device)
    size_list = [
        torch.zeros([1], dtype=torch.int64, device=tensor.device)
        for _ in range(world_size)
    ]
    dist.all_gather(size_list, local_size, group=group)
    sizes = [int(size.item()) for size in size_list]
    max_size = max(sizes)

    if tensor.numel() < max_size:
        padding = torch.zeros(
            (max_size - tensor.numel(),), dtype=torch.uint8, device=tensor.device
        )
        tensor = torch.cat((tensor, padding), dim=0)
    return sizes, tensor


def all_gather_unaligned(data, group=None):
    """All-gather arbitrary picklable objects across ranks."""
    if get_world_size() == 1:
        return [data]
    if group is None:
        group = _get_global_gloo_group()
    if dist.get_world_size(group) == 1:
        return [data]

    tensor = _serialize_to_tensor(data, group)
    size_list, padded = _pad_to_largest_tensor(tensor, group)
    max_size = max(size_list)

    tensor_list = [
        torch.empty((max_size,), dtype=torch.uint8, device=padded.device)
        for _ in size_list
    ]
    dist.all_gather(tensor_list, padded, group=group)

    data_list = []
    for size, item in zip(size_list, tensor_list):
        raw = item.cpu().numpy().tobytes()[:size]
        data_list.append(pickle.loads(raw))
    return data_list


def init_distributed_training(cfg):
    """Initialize local per-machine process groups for distributed training."""
    if cfg.NUM_GPUS <= 1 or not dist.is_available() or not dist.is_initialized():
        return
    num_gpus_per_machine = cfg.NUM_GPUS
    num_machines = dist.get_world_size() // num_gpus_per_machine
    for machine_idx in range(num_machines):
        ranks = list(
            range(
                machine_idx * num_gpus_per_machine,
                (machine_idx + 1) * num_gpus_per_machine,
            )
        )
        pg = dist.new_group(ranks)
        if machine_idx == cfg.SHARD_ID:
            global _LOCAL_PROCESS_GROUP
            _LOCAL_PROCESS_GROUP = pg


def get_local_size() -> int:
    """Return the number of processes in the local machine group."""
    if not dist.is_available() or not dist.is_initialized() or _LOCAL_PROCESS_GROUP is None:
        return 1
    return dist.get_world_size(group=_LOCAL_PROCESS_GROUP)


def get_local_rank() -> int:
    """Return the current rank within the local machine group."""
    if not dist.is_available() or not dist.is_initialized() or _LOCAL_PROCESS_GROUP is None:
        return 0
    return dist.get_rank(group=_LOCAL_PROCESS_GROUP)
