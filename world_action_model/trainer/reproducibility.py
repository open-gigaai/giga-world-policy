"""Rank/step RNG rules implemented locally on the GWP training path."""
import os
import random
import numpy as np
import torch

RANK_OFFSET = 1_000_000

def step_seed(seed, rank, step):
    return int(seed) + RANK_OFFSET * int(rank) + int(step)

def seed_process(seed, rank=0, deterministic=True):
    value = step_seed(seed, rank, 0)
    random.seed(value)
    np.random.seed(value % (2**32 - 1))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed_all(value)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def seed_update(seed, rank, completed_updates):
    value = step_seed(seed, rank, completed_updates)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    return value

def dataloader_generator(seed, rank):
    return torch.Generator().manual_seed(step_seed(seed, rank, 0))

def worker_init_fn(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None:
        value = info.seed % (2**32 - 1)
        random.seed(value)
        np.random.seed(value)
