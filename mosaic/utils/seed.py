"""Reproducibility helpers.

Every number in the thesis has to be reproducible, so seeding is centralised
here and called from every entry point.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch

__all__ = ["seed_everything", "worker_init_fn", "make_rng"]


def seed_everything(seed: int = 42, deterministic: bool = False) -> int:
    """Seed python, numpy and torch RNGs.

    Parameters
    ----------
    seed:
        The seed value.
    deterministic:
        If True, ask cuDNN for deterministic kernels and disable benchmarking.
        Costs throughput; use it for the final runs that go in the thesis, not
        for exploratory sweeps.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # CUBLAS workspace config is required for deterministic matmuls on CUDA
        # >= 10.2; setting it unconditionally is harmless on CPU.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.backends.cudnn.benchmark = True
    return seed


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker seeding.

    Without this, every worker inherits the same numpy RNG state and the
    on-the-fly fragmentation produces duplicated fragments across workers.
    """
    base_seed = torch.initial_seed() % (2**31 - 1)
    seed = (base_seed + worker_id) % (2**31 - 1)
    np.random.seed(seed)
    random.seed(seed)


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    """Create a numpy Generator; ``None`` means non-deterministic."""
    return np.random.default_rng(seed)
