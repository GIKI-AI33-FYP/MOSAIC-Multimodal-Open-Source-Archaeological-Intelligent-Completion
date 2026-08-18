"""PyTorch Dataset over the (partial, complete) point cloud pairs produced
by data/preprocessing/fragment_generator.py.

Each sample file is a .npz with 'partial' (N,3), 'complete' (N,3), and a
JSON-encoded 'meta' string (fragment bookkeeping, useful for debugging but
not needed at train time).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class FragmentPairDataset(Dataset):
    """Loads every .npz in `root_dir` (non-recursive) as one sample.

    Returns dict with:
        partial  : FloatTensor (N, 3)
        complete : FloatTensor (N, 3)
        meta     : dict (fragment bookkeeping)
        name     : str (filename stem, useful for logging/debugging)
    """

    def __init__(self, root_dir: str, split: Optional[str] = None, train_fraction: float = 0.8, seed: int = 0):
        self.root_dir = root_dir
        self.files = sorted(glob.glob(os.path.join(root_dir, "*.npz")))
        if not self.files:
            raise FileNotFoundError(
                f"No .npz files found in {root_dir}. "
                "Run data/preprocessing/fragment_generator.py first."
            )

        if split is not None:
            rng = np.random.default_rng(seed)
            order = rng.permutation(len(self.files))
            cut = max(1, int(len(self.files) * train_fraction))
            if len(self.files) > 1:
                idx = order[:cut] if split == "train" else order[cut:]
                if len(idx) == 0:
                    # too few files to hold out a non-empty split -- fall back
                    # to using everything for both, since this only happens
                    # on tiny smoke-test datasets, not real training runs.
                    idx = order
            else:
                idx = order
            self.files = [self.files[i] for i in idx]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        data = np.load(path, allow_pickle=False)
        partial = torch.from_numpy(data["partial"].astype(np.float32))
        complete = torch.from_numpy(data["complete"].astype(np.float32))
        meta = json.loads(str(data["meta"]))
        return {
            "partial": partial,
            "complete": complete,
            "meta": meta,
            "name": os.path.splitext(os.path.basename(path))[0],
        }
