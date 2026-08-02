"""Dataset and DataLoader construction from config.

The config layout mirrors how the experiments are actually run: shared settings
live under ``data``, per-split overrides under ``data.train`` / ``data.val`` /
``data.test``. So switching the whole project from toy shapes to ShapeNet-55 is
one ``data.name`` edit, while the val split keeps its own deterministic
fragmenter without repeating twenty lines.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from torch.utils.data import DataLoader, Dataset

from mosaic.data.datasets import collate_completion  # noqa: F401 (registers datasets)
from mosaic.registry import DATASETS
from mosaic.utils.logging import get_logger
from mosaic.utils.seed import worker_init_fn

logger = get_logger("data.build")

__all__ = ["build_dataset", "build_dataloader", "split_config"]

# Keys consumed by the DataLoader, not by the Dataset constructor.
_LOADER_KEYS = {
    "batch_size",
    "num_workers",
    "shuffle",
    "pin_memory",
    "drop_last",
    "persistent_workers",
    "prefetch_factor",
}
# Per-split sub-blocks, not constructor kwargs.
_SPLIT_KEYS = {"train", "val", "test"}


def split_config(cfg: Mapping, split: str) -> Dict[str, Any]:
    """Flatten ``data`` + ``data.<split>`` into one kwargs dict."""
    merged: Dict[str, Any] = {
        k: v for k, v in cfg.items() if k not in _SPLIT_KEYS and not k.startswith("_")
    }
    override = cfg.get(split) or {}
    if not isinstance(override, Mapping):
        raise TypeError(f"data.{split} must be a mapping, got {type(override)!r}")
    merged.update({k: v for k, v in override.items()})
    merged["split"] = split
    return merged


def build_dataset(cfg: Mapping, split: str = "train") -> Dataset:
    """Instantiate the dataset for ``split`` from a ``data`` config block."""
    merged = split_config(cfg, split)
    name = merged.pop("name", merged.pop("type", None))
    if name is None:
        raise KeyError("data config needs a 'name' key (e.g. name: toy_shapes)")
    for key in _LOADER_KEYS:
        merged.pop(key, None)

    dataset = DATASETS.get(name)(**merged)
    logger.info("Built dataset '%s' [%s] with %d samples", name, split, len(dataset))
    return dataset


def build_dataloader(
    cfg: Mapping,
    split: str = "train",
    dataset: Optional[Dataset] = None,
    **overrides: Any,
) -> DataLoader:
    """Build a DataLoader with MOSAIC's collate and worker seeding.

    Shuffling and ``drop_last`` default to on for train and off elsewhere;
    ``drop_last`` on train avoids a final batch of size 1, which makes
    BatchNorm-containing baselines (PF-Net) crash mid-epoch.
    """
    merged = split_config(cfg, split)
    if dataset is None:
        dataset = build_dataset(cfg, split)

    is_train = split == "train"
    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(merged.get("batch_size", 8)),
        "num_workers": int(merged.get("num_workers", 0)),
        "shuffle": bool(merged.get("shuffle", is_train)),
        "pin_memory": bool(merged.get("pin_memory", False)),
        "drop_last": bool(merged.get("drop_last", is_train)),
    }
    loader_kwargs.update(overrides)

    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = bool(
            merged.get("persistent_workers", True)
        )
        loader_kwargs["prefetch_factor"] = int(merged.get("prefetch_factor", 2))
        loader_kwargs["worker_init_fn"] = worker_init_fn

    if loader_kwargs["drop_last"] and len(dataset) < loader_kwargs["batch_size"]:
        # Silently yielding zero batches is a miserable bug to chase down.
        logger.warning(
            "drop_last=True with %d samples < batch_size %d would produce an "
            "empty loader; disabling drop_last for split '%s'.",
            len(dataset),
            loader_kwargs["batch_size"],
            split,
        )
        loader_kwargs["drop_last"] = False

    return DataLoader(dataset, collate_fn=collate_completion, **loader_kwargs)
