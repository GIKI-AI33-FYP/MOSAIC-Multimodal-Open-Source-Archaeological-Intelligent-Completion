"""Checkpoint saving and loading.

Every checkpoint embeds the config that produced it. Six months into the
project nobody will remember whether ``best.pt`` was the concat or the
cross-attention run, and a checkpoint that cannot be traced to a config is
worthless for a thesis table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
import torch.nn as nn

from mosaic.utils.logging import get_logger

logger = get_logger("engine.checkpoint")

__all__ = ["save_checkpoint", "load_checkpoint", "load_model_weights"]


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epoch: int = 0,
    global_step: int = 0,
    best_metric: Optional[float] = None,
    config: Optional[Mapping] = None,
    extra: Optional[Mapping] = None,
) -> Path:
    """Write a checkpoint, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model": model.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric": best_metric,
        "config": _plain(config) if config is not None else None,
        "mosaic_version": _version(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra:
        payload["extra"] = dict(extra)

    # Write to a temp file then rename: a crash mid-write otherwise leaves a
    # truncated best.pt and the run's best model is gone.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(
    path: Union[str, Path],
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a checkpoint, optionally restoring model/optimizer/scheduler state."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    # weights_only=False: our payloads contain the config dict, not just
    # tensors. Only load checkpoints you or your team produced.
    payload = torch.load(path, map_location=map_location, weights_only=False)

    if model is not None:
        missing, unexpected = model.load_state_dict(payload["model"], strict=strict)
        if missing or unexpected:
            logger.warning(
                "Loaded %s with %d missing and %d unexpected keys. "
                "Missing (first 5): %s | Unexpected (first 5): %s",
                path.name,
                len(missing),
                len(unexpected),
                list(missing)[:5],
                list(unexpected)[:5],
            )
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])

    logger.info(
        "Loaded checkpoint %s (epoch %s, best_metric %s)",
        path.name,
        payload.get("epoch"),
        payload.get("best_metric"),
    )
    return payload


def load_model_weights(
    model: nn.Module,
    path: Union[str, Path],
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load only the model weights (for evaluation and the demo)."""
    load_checkpoint(path, model=model, map_location=map_location, strict=strict)
    return model


def _plain(obj: Any) -> Any:
    """Recursively convert Config objects to plain dicts for pickling."""
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _version() -> str:
    from mosaic import __version__

    return __version__
