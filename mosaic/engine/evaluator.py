"""Evaluation: metric computation over a dataloader.

Reports CD-L1, CD-L2, F-Score at several tolerances, and optionally EMD, with a
per-category breakdown. Two conventions are applied here and nowhere else, so
they cannot drift between experiments:

* CD values are multiplied by 1000, matching PCN/PoinTr tables.
* Every reported number carries its convention in its key
  (``cd_l1_x1000``), because "CD = 8.4" is meaningless without it.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from mosaic.metrics.chamfer import chamfer_distance
from mosaic.metrics.emd import emd_sinkhorn
from mosaic.metrics.fscore import f_score
from mosaic.utils.logging import get_logger

logger = get_logger("engine.evaluator")

__all__ = ["Evaluator", "evaluate_model"]

CD_SCALE = 1000.0


class Evaluator:
    """Accumulates completion metrics across batches."""

    def __init__(
        self,
        thresholds: Sequence[float] = (0.005, 0.01, 0.02),
        compute_emd: bool = False,
        emd_eps: float = 0.01,
        emd_iters: int = 50,
        emd_max_points: int = 2048,
        per_category: bool = True,
        double_precision: bool = True,
    ) -> None:
        self.thresholds = tuple(thresholds)
        # fp64 by default here (and only here): reported numbers must not carry
        # cdist's fp32 noise floor, which is ~1% of a typical ShapeNet CD.
        # Training keeps fp32 - see metrics/chamfer.py.
        self.double_precision = bool(double_precision)
        # EMD is off by default: at 2048 points Sinkhorn costs roughly as much
        # as the forward pass itself. Turn it on for final test-set numbers.
        self.compute_emd = bool(compute_emd)
        self.emd_eps = float(emd_eps)
        self.emd_iters = int(emd_iters)
        self.emd_max_points = int(emd_max_points)
        self.per_category = bool(per_category)
        self.reset()

    def reset(self) -> None:
        self._sums: Dict[str, float] = defaultdict(float)
        self._counts: Dict[str, int] = defaultdict(int)
        self._cat_sums: Dict[str, Dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self._cat_counts: Dict[str, int] = defaultdict(int)

    @torch.no_grad()
    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        meta: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Accumulate one batch; returns that batch's per-sample values."""
        fp64 = self.double_precision
        per_sample: Dict[str, torch.Tensor] = {
            "cd_l1_x1000": chamfer_distance(
                pred, target, norm="l1", reduction="none", double_precision=fp64
            )
            * CD_SCALE,
            "cd_l2_x1000": chamfer_distance(
                pred, target, norm="l2", reduction="none", double_precision=fp64
            )
            * CD_SCALE,
        }
        for tau in self.thresholds:
            components = f_score(
                pred,
                target,
                threshold=tau,
                reduction="none",
                return_components=True,
                double_precision=fp64,
            )
            per_sample[f"f_score@{tau:g}"] = components["f_score"]
            per_sample[f"precision@{tau:g}"] = components["precision"]
            per_sample[f"recall@{tau:g}"] = components["recall"]

        if self.compute_emd:
            p, t = pred, target
            if p.shape[1] > self.emd_max_points:
                # Sinkhorn is O(N*M) per iteration; subsample rather than OOM.
                idx = torch.randperm(p.shape[1], device=p.device)[: self.emd_max_points]
                p = p[:, idx]
            if t.shape[1] > self.emd_max_points:
                idx = torch.randperm(t.shape[1], device=t.device)[: self.emd_max_points]
                t = t[:, idx]
            per_sample["emd_sinkhorn_x1000"] = (
                emd_sinkhorn(
                    p, t, eps=self.emd_eps, max_iter=self.emd_iters, reduction="none"
                )
                * CD_SCALE
            )

        batch_size = pred.shape[0]
        for key, values in per_sample.items():
            self._sums[key] += float(values.sum())
            self._counts[key] += batch_size

        if self.per_category and meta:
            for i, item in enumerate(meta):
                category = str(item.get("category", "unknown"))
                self._cat_counts[category] += 1
                for key, values in per_sample.items():
                    self._cat_sums[category][key] += float(values[i])

        return per_sample

    def compute(self) -> Dict[str, float]:
        """Aggregate to means. Category means land under ``per_category``."""
        results: Dict[str, Any] = {
            key: self._sums[key] / max(self._counts[key], 1) for key in self._sums
        }
        results["n_samples"] = float(max(self._counts.values(), default=0))

        if self.per_category and self._cat_counts:
            results["per_category"] = {
                category: {
                    key: value / max(self._cat_counts[category], 1)
                    for key, value in sums.items()
                }
                for category, sums in self._cat_sums.items()
            }
        return results


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: Iterable,
    device: Optional[torch.device] = None,
    evaluator: Optional[Evaluator] = None,
    max_batches: Optional[int] = None,
    use_images: bool = True,
    progress: bool = False,
) -> Dict[str, float]:
    """Run ``model`` over ``dataloader`` and return aggregated metrics."""
    device = device or next(model.parameters()).device
    evaluator = evaluator or Evaluator()
    evaluator.reset()

    was_training = model.training
    model.eval()

    iterator: Iterable = dataloader
    if progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(dataloader, desc="eval", leave=False)
        except ImportError:  # pragma: no cover - tqdm is a listed dep
            pass

    try:
        for i, batch in enumerate(iterator):
            if max_batches is not None and i >= max_batches:
                break
            partial = batch["partial"].to(device, non_blocking=True)
            complete = batch["complete"].to(device, non_blocking=True)
            images = batch.get("images")
            if images is not None and use_images:
                images = images.to(device, non_blocking=True)
            else:
                images = None

            outputs = model(partial, images=images)
            evaluator.update(outputs["fine"], complete, batch.get("meta"))
    finally:
        model.train(was_training)

    return evaluator.compute()
