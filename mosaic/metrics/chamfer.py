"""Chamfer Distance.

Two conventions appear in the completion literature and they differ by orders
of magnitude, which is the single most common source of "my numbers don't match
the paper" confusion:

* **CD-L1** - mean of *euclidean* nearest-neighbour distances, averaged over the
  two directions. PCN and PoinTr report this, multiplied by 1000.
* **CD-L2** - mean of *squared* euclidean distances, summed over directions.
  Used by older work (PF-Net, TopNet); typically multiplied by 1000 as well.

We implement both explicitly and always record which one produced a number, so
the thesis tables are comparable with published baselines. ``scale`` is applied
at report time by :mod:`mosaic.engine.evaluator`, never inside the loss.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

__all__ = [
    "chamfer_distance",
    "chamfer_distance_l1",
    "chamfer_distance_l2",
    "density_aware_chamfer",
    "nearest_neighbour_distance",
]

# Above this many points we tile the distance matrix instead of materialising
# it: 16k x 16k floats is 1 GB, which OOMs a 6 GB laptop GPU instantly.
_CHUNK_THRESHOLD = 4096


def nearest_neighbour_distance(
    source: torch.Tensor,
    target: torch.Tensor,
    chunk_size: Optional[int] = None,
    double_precision: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each point in ``source``, the squared distance to the nearest point
    in ``target`` plus that point's index.

    Shapes: ``source`` ``(B, N, 3)``, ``target`` ``(B, M, 3)``
    Returns ``((B, N), (B, N))``.

    ``double_precision`` matters more than it looks. For clouds above ~25
    points ``torch.cdist`` switches to a matmul expansion of
    ``|a|^2 - 2ab + |b|^2``, which catastrophically cancels when points nearly
    coincide: in fp32 two *identical* unit-sphere clouds come out at CD-L1
    ~8e-5 rather than 0. Published ShapeNet CD-L1 values are around 8e-3, so
    that noise floor is ~1% of the number we report - enough to muddy a
    small ablation difference. Evaluation therefore runs in fp64 (error drops
    below 1e-9); training keeps fp32 for speed, where the noise is irrelevant
    next to gradient noise.
    """
    if source.dim() != 3 or target.dim() != 3:
        raise ValueError(
            "nearest_neighbour_distance expects batched (B, N, 3) tensors, got "
            f"{tuple(source.shape)} and {tuple(target.shape)}"
        )
    if source.shape[0] != target.shape[0]:
        raise ValueError(
            f"Batch size mismatch: {source.shape[0]} vs {target.shape[0]}"
        )

    n_points = source.shape[1]
    if chunk_size is None:
        chunk_size = (
            n_points
            if n_points <= _CHUNK_THRESHOLD and target.shape[1] <= _CHUNK_THRESHOLD
            else _CHUNK_THRESHOLD
        )

    out_dtype = source.dtype
    if double_precision:
        source, target = source.double(), target.double()

    dists, idxs = [], []
    for start in range(0, n_points, chunk_size):
        block = source[:, start : start + chunk_size]
        # clamp_min(0): the matmul expansion can return small negatives for
        # coincident points, and sqrt of a negative is NaN downstream.
        sq = torch.cdist(block, target, p=2).pow(2).clamp_min(0)
        best = sq.min(dim=-1)
        dists.append(best.values)
        idxs.append(best.indices)

    distances = torch.cat(dists, dim=1)
    if double_precision:
        distances = distances.to(out_dtype)
    return distances, torch.cat(idxs, dim=1)


def chamfer_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    norm: str = "l1",
    reduction: str = "mean",
    chunk_size: Optional[int] = None,
    return_directional: bool = False,
    double_precision: bool = False,
):
    """Symmetric Chamfer Distance between two point clouds.

    Parameters
    ----------
    pred, target:
        ``(B, N, 3)`` and ``(B, M, 3)``. Unbatched ``(N, 3)`` inputs are
        promoted automatically.
    norm:
        ``'l1'`` -> mean euclidean distance, averaged over the two directions
        (PCN / PoinTr convention). ``'l2'`` -> mean squared euclidean distance,
        summed over directions (PF-Net convention).
    reduction:
        ``'mean'`` / ``'sum'`` over the batch, or ``'none'`` for per-sample
        values (needed for per-category result tables).
    return_directional:
        Also return ``(pred->target, target->pred)``. The asymmetry is
        diagnostic: a high pred->target term means hallucinated points, a high
        target->pred term means missing geometry.
    double_precision:
        Compute distances in fp64. Off for training, on for reporting - see
        :func:`nearest_neighbour_distance` for why this is not cosmetic.
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    if target.dim() == 2:
        target = target.unsqueeze(0)

    sq_pred_to_target, _ = nearest_neighbour_distance(
        pred, target, chunk_size, double_precision
    )
    sq_target_to_pred, _ = nearest_neighbour_distance(
        target, pred, chunk_size, double_precision
    )

    if norm == "l1":
        # sqrt has infinite gradient at 0, and coincident points do occur, so
        # clamp first. The clamp sets the metric's own noise floor at sqrt(eps),
        # hence the precision-aware value: 1e-6 under fp32 (0.01% of a typical
        # CD-L1, irrelevant next to gradient noise) and 1e-12 under the fp64
        # reporting path, where no gradient is taken and the floor must not be
        # visible in a published number.
        eps = 1e-24 if double_precision else 1e-12
        d1 = sq_pred_to_target.clamp_min(eps).sqrt().mean(dim=1)
        d2 = sq_target_to_pred.clamp_min(eps).sqrt().mean(dim=1)
        per_sample = (d1 + d2) / 2.0
    elif norm == "l2":
        d1 = sq_pred_to_target.mean(dim=1)
        d2 = sq_target_to_pred.mean(dim=1)
        per_sample = d1 + d2
    else:
        raise ValueError(f"norm must be 'l1' or 'l2', got {norm!r}")

    result = _reduce(per_sample, reduction)
    if return_directional:
        return result, _reduce(d1, reduction), _reduce(d2, reduction)
    return result


def chamfer_distance_l1(pred: torch.Tensor, target: torch.Tensor, **kwargs):
    """CD-L1 (PCN / PoinTr convention)."""
    return chamfer_distance(pred, target, norm="l1", **kwargs)


def chamfer_distance_l2(pred: torch.Tensor, target: torch.Tensor, **kwargs):
    """CD-L2 (PF-Net / TopNet convention)."""
    return chamfer_distance(pred, target, norm="l2", **kwargs)


def density_aware_chamfer(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 1000.0,
    n_lambda: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Density-aware Chamfer Distance (Wu et al., NeurIPS 2021), simplified.

    Vanilla CD is blind to a failure mode we see constantly on fragmented
    artifacts: the decoder dumps a dense blob over the surviving fragment and
    leaves the missing region sparse, yet CD barely moves. DACD down-weights
    matches to already-heavily-matched target points, so that blob is penalised.

    Included as a *diagnostic* metric for the thesis, not as the headline
    number - published baselines do not report it.
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    if target.dim() == 2:
        target = target.unsqueeze(0)

    batch, n_pred, _ = pred.shape
    n_target = target.shape[1]

    sq_pt, idx_pt = nearest_neighbour_distance(pred, target)
    sq_tp, idx_tp = nearest_neighbour_distance(target, pred)

    # How many pred points claim each target point as their nearest neighbour.
    counts_t = torch.zeros(batch, n_target, device=pred.device, dtype=pred.dtype)
    counts_t.scatter_add_(1, idx_pt, torch.ones_like(sq_pt))
    counts_p = torch.zeros(batch, n_pred, device=pred.device, dtype=pred.dtype)
    counts_p.scatter_add_(1, idx_tp, torch.ones_like(sq_tp))

    weight_pt = torch.gather(counts_t, 1, idx_pt).clamp_min(1.0).pow(-n_lambda)
    weight_tp = torch.gather(counts_p, 1, idx_tp).clamp_min(1.0).pow(-n_lambda)

    term_pt = (1.0 - torch.exp(-alpha * sq_pt) * weight_pt).mean(dim=1)
    term_tp = (1.0 - torch.exp(-alpha * sq_tp) * weight_tp).mean(dim=1)
    return _reduce((term_pt + term_tp) / 2.0, reduction)


def _reduce(values: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
