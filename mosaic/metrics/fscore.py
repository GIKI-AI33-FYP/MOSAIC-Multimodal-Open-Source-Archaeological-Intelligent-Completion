"""F-Score@tau for point cloud completion.

Introduced by Tatarchenko et al. (CVPR 2019, "What Do Single-view 3D
Reconstruction Networks Learn?"), who showed CD alone rewards blurry
mean-shape predictions. F-Score is the more interpretable number for a thesis:

* **precision** = fraction of predicted points within tau of the ground truth
  -> how much of what we generated is real (low precision = hallucination).
* **recall** = fraction of ground-truth points within tau of a prediction
  -> how much of the artifact we actually recovered (low recall = still missing).

For archaeological reconstruction the precision term matters more than usual:
inventing surface that was never excavated is a worse failure than leaving a
gap, and reporting both terms separately makes that explicit.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch

from mosaic.metrics.chamfer import nearest_neighbour_distance

__all__ = ["f_score", "precision_recall", "f_score_multi_threshold"]


def precision_recall(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.01,
    relative_to_diagonal: bool = False,
    double_precision: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sample ``(precision, recall)`` at distance ``threshold``.

    ``double_precision`` is not optional at tight thresholds: fp32 ``cdist``
    has a ~1e-4 noise floor on coincident points (see
    :func:`mosaic.metrics.chamfer.nearest_neighbour_distance`), so a
    threshold of 1e-4 would score a perfect prediction at ~0.9 precision.

    ``relative_to_diagonal=True`` scales the threshold by the ground truth's
    bounding-box diagonal, making the metric scale-invariant. Use it when
    evaluating on real artifacts in metric units; leave it off for
    unit-sphere-normalised benchmark data so numbers stay comparable with
    published ShapeNet results (which use a fixed tau).
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    if target.dim() == 2:
        target = target.unsqueeze(0)

    sq_pt, _ = nearest_neighbour_distance(
        pred, target, double_precision=double_precision
    )
    sq_tp, _ = nearest_neighbour_distance(
        target, pred, double_precision=double_precision
    )
    dist_pt = sq_pt.clamp_min(0).sqrt()
    dist_tp = sq_tp.clamp_min(0).sqrt()

    if relative_to_diagonal:
        extent = target.max(dim=1).values - target.min(dim=1).values
        tau = (extent.norm(dim=-1) * threshold).unsqueeze(1)
    else:
        tau = torch.as_tensor(threshold, device=pred.device, dtype=dist_pt.dtype)

    precision = (dist_pt < tau).to(dist_pt.dtype).mean(dim=1)
    recall = (dist_tp < tau).to(dist_tp.dtype).mean(dim=1)
    return precision, recall


def f_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.01,
    reduction: str = "mean",
    relative_to_diagonal: bool = False,
    return_components: bool = False,
    double_precision: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Harmonic mean of precision and recall at ``threshold``.

    Returns a scalar (or per-sample tensor when ``reduction='none'``), or a dict
    of ``{f_score, precision, recall}`` when ``return_components`` is set.
    """
    precision, recall = precision_recall(
        pred,
        target,
        threshold,
        relative_to_diagonal=relative_to_diagonal,
        double_precision=double_precision,
    )
    denom = precision + recall
    # Both zero means nothing matched at all -> F is 0, not NaN.
    fscore = torch.where(
        denom > 0, 2.0 * precision * recall / denom.clamp_min(1e-12), torch.zeros_like(denom)
    )

    if return_components:
        return {
            "f_score": _reduce(fscore, reduction),
            "precision": _reduce(precision, reduction),
            "recall": _reduce(recall, reduction),
        }
    return _reduce(fscore, reduction)


def f_score_multi_threshold(
    pred: torch.Tensor,
    target: torch.Tensor,
    thresholds: Optional[Tuple[float, ...]] = None,
    relative_to_diagonal: bool = False,
) -> Dict[str, float]:
    """F-Score at several tolerances at once.

    A single tau hides whether a model is uniformly a bit off or mostly right
    with a few gross outliers; the curve across tau separates the two. Cheap to
    compute since it reuses one distance pass per threshold.
    """
    thresholds = thresholds or (0.001, 0.005, 0.01, 0.02)
    out: Dict[str, float] = {}
    for tau in thresholds:
        value = f_score(
            pred, target, threshold=tau, relative_to_diagonal=relative_to_diagonal
        )
        out[f"f_score@{tau:g}"] = float(value)
    return out


def _reduce(values: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
