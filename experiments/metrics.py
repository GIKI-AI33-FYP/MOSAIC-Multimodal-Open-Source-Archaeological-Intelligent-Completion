"""Point cloud distance metrics: pure-PyTorch Chamfer Distance (works on
CPU or CUDA, no compiled extension needed -- deliberately NOT PoinTr's own
CUDA ChamferDistanceL1, so train.py's loss works in a CPU dry-run too) and
Earth Mover's Distance via the `pot` library (CPU, exact optimal
transport -- used for evaluation only, not as a training loss).
"""
from __future__ import annotations

import numpy as np
import ot
import torch


def chamfer_distance(pred: torch.Tensor, gt: torch.Tensor, norm: int = 1) -> torch.Tensor:
    """Chamfer Distance between two batched point clouds.

    Args:
        pred, gt: (B, N, 3) / (B, M, 3) -- N and M need not match.
        norm: 1 for CD-L1 (mean of Euclidean distances, PoinTr's convention),
              2 for CD-L2 (mean of squared Euclidean distances).

    Returns:
        Scalar tensor, averaged over the batch. Differentiable w.r.t. pred.
    """
    dist = torch.cdist(pred, gt, p=2)  # (B, N, M) Euclidean distances
    min_pred_to_gt = dist.min(dim=2).values  # (B, N)
    min_gt_to_pred = dist.min(dim=1).values  # (B, M)

    if norm == 2:
        min_pred_to_gt = min_pred_to_gt**2
        min_gt_to_pred = min_gt_to_pred**2
    elif norm != 1:
        raise ValueError(f"norm must be 1 or 2, got {norm}")

    per_sample = min_pred_to_gt.mean(dim=1) + min_gt_to_pred.mean(dim=1)
    return per_sample.mean()


def earth_movers_distance(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Exact EMD via `pot.emd2`, looped over the batch (POT operates on one
    point set pair at a time). CPU-only, non-differentiable -- evaluation
    metric only, not usable as a training loss on any meaningful N (O(N^3)
    exact solver).

    Args:
        pred, gt: (B, N, 3) / (B, M, 3), N and M need not match.

    Returns:
        Scalar tensor, averaged over the batch.
    """
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    values = []
    for b in range(pred_np.shape[0]):
        cost = ot.dist(pred_np[b], gt_np[b], metric="euclidean")
        a = np.full(pred_np.shape[1], 1.0 / pred_np.shape[1])
        w = np.full(gt_np.shape[1], 1.0 / gt_np.shape[1])
        values.append(ot.emd2(a, w, cost))
    return torch.tensor(float(np.mean(values)), dtype=torch.float32)


def f_score(pred: torch.Tensor, gt: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    """F-Score@threshold (fraction of points within `threshold` distance of
    the other set, harmonic mean of precision/recall). Not requested for
    Step 4 but cheap to have alongside CD/EMD since evaluate.py already
    computes the distance matrix; kept here for completeness.
    """
    dist = torch.cdist(pred, gt, p=2)
    precision = (dist.min(dim=2).values < threshold).float().mean(dim=1)
    recall = (dist.min(dim=1).values < threshold).float().mean(dim=1)
    denom = (precision + recall).clamp_min(1e-8)
    per_sample = 2 * precision * recall / denom
    return per_sample.mean()
