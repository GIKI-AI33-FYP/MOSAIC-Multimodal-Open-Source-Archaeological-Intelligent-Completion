"""Earth Mover's Distance.

Exact EMD between two 2048-point clouds is an assignment problem; the Hungarian
algorithm is O(n^3) and takes minutes per sample, which is why most completion
papers actually report an *approximation* (Fan et al.'s auction algorithm with a
fixed iteration budget) while calling it EMD.

We are explicit about which estimator produced a number:

* :func:`emd_sinkhorn` - entropy-regularised optimal transport, batched, fully
  differentiable, runs on GPU. Default for training and for large clouds.
* :func:`emd_exact` - Hungarian assignment via scipy. Exact, but capped at
  ``max_points`` by default because the cost grows cubically.

The thesis must state which was used and with what epsilon. Sinkhorn with
eps -> 0 converges to the exact value from above, so Sinkhorn numbers are a
slight *over*-estimate of true EMD.
"""

from __future__ import annotations

import warnings
from typing import Optional

import torch

__all__ = ["earth_mover_distance", "emd_sinkhorn", "emd_exact"]


def earth_mover_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    method: str = "sinkhorn",
    reduction: str = "mean",
    **kwargs,
) -> torch.Tensor:
    """Dispatch to an EMD estimator. ``method`` is ``'sinkhorn'`` or ``'exact'``."""
    if method == "sinkhorn":
        return emd_sinkhorn(pred, target, reduction=reduction, **kwargs)
    if method in ("exact", "hungarian"):
        return emd_exact(pred, target, reduction=reduction, **kwargs)
    raise ValueError(f"Unknown EMD method {method!r} (sinkhorn|exact)")


def emd_sinkhorn(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 0.01,
    max_iter: int = 100,
    tol: float = 1e-6,
    reduction: str = "mean",
    cost: str = "l2",
) -> torch.Tensor:
    """Entropy-regularised OT distance (log-domain Sinkhorn).

    Parameters
    ----------
    eps:
        Entropic regularisation strength, in the same units as the cost. With
        unit-sphere-normalised clouds, ``0.01`` is a reasonable default: small
        enough to stay close to true EMD, large enough to converge in ~100
        iterations without numerical trouble.
    cost:
        ``'l2'`` -> euclidean distance (comparable to CD-L1 units);
        ``'l2_squared'`` -> squared euclidean (the textbook W2 cost).

    Runs in the log domain throughout, so it is stable for small ``eps``
    where the naive kernel form underflows to zero.
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    if target.dim() == 2:
        target = target.unsqueeze(0)

    batch, n_pred, _ = pred.shape
    n_target = target.shape[1]

    cost_matrix = torch.cdist(pred, target, p=2)
    if cost == "l2_squared":
        cost_matrix = cost_matrix.pow(2)
    elif cost != "l2":
        raise ValueError(f"cost must be 'l2' or 'l2_squared', got {cost!r}")

    # Uniform marginals: every point carries equal mass.
    log_mu = torch.full(
        (batch, n_pred), -torch.log(torch.tensor(float(n_pred))), device=pred.device
    ).to(cost_matrix.dtype)
    log_nu = torch.full(
        (batch, n_target), -torch.log(torch.tensor(float(n_target))), device=pred.device
    ).to(cost_matrix.dtype)

    f = torch.zeros_like(log_mu)
    g = torch.zeros_like(log_nu)
    neg_c_eps = -cost_matrix / eps

    for _ in range(max_iter):
        f_prev = f
        # f_i = eps * (log mu_i - logsumexp_j[(-C_ij + g_j)/eps])
        f = eps * (
            log_mu - torch.logsumexp(neg_c_eps + (g / eps).unsqueeze(1), dim=2)
        )
        g = eps * (
            log_nu - torch.logsumexp(neg_c_eps + (f / eps).unsqueeze(2), dim=1)
        )
        if (f - f_prev).abs().max() < tol:
            break

    log_plan = neg_c_eps + (f / eps).unsqueeze(2) + (g / eps).unsqueeze(1)
    plan = log_plan.exp()
    # Report the raw transport cost <P, C>, not the regularised objective:
    # the entropy term is an optimisation device, not part of the metric.
    per_sample = (plan * cost_matrix).sum(dim=(1, 2))
    return _reduce(per_sample, reduction)


def emd_exact(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    max_points: Optional[int] = 1024,
    cost: str = "l2",
) -> torch.Tensor:
    """Exact EMD via Hungarian assignment (scipy), for equal-size clouds.

    Not differentiable and O(n^3); intended for final test-set numbers on
    subsampled clouds, or for validating that the Sinkhorn estimator is close.
    Raises if the clouds exceed ``max_points`` - pass ``max_points=None`` to
    override and accept the runtime.
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:  # pragma: no cover - scipy is a listed dep
        raise ImportError("emd_exact requires scipy: pip install scipy") from exc

    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
    if target.dim() == 2:
        target = target.unsqueeze(0)
    if pred.shape[1] != target.shape[1]:
        raise ValueError(
            "emd_exact requires equal point counts (it solves a balanced "
            f"assignment); got {pred.shape[1]} vs {target.shape[1]}."
        )
    if max_points is not None and pred.shape[1] > max_points:
        raise ValueError(
            f"emd_exact called with {pred.shape[1]} points > max_points="
            f"{max_points}. Hungarian assignment is O(n^3); subsample first or "
            "use method='sinkhorn'."
        )

    cost_matrices = torch.cdist(pred, target, p=2)
    if cost == "l2_squared":
        cost_matrices = cost_matrices.pow(2)

    values = []
    for matrix in cost_matrices.detach().cpu().numpy():
        row, col = linear_sum_assignment(matrix)
        values.append(matrix[row, col].mean())

    per_sample = torch.tensor(values, dtype=pred.dtype, device=pred.device)
    return _reduce(per_sample, reduction)


def _reduce(values: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
