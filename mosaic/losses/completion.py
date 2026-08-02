"""Training objectives for point cloud completion.

Default: coarse + fine Chamfer (CD-L1), the PoinTr recipe. Optional auxiliary
terms are available but off by default - each one that is switched on needs a
justifying ablation row, otherwise the thesis cannot attribute a result to the
architecture rather than to loss engineering.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from mosaic.metrics.chamfer import chamfer_distance
from mosaic.metrics.emd import emd_sinkhorn
from mosaic.utils.pointcloud import fps_subsample

__all__ = ["CompletionLoss", "build_loss"]


class CompletionLoss(nn.Module):
    """Weighted multi-term completion loss.

    Terms
    -----
    ``coarse``
        Chamfer between the predicted seed points and an FPS-subsampled ground
        truth. Supervising the coarse stage directly is what keeps the seeds
        spread over the whole artifact instead of collapsing onto the surviving
        fragment.
    ``fine``
        Chamfer between the dense prediction and the full ground truth.
    ``noise``
        Diffusion epsilon-prediction MSE, present only when the decoder emits
        it. When active it *replaces* the Chamfer terms as the training signal
        (they stay as monitored metrics), because back-propagating Chamfer
        through a one-step x0 estimate destabilises DDPM training.
    ``emd``
        Optional Sinkhorn OT term. Chamfer alone tolerates non-uniform density;
        EMD punishes it. Expensive - roughly 3x step time at 2048 points.
    ``repulsion``
        Optional term pushing apart points that are too close, which counters
        the clumping that pure Chamfer encourages.
    """

    def __init__(
        self,
        coarse_weight: float = 1.0,
        fine_weight: float = 1.0,
        noise_weight: float = 1.0,
        emd_weight: float = 0.0,
        repulsion_weight: float = 0.0,
        norm: str = "l1",
        coarse_target: str = "fps",
        emd_eps: float = 0.01,
        emd_iters: int = 50,
        repulsion_radius: float = 0.03,
        repulsion_k: int = 5,
    ) -> None:
        super().__init__()
        self.coarse_weight = float(coarse_weight)
        self.fine_weight = float(fine_weight)
        self.noise_weight = float(noise_weight)
        self.emd_weight = float(emd_weight)
        self.repulsion_weight = float(repulsion_weight)
        self.norm = norm
        if coarse_target not in ("fps", "random", "full"):
            raise ValueError("coarse_target must be 'fps', 'random' or 'full'")
        self.coarse_target = coarse_target
        self.emd_eps = float(emd_eps)
        self.emd_iters = int(emd_iters)
        self.repulsion_radius = float(repulsion_radius)
        self.repulsion_k = int(repulsion_k)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return ``(total_loss, {term_name: float_value})``."""
        if "fine" not in outputs:
            raise KeyError(
                f"Model output has no 'fine' key; got {sorted(outputs)}. Every "
                "decoder must return the dense prediction under 'fine'."
            )

        fine = outputs["fine"]
        logs: Dict[str, float] = {}
        device = fine.device
        total = torch.zeros((), device=device, dtype=fine.dtype)

        is_diffusion = "noise_loss" in outputs

        # -- diffusion objective -------------------------------------------
        if is_diffusion:
            noise_loss = outputs["noise_loss"]
            total = total + self.noise_weight * noise_loss
            logs["noise"] = float(noise_loss.detach())

        # -- chamfer -------------------------------------------------------
        # Under diffusion these are computed without grad: monitored, not
        # optimised (see the class docstring).
        with torch.set_grad_enabled(not is_diffusion and torch.is_grad_enabled()):
            fine_cd = chamfer_distance(fine, target, norm=self.norm)
            logs["cd_fine"] = float(fine_cd.detach())
            if not is_diffusion and self.fine_weight > 0:
                total = total + self.fine_weight * fine_cd

            coarse = outputs.get("coarse")
            if coarse is not None and self.coarse_weight > 0 and coarse is not fine:
                coarse_gt = self._coarse_target(target, coarse.shape[1])
                coarse_cd = chamfer_distance(coarse, coarse_gt, norm=self.norm)
                logs["cd_coarse"] = float(coarse_cd.detach())
                if not is_diffusion:
                    total = total + self.coarse_weight * coarse_cd

        # -- optional extras -------------------------------------------------
        if self.emd_weight > 0 and not is_diffusion:
            emd = emd_sinkhorn(
                fine, target, eps=self.emd_eps, max_iter=self.emd_iters
            )
            total = total + self.emd_weight * emd
            logs["emd"] = float(emd.detach())

        if self.repulsion_weight > 0 and not is_diffusion:
            repulsion = self._repulsion(fine)
            total = total + self.repulsion_weight * repulsion
            logs["repulsion"] = float(repulsion.detach())

        logs["total"] = float(total.detach())
        return total, logs

    # ------------------------------------------------------------------
    def _coarse_target(self, target: torch.Tensor, n_points: int) -> torch.Tensor:
        """Downsample the ground truth to match the coarse prediction size."""
        if n_points >= target.shape[1] or self.coarse_target == "full":
            return target
        if self.coarse_target == "random":
            idx = torch.randperm(target.shape[1], device=target.device)[:n_points]
            return target[:, idx]
        # FPS keeps the downsampled target uniformly spread; random subsampling
        # would leave the coarse loss chasing a differently-shaped target each
        # step and adds pure variance to the gradient.
        #
        # deterministic=True matters for the same reason: FPS seeded from a
        # random first point yields a *different* coarse target on every step
        # for the same sample, which is gradient noise with no augmentation
        # benefit (the dataset already re-fragments each epoch). Fixing the
        # seed point measurably steadies the coarse term.
        return fps_subsample(target, n_points, deterministic=True)

    def _repulsion(self, points: torch.Tensor) -> torch.Tensor:
        """Penalise neighbours closer than ``repulsion_radius``."""
        k = min(self.repulsion_k + 1, points.shape[1])
        dist = torch.cdist(points, points)
        # [:, :, 1:] drops the self-distance (always 0).
        knn_dist = dist.topk(k, dim=-1, largest=False).values[:, :, 1:]
        violation = (self.repulsion_radius - knn_dist).clamp_min(0.0)
        return violation.pow(2).mean()


def build_loss(cfg: Optional[Dict] = None) -> CompletionLoss:
    """Build the loss from a ``loss`` config block."""
    cfg = dict(cfg or {})
    cfg.pop("name", None)
    cfg.pop("type", None)
    return CompletionLoss(**cfg)
