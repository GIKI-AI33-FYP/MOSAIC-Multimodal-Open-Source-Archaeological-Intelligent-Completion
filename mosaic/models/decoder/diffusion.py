"""Conditional point-cloud diffusion decoder (DDPM).

This is the FYP-II "transformer vs diffusion" comparison arm, implemented in
Phase 1 so the interface is settled and the training-stability question can be
answered early rather than in the last month.

**Scope, honestly stated.** This is a compact DDPM over point *coordinates*,
conditioned on the fused encoder memory - the same family as Luo & Hu (CVPR
2021) and a simplified Point-E. It is deliberately *not* LION: LION's
hierarchical latent VAE plus latent diffusion is a much larger system that
needs far more data and compute than this project has. Reporting "our
simplified conditional DDPM" and comparing it against our transformer decoder
is an honest, self-consistent experiment. Claiming to have compared against
LION would not be.

**Cost warning.** Diffusion needs ``num_steps`` network evaluations per
sample at inference, versus one for the transformer decoder. At the default
100 steps that is 100x the inference cost - a real finding to report, and the
reason the Gradio demo defaults to the transformer decoder.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mosaic.models.layers import CrossAttentionBlock, build_mlp
from mosaic.registry import DECODERS
from mosaic.utils.logging import get_logger

logger = get_logger("models.diffusion")

__all__ = ["PointDiffusionDecoder", "make_beta_schedule"]


def make_beta_schedule(
    schedule: str,
    num_steps: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    rescale_for_steps: bool = True,
) -> torch.Tensor:
    """Noise schedule. ``cosine`` (Nichol & Dhariwal) is the default here.

    Two traps this function exists to avoid:

    1. **Linear schedules are calibrated for T=1000.** Ho et al.'s
       ``1e-4 -> 0.02`` endpoints assume a thousand steps. Used verbatim at
       T=100 - which is what fits our compute budget - the terminal
       ``alpha_cumprod`` is ~0.37, meaning ``x_T`` still contains most of the
       original shape. Training then never sees pure noise, while sampling
       *starts* from pure noise, so inference runs permanently out of
       distribution and the outputs look like structured garbage. It is a
       miserable bug to diagnose because nothing errors.
       ``rescale_for_steps`` scales the endpoints by ``1000 / num_steps`` to
       restore the intended signal-to-noise trajectory at any T.
    2. **Linear schedules destroy point-cloud structure too early.** Even when
       correctly scaled, by t ~ 0.3T the cloud is already near-indistinguishable
       from noise, so most of the training budget lands on steps carrying no
       shape information. Cosine is parameterised in ``t/T`` and does not have
       either problem, which is why it is the default.
    """
    if schedule in ("linear", "quadratic") and rescale_for_steps:
        scale = 1000.0 / max(num_steps, 1)
        beta_start = min(beta_start * scale, 0.999)
        beta_end = min(beta_end * scale, 0.999)

    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, num_steps)
    if schedule == "cosine":
        steps = num_steps + 1
        x = torch.linspace(0, num_steps, steps)
        s = 0.008
        alphas_cumprod = torch.cos(((x / num_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-8, 0.999)
    if schedule == "quadratic":
        return torch.linspace(beta_start**0.5, beta_end**0.5, num_steps) ** 2
    raise ValueError(f"Unknown beta schedule {schedule!r} (linear|cosine|quadratic)")


class _TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by an MLP (standard DDPM)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=timesteps.device)
            / max(half - 1, 1)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class _Denoiser(nn.Module):
    """Predicts the noise added to a point cloud, given t and the conditioning.

    ``self_attention=False`` makes each point attend only to the conditioning
    memory, not to other points. That drops the cost from O(N^2) to O(N*M) and
    is what makes 2048-point diffusion trainable on a 6 GB GPU; enable full
    self-attention only when the compute budget allows, and report which was
    used.
    """

    def __init__(
        self,
        dim: int = 256,
        context_dim: int = 384,
        depth: int = 4,
        num_heads: int = 4,
        self_attention: bool = False,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.self_attention = bool(self_attention)
        self.point_embed = nn.Linear(3, dim)
        self.time_embed = _TimestepEmbedding(dim)
        self.cond_proj = nn.Linear(context_dim, dim)
        self.context_proj = nn.Linear(context_dim, dim)

        if self.self_attention:
            self.blocks = nn.ModuleList(
                [
                    CrossAttentionBlock(
                        dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, context_dim=dim
                    )
                    for _ in range(depth)
                ]
            )
        else:
            self.norm_q = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
            self.cross = nn.ModuleList(
                [
                    nn.MultiheadAttention(dim, num_heads, batch_first=True)
                    for _ in range(depth)
                ]
            )
            self.norm_mlp = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
            hidden = int(dim * mlp_ratio)
            self.mlp = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))
                    for _ in range(depth)
                ]
            )
            self.depth = depth

        self.out_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 3)
        # Zero-init the output layer: the model starts by predicting zero noise,
        # which is a far more stable starting point than random noise
        # predictions and measurably shortens the unstable early phase.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        noisy: torch.Tensor,
        timesteps: torch.Tensor,
        memory: torch.Tensor,
        global_feat: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.point_embed(noisy)
        # Time and global conditioning enter additively, broadcast over points.
        conditioning = self.time_embed(timesteps) + self.cond_proj(global_feat)
        hidden = hidden + conditioning.unsqueeze(1)
        context = self.context_proj(memory)

        if self.self_attention:
            for block in self.blocks:
                hidden = block(hidden, context)
        else:
            for i in range(self.depth):
                query = self.norm_q[i](hidden)
                attended, _ = self.cross[i](query, context, context, need_weights=False)
                hidden = hidden + attended
                hidden = hidden + self.mlp[i](self.norm_mlp[i](hidden))

        return self.head(self.out_norm(hidden))


@DECODERS.register("diffusion", aliases=("ddpm", "point_diffusion"))
class PointDiffusionDecoder(nn.Module):
    """DDPM over point coordinates, conditioned on encoder memory.

    Training (``target`` supplied): returns the epsilon-prediction MSE under
    ``noise_loss``, plus a single-step ``x0`` estimate as ``fine`` so that
    Chamfer can still be *monitored* (it should not be back-propagated - a
    one-step estimate at large t is meaningless geometry).

    Inference (no ``target``): runs the reverse chain and returns the sampled
    cloud as ``fine``.
    """

    def __init__(
        self,
        in_dim: int = 384,
        num_points: int = 2048,
        dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        num_steps: int = 100,
        beta_schedule: str = "cosine",
        self_attention: bool = False,
        sampling: str = "ddpm",
        ddim_steps: int = 25,
        ddim_eta: float = 0.0,
        clip_denoised: bool = True,
        clip_range: float = 1.5,
    ) -> None:
        super().__init__()
        self._num_points = int(num_points)
        self.num_steps = int(num_steps)
        self.sampling = sampling
        self.ddim_steps = int(ddim_steps)
        self.ddim_eta = float(ddim_eta)
        # Clouds are unit-sphere normalised, so anything past ~1.5 is a
        # divergence artefact; clipping x0 keeps early sampling from exploding.
        self.clip_denoised = bool(clip_denoised)
        self.clip_range = float(clip_range)

        self.denoiser = _Denoiser(
            dim=dim,
            context_dim=in_dim,
            depth=depth,
            num_heads=num_heads,
            self_attention=self_attention,
        )

        betas = make_beta_schedule(beta_schedule, self.num_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Registered as buffers so they move with .to(device) and are saved.
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt()
        )
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

    @property
    def num_points(self) -> int:
        return self._num_points

    # ------------------------------------------------------------------
    def _predict_x0(
        self, noisy: torch.Tensor, timesteps: torch.Tensor, noise_pred: torch.Tensor
    ) -> torch.Tensor:
        sqrt_ac = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_1mac = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        x0 = (noisy - sqrt_1mac * noise_pred) / sqrt_ac.clamp_min(1e-8)
        if self.clip_denoised:
            x0 = x0.clamp(-self.clip_range, self.clip_range)
        return x0

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        global_feat: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        partial: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if target is not None and self.training:
            return self._training_step(tokens, global_feat, target)
        sampled = self.sample(tokens, global_feat)
        return {"fine": sampled, "coarse": sampled[:, : min(128, sampled.shape[1])]}

    def _training_step(
        self, tokens: torch.Tensor, global_feat: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        batch = target.shape[0]
        device = target.device

        if target.shape[1] != self._num_points:
            # Subsample rather than error: the dataset's n_complete and the
            # decoder's num_points are configured independently.
            idx = torch.randperm(target.shape[1], device=device)[: self._num_points]
            target = target[:, idx]

        timesteps = torch.randint(0, self.num_steps, (batch,), device=device)
        noise = torch.randn_like(target)
        sqrt_ac = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_1mac = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        noisy = sqrt_ac * target + sqrt_1mac * noise

        noise_pred = self.denoiser(noisy, timesteps, tokens, global_feat)
        noise_loss = F.mse_loss(noise_pred, noise)

        # Monitoring only - see the class docstring.
        x0 = self._predict_x0(noisy, timesteps, noise_pred)
        return {
            "fine": x0.detach(),
            "coarse": x0.detach()[:, : min(128, x0.shape[1])],
            "noise_loss": noise_loss,
            "timesteps": timesteps,
        }

    @torch.no_grad()
    def sample(
        self,
        tokens: torch.Tensor,
        global_feat: torch.Tensor,
        num_points: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Run the reverse chain. Returns ``(B, num_points, 3)``."""
        batch = tokens.shape[0]
        device = tokens.device
        n_points = int(num_points or self._num_points)

        x = torch.randn(batch, n_points, 3, device=device, generator=generator)
        if self.sampling == "ddim":
            return self._sample_ddim(x, tokens, global_feat, generator)

        for step in reversed(range(self.num_steps)):
            timesteps = torch.full((batch,), step, device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, timesteps, tokens, global_feat)
            x0 = self._predict_x0(x, timesteps, noise_pred)

            # Posterior mean q(x_{t-1} | x_t, x_0).
            alpha_cumprod = self.alphas_cumprod[step]
            alpha_cumprod_prev = self.alphas_cumprod_prev[step]
            beta = self.betas[step]
            coef_x0 = beta * alpha_cumprod_prev.sqrt() / (1.0 - alpha_cumprod)
            coef_xt = (
                (1.0 - alpha_cumprod_prev)
                * (1.0 - beta).sqrt()
                / (1.0 - alpha_cumprod)
            )
            mean = coef_x0 * x0 + coef_xt * x

            if step > 0:
                noise = torch.randn(x.shape, device=device, generator=generator)
                x = mean + self.posterior_variance[step].sqrt() * noise
            else:
                x = mean
        return x

    @torch.no_grad()
    def _sample_ddim(
        self,
        x: torch.Tensor,
        tokens: torch.Tensor,
        global_feat: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """DDIM sampling: same model, far fewer network evaluations.

        With eta=0 this is deterministic, which also makes qualitative figures
        reproducible - worth it for the thesis regardless of the speedup.
        """
        batch = x.shape[0]
        device = x.device
        steps = torch.linspace(
            self.num_steps - 1, 0, min(self.ddim_steps, self.num_steps)
        ).long().tolist()

        for i, step in enumerate(steps):
            timesteps = torch.full((batch,), step, device=device, dtype=torch.long)
            noise_pred = self.denoiser(x, timesteps, tokens, global_feat)
            x0 = self._predict_x0(x, timesteps, noise_pred)

            alpha_cumprod = self.alphas_cumprod[step]
            prev_step = steps[i + 1] if i + 1 < len(steps) else -1
            alpha_cumprod_prev = (
                self.alphas_cumprod[prev_step]
                if prev_step >= 0
                else torch.tensor(1.0, device=device)
            )

            sigma = self.ddim_eta * (
                ((1 - alpha_cumprod_prev) / (1 - alpha_cumprod))
                * (1 - alpha_cumprod / alpha_cumprod_prev)
            ).clamp_min(0).sqrt()
            direction = (1.0 - alpha_cumprod_prev - sigma**2).clamp_min(0).sqrt()
            x = alpha_cumprod_prev.sqrt() * x0 + direction * noise_pred
            if self.ddim_eta > 0 and prev_step >= 0:
                x = x + sigma * torch.randn(x.shape, device=device, generator=generator)
        return x
