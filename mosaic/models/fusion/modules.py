"""Cross-modal fusion - the module the FYP's main claim rests on.

All fusion modules share one signature::

    forward(geo_tokens: (B, G, C), vis_tokens: (B, V, D) | None) -> (B, G, C)

so the ablation table is a config switch:

======  ==========  =============  =============================================
Config  Image enc.  Fusion         Question it answers
======  ==========  =============  =============================================
A       none        none           geometry-only baseline
B       CLIP        none           does the image branch even get used?
C       CLIP        concat         does *any* image information help?
D       CLIP        cross_attn     does *spatial* attention beat a global vector?
E       CLIP        gate           is a learned scalar mix enough?
======  ==========  =============  =============================================

Every module here returns ``geo_tokens`` unchanged when ``vis_tokens`` is None,
so a fusion-enabled checkpoint still runs on geometry-only input. That matters
for the demo: users will upload a ``.ply`` with no photograph.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from mosaic.registry import FUSIONS

__all__ = ["NoFusion", "ConcatFusion", "CrossAttentionFusion", "GatedFusion"]


@FUSIONS.register("none", aliases=("identity",))
class NoFusion(nn.Module):
    """Discard the visual stream entirely (ablation A/B)."""

    def __init__(self, geo_dim: int = 384, vis_dim: int = 0, **kwargs) -> None:
        super().__init__()
        self.geo_dim = geo_dim

    def forward(
        self, geo_tokens: torch.Tensor, vis_tokens: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return geo_tokens


@FUSIONS.register("concat")
class ConcatFusion(nn.Module):
    """Pool the visual tokens to one vector, broadcast, concatenate, project.

    The naive baseline from the FYP plan's Week 11-13. Every geometry token
    receives the *same* visual vector, so the module cannot express "this token
    near the break should look at that part of the photo" - which is precisely
    the capability cross-attention adds, and precisely what the comparison
    between the two is meant to measure.
    """

    def __init__(
        self,
        geo_dim: int = 384,
        vis_dim: int = 512,
        pool: str = "mean",
        dropout: float = 0.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        if pool not in ("mean", "max"):
            raise ValueError(f"pool must be 'mean' or 'max', got {pool!r}")
        self.pool = pool
        self.residual = bool(residual)
        self.project = nn.Sequential(
            nn.Linear(geo_dim + vis_dim, geo_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(geo_dim, geo_dim),
        )
        self.norm = nn.LayerNorm(geo_dim)

    def forward(self, geo_tokens, vis_tokens=None):
        if vis_tokens is None:
            return geo_tokens
        pooled = (
            vis_tokens.mean(dim=1) if self.pool == "mean" else vis_tokens.max(dim=1).values
        )
        broadcast = pooled.unsqueeze(1).expand(-1, geo_tokens.shape[1], -1)
        fused = self.project(torch.cat([geo_tokens, broadcast], dim=-1))
        return self.norm(geo_tokens + fused) if self.residual else self.norm(fused)


@FUSIONS.register("cross_attention", aliases=("cross_attn", "xattn"))
class CrossAttentionFusion(nn.Module):
    """Geometry queries attend over visual keys/values - the proposed method.

    Two details that matter more than the attention itself:

    * **Zero-initialised output gate.** ``gamma`` starts at 0, so at step 0 the
      module is exactly the identity and the model trains as geometry-only,
      then opens the visual pathway as it becomes useful. Without this, a
      randomly-initialised cross-attention injects noise into a pretrained
      geometry encoder and the fusion configs train *worse* than the baseline -
      a result that looks like "fusion does not help" but is really "fusion was
      initialised badly". Borrowed from Flamingo's tanh gating and ControlNet's
      zero-convolutions.
    * **Pre-norm on both streams.** CLIP features have a very different scale
      from our geometry tokens; without normalising both, attention logits
      saturate and the softmax collapses onto one view.
    """

    def __init__(
        self,
        geo_dim: int = 384,
        vis_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        mlp_ratio: float = 2.0,
        gated: bool = True,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if geo_dim % num_heads != 0:
            raise ValueError(
                f"geo_dim {geo_dim} must be divisible by num_heads {num_heads}"
            )
        self.gated = bool(gated)
        self.num_layers = max(1, int(num_layers))

        # Project the visual stream into geometry space once, up front.
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim), nn.Linear(vis_dim, geo_dim)
        )
        self.norm_q = nn.ModuleList(
            [nn.LayerNorm(geo_dim) for _ in range(self.num_layers)]
        )
        self.attn = nn.ModuleList(
            [
                nn.MultiheadAttention(geo_dim, num_heads, dropout=dropout, batch_first=True)
                for _ in range(self.num_layers)
            ]
        )
        self.norm_mlp = nn.ModuleList(
            [nn.LayerNorm(geo_dim) for _ in range(self.num_layers)]
        )
        hidden = int(geo_dim * mlp_ratio)
        self.mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(geo_dim, hidden), nn.GELU(), nn.Linear(hidden, geo_dim)
                )
                for _ in range(self.num_layers)
            ]
        )
        if self.gated:
            self.gamma_attn = nn.Parameter(torch.zeros(self.num_layers))
            self.gamma_mlp = nn.Parameter(torch.zeros(self.num_layers))

    def forward(self, geo_tokens, vis_tokens=None, return_attention: bool = False):
        if vis_tokens is None:
            return (geo_tokens, None) if return_attention else geo_tokens

        context = self.vis_proj(vis_tokens)
        weights = None

        for i in range(self.num_layers):
            query = self.norm_q[i](geo_tokens)
            attended, weights = self.attn[i](
                query, context, context, need_weights=return_attention
            )
            scale = torch.tanh(self.gamma_attn[i]) if self.gated else 1.0
            geo_tokens = geo_tokens + scale * attended

            hidden = self.mlp[i](self.norm_mlp[i](geo_tokens))
            scale = torch.tanh(self.gamma_mlp[i]) if self.gated else 1.0
            geo_tokens = geo_tokens + scale * hidden

        return (geo_tokens, weights) if return_attention else geo_tokens

    def gate_values(self) -> Optional[torch.Tensor]:
        """Current gate magnitudes.

        Log these during training: if they stay near zero the model has learned
        to *ignore* the image branch, which is a publishable finding and much
        more informative than only reporting that CD did not improve.
        """
        if not self.gated:
            return None
        return torch.tanh(self.gamma_attn).detach()


@FUSIONS.register("gate", aliases=("gated",))
class GatedFusion(nn.Module):
    """Feature-wise sigmoid gating between geometry and pooled visual features.

    Cheaper than attention and often competitive; the interpretable middle
    ground between concat and cross-attention.
    """

    def __init__(
        self, geo_dim: int = 384, vis_dim: int = 512, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim), nn.Linear(vis_dim, geo_dim), nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.Linear(geo_dim * 2, geo_dim), nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(geo_dim)

    def forward(self, geo_tokens, vis_tokens=None):
        if vis_tokens is None:
            return geo_tokens
        pooled = self.vis_proj(vis_tokens.mean(dim=1))
        broadcast = pooled.unsqueeze(1).expand(-1, geo_tokens.shape[1], -1)
        gate = self.gate(torch.cat([geo_tokens, broadcast], dim=-1))
        return self.norm(geo_tokens + self.dropout(gate * broadcast))
