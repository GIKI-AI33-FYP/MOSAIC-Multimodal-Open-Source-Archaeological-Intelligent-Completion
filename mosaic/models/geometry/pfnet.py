"""PF-Net style multi-scale encoder - the intentionally weaker baseline.

Adapted from Huang et al., CVPR 2020 ("PF-Net: Point Fractal Network"). Two
deliberate differences from the paper, both recorded here so the thesis is
accurate about what was compared:

1. The original consumes the point cloud with ``Conv1d`` over a channels-first
   layout; we use channels-last ``Linear`` layers, which is numerically the same
   operation and keeps the whole codebase on one convention.
2. The original pairs its encoder with a pyramid decoder and an adversarial
   loss. Here the encoder is decoupled so it can be swapped under *any* MOSAIC
   decoder. Reporting "PF-Net encoder + transformer decoder" is therefore an
   encoder comparison, not a reproduction of the PF-Net system - if the thesis
   wants the latter, run the authors' repo.

The architectural point of keeping it: PF-Net compresses to a single global
latent, so it has no spatial memory for cross-attention to attend over. It is
the control that shows whether the fusion gains come from *cross-attention* or
merely from *having image features at all*.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

from mosaic.models.layers import build_mlp
from mosaic.registry import GEOMETRY_ENCODERS
from mosaic.utils.pointcloud import fps_subsample

__all__ = ["PFNetEncoder"]


class _CombinedMLP(nn.Module):
    """PF-Net's CMLP: concatenate max-pooled features from several depths.

    Pooling only the last layer throws away the mid-level structure the earlier
    layers captured; concatenating pools from 64/128/256 channels is what gives
    PF-Net its multi-resolution descriptor.
    """

    def __init__(self, dims: Sequence[int] = (64, 128, 256), out_dim: int = 1024) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        in_dim = 3
        for dim in dims:
            self.layers.append(nn.Sequential(nn.Linear(in_dim, dim), nn.GELU()))
            in_dim = dim
        self.project = nn.Sequential(
            nn.Linear(sum(dims), out_dim), nn.GELU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        pooled = []
        feat = xyz
        for layer in self.layers:
            feat = layer(feat)
            pooled.append(feat.max(dim=1).values)  # (B, dim)
        return self.project(torch.cat(pooled, dim=-1))


@GEOMETRY_ENCODERS.register("pfnet")
class PFNetEncoder(nn.Module):
    """Multi-scale global encoder producing one token per input resolution."""

    def __init__(
        self,
        embed_dim: int = 384,
        latent_dim: int = 1024,
        scales: Sequence[int] = (2048, 1024, 512),
        mlp_dims: Sequence[int] = (64, 128, 256),
        share_weights: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.scales = tuple(int(s) for s in scales)
        # The paper uses one CMLP per scale; sharing is offered as a
        # parameter-efficient variant worth an ablation row.
        self.share_weights = bool(share_weights)

        n_encoders = 1 if share_weights else len(self.scales)
        self.encoders = nn.ModuleList(
            [_CombinedMLP(mlp_dims, latent_dim) for _ in range(n_encoders)]
        )
        self.token_proj = nn.Linear(latent_dim, embed_dim)
        # Fuse the per-scale latents into one global descriptor.
        self.fuse = build_mlp([latent_dim * len(self.scales), latent_dim, embed_dim])

    @property
    def out_dim(self) -> int:
        return self.embed_dim

    def forward(self, xyz: torch.Tensor) -> Dict[str, torch.Tensor]:
        if xyz.dim() != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"Expected (B, N, 3) input, got {tuple(xyz.shape)}")

        latents = []
        centers = []
        for i, n_points in enumerate(self.scales):
            scaled = (
                xyz
                if n_points >= xyz.shape[1]
                else fps_subsample(xyz, n_points, deterministic=not self.training)
            )
            encoder = self.encoders[0 if self.share_weights else i]
            latents.append(encoder(scaled))
            # Each "token" stands for a whole resolution, so its position is the
            # centroid of that resolution. Not meaningful geometry - but the
            # decoder's positional embedding expects a coordinate per token.
            centers.append(scaled.mean(dim=1))

        tokens = self.token_proj(torch.stack(latents, dim=1))  # (B, S, C)
        global_feat = self.fuse(torch.cat(latents, dim=-1))  # (B, C)
        return {
            "tokens": tokens,
            "centers": torch.stack(centers, dim=1),
            "global": global_feat,
        }


@GEOMETRY_ENCODERS.register("pointnet")
class PointNetEncoder(nn.Module):
    """Plain PointNet: shared MLP + max pool. The floor of the comparison.

    No attention, no local neighbourhoods, one global vector. If a fancier
    encoder cannot beat this on our data, that is a finding about the dataset
    size, and it belongs in the thesis rather than being quietly dropped.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        hidden_dims: Sequence[int] = (64, 128, 256, 512),
        num_tokens: int = 1,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_tokens = max(1, int(num_tokens))
        self.mlp = build_mlp([3, *hidden_dims], final_activation=True)
        self.to_tokens = nn.Linear(hidden_dims[-1], embed_dim * self.num_tokens)
        self.to_global = nn.Linear(hidden_dims[-1], embed_dim)

    @property
    def out_dim(self) -> int:
        return self.embed_dim

    def forward(self, xyz: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.mlp(xyz)
        pooled = feat.max(dim=1).values  # (B, H)
        tokens = self.to_tokens(pooled).view(-1, self.num_tokens, self.embed_dim)
        centers = xyz.mean(dim=1, keepdim=True).expand(-1, self.num_tokens, -1)
        return {
            "tokens": tokens,
            "centers": centers.contiguous(),
            "global": self.to_global(pooled),
        }
