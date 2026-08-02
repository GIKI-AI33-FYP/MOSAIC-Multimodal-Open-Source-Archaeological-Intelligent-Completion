"""Coarse-to-fine transformer decoder - MOSAIC's Phase 1 generative head.

Structure follows PoinTr / SnowflakeNet's coarse-to-fine idea:

1. **Query generation.** A small head reads the global descriptor and predicts
   ``num_coarse`` seed points - a rough sketch of the complete artifact.
2. **Query refinement.** Those seeds become transformer queries that
   cross-attend over the (optionally image-fused) encoder memory, so each seed
   picks up the local evidence relevant to its position.
3. **Folding.** Each refined query unfolds a 2D grid into a local surface patch
   of ``grid_size**2`` points, giving ``num_coarse * grid_size**2`` dense points.

Why folding rather than a flat ``Linear(C, N*3)``: the latter needs
``N*3*C`` parameters (6 M for N=2048, C=384) and produces points with no
notion of local surface continuity. Folding shares one small decoder across all
patches and lets it learn "how to cover a surface patch" once - fewer
parameters, smoother output, and it degrades gracefully at higher resolutions.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from mosaic.models.layers import CrossAttentionBlock, PositionEmbedding, build_mlp
from mosaic.registry import DECODERS

__all__ = ["TransformerFoldingDecoder", "FoldingDecoder"]


def _make_grid(grid_size: int, scale: float = 1.0) -> torch.Tensor:
    """``(grid_size**2, 2)`` unit grid in ``[-scale, scale]``."""
    axis = torch.linspace(-scale, scale, grid_size)
    u, v = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([u.reshape(-1), v.reshape(-1)], dim=-1)


@DECODERS.register("transformer", aliases=("pointr_decoder", "coarse_to_fine"))
class TransformerFoldingDecoder(nn.Module):
    """Query generation -> cross-attention refinement -> folding."""

    def __init__(
        self,
        in_dim: int = 384,
        embed_dim: Optional[int] = None,
        num_coarse: int = 128,
        grid_size: int = 4,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        fold_scale: float = 0.05,
        predict_offsets: bool = True,
        detach_query_pos: bool = True,
    ) -> None:
        super().__init__()
        self.detach_query_pos = bool(detach_query_pos)
        embed_dim = int(embed_dim or in_dim)
        self.in_dim = int(in_dim)
        self.embed_dim = embed_dim
        self.num_coarse = int(num_coarse)
        self.grid_size = int(grid_size)
        self.num_dense = self.num_coarse * self.grid_size**2
        # Predicting a small offset from the seed point (rather than an absolute
        # coordinate) keeps every dense point anchored near its parent, which is
        # what stops the folding head from smearing patches across the object.
        self.predict_offsets = bool(predict_offsets)
        self.fold_scale = float(fold_scale)

        self.input_proj = (
            nn.Identity() if in_dim == embed_dim else nn.Linear(in_dim, embed_dim)
        )
        self.coarse_head = build_mlp(
            [in_dim, embed_dim * 2, embed_dim * 2, self.num_coarse * 3]
        )
        self.query_pos = PositionEmbedding(embed_dim)
        self.query_proj = nn.Linear(in_dim, embed_dim)
        self.memory_pos = PositionEmbedding(embed_dim)

        drop_rates = torch.linspace(0, drop_path, depth).tolist() if depth > 0 else []
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=drop_rates[i],
                    context_dim=embed_dim,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Folding head: [token feature | 2D grid coordinate | seed xyz] -> xyz
        self.fold = build_mlp([embed_dim + 2 + 3, embed_dim, embed_dim // 2, 3])
        self.register_buffer("grid", _make_grid(self.grid_size), persistent=False)

    @property
    def num_points(self) -> int:
        return self.num_dense

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        global_feat: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        partial: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch = tokens.shape[0]

        # 1. Coarse seed points from the global descriptor.
        coarse = self.coarse_head(global_feat).view(batch, self.num_coarse, 3)

        # 2. Refine seeds against the encoder memory.
        memory = self.input_proj(tokens)
        memory_pos = self.memory_pos(centers)
        queries = self.query_proj(global_feat).unsqueeze(1).expand(
            -1, self.num_coarse, -1
        )
        # Detaching the seed coordinates before the positional embedding keeps
        # the refinement path from fighting the coarse Chamfer term over where
        # the seeds belong; the coarse head is supervised directly instead.
        seed_pos_input = coarse.detach() if self.detach_query_pos else coarse
        query_pos = self.query_pos(seed_pos_input)

        hidden = queries
        for block in self.blocks:
            hidden = block(
                hidden, memory, pos=query_pos, context_pos=memory_pos
            )
        hidden = self.norm(hidden)

        # 3. Fold each refined query into a local patch.
        n_grid = self.grid.shape[0]
        grid = self.grid.unsqueeze(0).unsqueeze(0).expand(batch, self.num_coarse, -1, -1)
        feat = hidden.unsqueeze(2).expand(-1, -1, n_grid, -1)
        seeds = coarse.unsqueeze(2).expand(-1, -1, n_grid, -1)

        folded = self.fold(torch.cat([feat, grid, seeds], dim=-1))
        if self.predict_offsets:
            fine = seeds + folded * self.fold_scale
        else:
            fine = folded
        fine = fine.reshape(batch, self.num_dense, 3)

        return {"coarse": coarse, "fine": fine}


@DECODERS.register("folding", aliases=("foldingnet",))
class FoldingDecoder(nn.Module):
    """Global-feature FoldingNet decoder - no attention, no memory.

    Deliberately kept as the decoder-side floor: it consumes only the global
    descriptor, so comparing it against :class:`TransformerFoldingDecoder`
    isolates the value of attending over spatial encoder tokens, independent of
    which encoder produced them.
    """

    def __init__(
        self,
        in_dim: int = 384,
        num_coarse: int = 128,
        grid_size: int = 4,
        hidden_dim: int = 512,
        fold_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_coarse = int(num_coarse)
        self.grid_size = int(grid_size)
        self.num_dense = self.num_coarse * self.grid_size**2
        self.fold_scale = float(fold_scale)

        self.coarse_head = build_mlp(
            [in_dim, hidden_dim, hidden_dim, self.num_coarse * 3]
        )
        # Two folding stages, as in the original FoldingNet: the first bends the
        # grid, the second refines it.
        self.fold1 = build_mlp([in_dim + 2 + 3, hidden_dim, hidden_dim // 2, 3])
        self.fold2 = build_mlp([in_dim + 3 + 3, hidden_dim, hidden_dim // 2, 3])
        self.register_buffer("grid", _make_grid(self.grid_size), persistent=False)

    @property
    def num_points(self) -> int:
        return self.num_dense

    def forward(
        self,
        tokens: torch.Tensor,
        centers: torch.Tensor,
        global_feat: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        partial: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch = global_feat.shape[0]
        coarse = self.coarse_head(global_feat).view(batch, self.num_coarse, 3)

        n_grid = self.grid.shape[0]
        grid = self.grid.unsqueeze(0).unsqueeze(0).expand(batch, self.num_coarse, -1, -1)
        feat = global_feat.unsqueeze(1).unsqueeze(1).expand(
            -1, self.num_coarse, n_grid, -1
        )
        seeds = coarse.unsqueeze(2).expand(-1, -1, n_grid, -1)

        step1 = self.fold1(torch.cat([feat, grid, seeds], dim=-1))
        step2 = self.fold2(torch.cat([feat, step1, seeds], dim=-1))
        fine = (seeds + step2 * self.fold_scale).reshape(batch, self.num_dense, 3)
        return {"coarse": coarse, "fine": fine}
