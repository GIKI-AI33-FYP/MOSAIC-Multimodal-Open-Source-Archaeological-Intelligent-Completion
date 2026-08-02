"""Geometry-aware transformer encoder (PoinTr-style).

**Relationship to the official PoinTr.** This is a from-scratch reimplementation
of the architecture described in Yu et al., ICCV 2021, not a port of their
release. The official code depends on three custom CUDA extensions
(``pointnet2_ops``, ``chamfer_3D``, ``KNN_CUDA``) that do not build on Windows
without a matching MSVC/CUDA pair and break on every Colab image bump. Since
the team's compute is a 6 GB laptop GPU plus Kaggle/Colab, that dependency was
judged a bigger risk than reimplementing ~200 lines.

Consequences the thesis must state plainly:

* We **cannot** load the official pretrained checkpoint into this module - the
  parameter names and the tokenizer differ. Reproducing their ShapeNet-55
  number therefore means training from scratch, which is the FYP-I Week 7-8
  task, and any gap to their published CD is a *reproduction* gap, not
  evidence about our method.
* For a like-for-like comparison against the published checkpoint, run the
  official repo separately on a Linux box and report it as an external
  baseline. :class:`mosaic.models.geometry.pointr.PoinTrEncoder` is the
  in-house backbone that all our ablations share.

What is faithful: patch tokenisation via FPS + kNN mini-PointNet, a transformer
encoder with interleaved local (kNN-masked) and global attention, coordinate
positional embeddings, and a coarse-to-fine decoder (in ``decoder/``).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from mosaic.models.layers import (
    PointPatchTokenizer,
    PositionEmbedding,
    SelfAttentionBlock,
    knn_attention_mask,
)
from mosaic.registry import GEOMETRY_ENCODERS

__all__ = ["PoinTrEncoder"]


# Deliberately not aliased to "transformer": the decoder registry already has a
# component by that name, and `geometry_encoder: transformer` in a config would
# read as if it referred to the same thing.
@GEOMETRY_ENCODERS.register("pointr", aliases=("pointr_lite",))
class PoinTrEncoder(nn.Module):
    """Patch tokeniser + geometry-aware transformer encoder.

    Returns the contract every MOSAIC decoder consumes::

        {"tokens": (B, G, C), "centers": (B, G, 3), "global": (B, C)}
    """

    def __init__(
        self,
        num_groups: int = 128,
        group_size: int = 32,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.1,
        local_k: int = 16,
        local_every: int = 2,
        deterministic_fps: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_groups = int(num_groups)
        self.num_heads = int(num_heads)
        self.local_k = int(local_k)
        # Every ``local_every``-th block is local; the rest are global. With the
        # default of 2 the stack alternates, so information propagates locally
        # then mixes globally, repeatedly.
        self.local_every = max(1, int(local_every))

        self.tokenizer = PointPatchTokenizer(
            num_groups=num_groups,
            group_size=group_size,
            embed_dim=embed_dim,
            deterministic_fps=deterministic_fps,
        )
        self.pos_embed = PositionEmbedding(embed_dim)

        # Linearly increasing stochastic depth: standard ViT recipe, and it
        # matters here because our datasets are small enough to overfit.
        drop_rates = torch.linspace(0, drop_path, depth).tolist() if depth > 0 else []
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    drop_path=drop_rates[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # Global descriptor from max+mean pooling: max captures distinctive
        # parts (a handle), mean captures overall proportion. Concatenating
        # both then projecting beats either alone in our smoke tests.
        self.global_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim)
        )
        self.apply(_init_weights)

    @property
    def out_dim(self) -> int:
        return self.embed_dim

    def forward(self, xyz: torch.Tensor) -> Dict[str, torch.Tensor]:
        tokens, centers = self.tokenizer(xyz)
        pos = self.pos_embed(centers)

        local_mask: Optional[torch.Tensor] = None
        if self.local_k > 0:
            local_mask = knn_attention_mask(centers, self.local_k, self.num_heads)

        for i, block in enumerate(self.blocks):
            use_local = local_mask is not None and (i % self.local_every == 0)
            tokens = block(tokens, pos=pos, attn_mask=local_mask if use_local else None)

        tokens = self.norm(tokens)
        pooled = torch.cat([tokens.max(dim=1).values, tokens.mean(dim=1)], dim=-1)
        global_feat = self.global_proj(pooled)

        return {"tokens": tokens, "centers": centers, "global": global_feat}


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
