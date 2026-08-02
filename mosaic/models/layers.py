"""Shared building blocks: MLPs, transformer blocks, point patch tokenisation.

Written against ``nn.MultiheadAttention`` rather than a hand-rolled attention
so we inherit PyTorch's fused/flash kernels for free on CUDA, which matters on
a 6 GB laptop GPU.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mosaic.utils.pointcloud import farthest_point_sample, index_points, knn_group

__all__ = [
    "build_mlp",
    "DropPath",
    "PositionEmbedding",
    "SelfAttentionBlock",
    "CrossAttentionBlock",
    "PointPatchTokenizer",
    "knn_attention_mask",
]


def build_mlp(
    dims: Sequence[int],
    activation: type = nn.GELU,
    norm: Optional[str] = None,
    final_activation: bool = False,
    dropout: float = 0.0,
) -> nn.Sequential:
    """Simple channels-last MLP over ``dims = [in, h1, ..., out]``."""
    if len(dims) < 2:
        raise ValueError(f"build_mlp needs at least [in, out], got {list(dims)}")
    layers: list = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = i == len(dims) - 2
        if not is_last or final_activation:
            if norm == "layer":
                layers.append(nn.LayerNorm(dims[i + 1]))
            elif norm == "batch":
                # BatchNorm1d over channels-last input needs a transpose; the
                # baselines that want it (PF-Net) apply it themselves.
                raise ValueError("Use norm='layer' for channels-last MLPs.")
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class DropPath(nn.Module):
    """Stochastic depth (per sample), as used in ViT/PoinTr training recipes."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        # Broadcast over everything except the batch dimension.
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self) -> str:  # pragma: no cover - debugging aid
        return f"drop_prob={self.drop_prob}"


class PositionEmbedding(nn.Module):
    """Learned positional embedding from raw xyz coordinates.

    Sinusoidal 3D encodings are an alternative; a small MLP is what PoinTr and
    Point-BERT use and it adapts to the data's coordinate scale, which matters
    because our artifact clouds are unit-sphere normalised rather than in the
    [-1, 1] cube these architectures usually assume.
    """

    def __init__(self, dim: int, hidden: int = 128, in_dim: int = 3) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.mlp(xyz)


class SelfAttentionBlock(nn.Module):
    """Pre-norm transformer block with optional kNN-masked local attention.

    ``local_k > 0`` restricts each token to its ``local_k`` nearest neighbours
    in 3D space. This is the "geometry-aware" ingredient from PoinTr: global
    attention alone lets a token on the rim of a vessel attend to its base,
    which washes out the local surface detail we need for a crisp completion.
    Interleaving local and global blocks keeps both scales.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        # DETR convention: position is added to queries/keys but not to values,
        # so positional information steers *where* to look without leaking
        # directly into the aggregated content.
        q = k = h if pos is None else h + pos
        attended, _ = self.attn(q, k, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop_path(attended)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class CrossAttentionBlock(nn.Module):
    """Self-attention -> cross-attention -> FFN, the standard decoder block."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
        context_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        context_dim = context_dim or dim
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=attn_dropout, batch_first=True
        )
        self.norm_cross_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            dim,
            num_heads,
            dropout=attn_dropout,
            batch_first=True,
            kdim=context_dim,
            vdim=context_dim,
        )
        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )
        self.drop_path = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        context_pos: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm_self(x)
        q = k = h if pos is None else h + pos
        attended, _ = self.self_attn(q, k, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop_path(attended)

        h = self.norm_cross_q(x)
        q = h if pos is None else h + pos
        kv = context if context_pos is None else context + context_pos
        attended, _ = self.cross_attn(q, kv, context, need_weights=False)
        x = x + self.drop_path(attended)

        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))
        return x


class PointPatchTokenizer(nn.Module):
    """Turn a raw point cloud into a sequence of local-patch tokens.

    FPS picks ``num_groups`` centres, kNN gathers a patch around each, and a
    two-stage mini-PointNet (local -> pooled -> concat -> local) encodes it.
    The concat-with-pooled step is what lets each point see its patch context
    before the final max-pool, and it is the difference between a token that
    describes a surface patch and one that only describes its extremes.
    """

    def __init__(
        self,
        num_groups: int = 128,
        group_size: int = 32,
        embed_dim: int = 384,
        hidden_dim: int = 128,
        deterministic_fps: bool = False,
    ) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        self.group_size = int(group_size)
        self.embed_dim = int(embed_dim)
        self.deterministic_fps = bool(deterministic_fps)

        self.stage1 = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.stage2 = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, embed_dim),
        )

    def forward(self, xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(B, N, 3)`` -> ``(tokens (B, G, C), centers (B, G, 3))``."""
        if xyz.dim() != 3 or xyz.shape[-1] != 3:
            raise ValueError(f"Expected (B, N, 3) input, got {tuple(xyz.shape)}")

        # FPS is stochastic by default (random first seed point), which acts as
        # a mild augmentation during training. Eval passes deterministic=True
        # so a model's prediction for a given input never changes between runs.
        idx = farthest_point_sample(
            xyz, self.num_groups, deterministic=self.deterministic_fps or not self.training
        )
        centers = index_points(xyz, idx)  # (B, G, 3)

        grouped, _, _ = knn_group(centers, xyz, self.group_size, relative=True)

        feat = self.stage1(grouped)  # (B, G, K, 2h)
        pooled = feat.max(dim=2, keepdim=True).values
        feat = torch.cat([pooled.expand(-1, -1, feat.shape[2], -1), feat], dim=-1)
        feat = self.stage2(feat)  # (B, G, K, C)
        tokens = feat.max(dim=2).values  # (B, G, C)
        return tokens, centers


def knn_attention_mask(
    centers: torch.Tensor, k: int, num_heads: int = 1
) -> Optional[torch.Tensor]:
    """Boolean attention mask keeping only each token's ``k`` nearest tokens.

    Returns ``(B * num_heads, G, G)`` where ``True`` means *masked out*, the
    convention ``nn.MultiheadAttention`` expects. Returns ``None`` when ``k``
    covers every token, so the caller skips the mask entirely.
    """
    batch, num_tokens, _ = centers.shape
    if k <= 0 or k >= num_tokens:
        return None

    dist = torch.cdist(centers, centers)
    idx = dist.topk(k, dim=-1, largest=False).indices  # (B, G, k)
    mask = torch.ones(batch, num_tokens, num_tokens, dtype=torch.bool, device=centers.device)
    mask.scatter_(2, idx, False)
    if num_heads > 1:
        mask = mask.repeat_interleave(num_heads, dim=0)
    return mask
