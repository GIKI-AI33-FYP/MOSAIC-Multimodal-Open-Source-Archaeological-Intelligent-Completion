"""The assembled MOSAIC completion model.

Four swappable stages wired together::

    partial cloud --> geometry encoder --.
                                          >-- fusion --> decoder --> complete
    rendered views --> image encoder ----'

Every stage is looked up by name from a registry, so the whole FYP ablation
matrix is expressible in config. Nothing in this file knows what a PoinTr or a
CLIP is - it only knows the contracts.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

from mosaic.registry import DECODERS, FUSIONS, GEOMETRY_ENCODERS, IMAGE_ENCODERS, MODELS
from mosaic.utils.logging import get_logger

logger = get_logger("models.completion")

__all__ = ["MosaicCompletionModel"]


@MODELS.register("mosaic_completion", aliases=("completion", "mosaic"))
class MosaicCompletionModel(nn.Module):
    """Two-branch artifact completion network."""

    def __init__(
        self,
        geometry_encoder: Any = "pointr",
        image_encoder: Any = "none",
        fusion: Any = "none",
        decoder: Any = "transformer",
        embed_dim: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.geometry_encoder = GEOMETRY_ENCODERS.build(geometry_encoder)
        geo_dim = getattr(self.geometry_encoder, "out_dim", embed_dim)
        if geo_dim is None:
            raise AttributeError(
                "Geometry encoder must expose an 'out_dim' property, or "
                "'embed_dim' must be given explicitly."
            )

        self.image_encoder = IMAGE_ENCODERS.build(image_encoder)
        vis_dim = int(getattr(self.image_encoder, "out_dim", 0) or 0)
        self.uses_images = vis_dim > 0

        # Dimensions are injected rather than configured, so a config can never
        # declare a fusion whose vis_dim disagrees with its image encoder.
        self.fusion = FUSIONS.build(fusion, geo_dim=geo_dim, vis_dim=max(vis_dim, 1))
        self.decoder = DECODERS.build(decoder, in_dim=geo_dim)

        self.geo_dim = geo_dim
        self.vis_dim = vis_dim

        fusion_name = _name_of(fusion)
        if fusion_name not in ("none", "identity") and not self.uses_images:
            logger.warning(
                "Fusion '%s' is configured but the image encoder is '%s' "
                "(no visual features). The fusion module will pass geometry "
                "through unchanged - is this the ablation you meant?",
                fusion_name,
                _name_of(image_encoder),
            )

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: Mapping) -> "MosaicCompletionModel":
        """Build from a ``model`` config block."""
        cfg = dict(cfg)
        cfg.pop("name", None)
        cfg.pop("type", None)
        return cls(**cfg)

    def forward(
        self,
        partial: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Complete ``partial``.

        Parameters
        ----------
        partial: ``(B, N, 3)``
        images: ``(B, V, 3, H, W)``, optional. Ignored when the configured
            image encoder is ``none``, and safe to omit at inference even for a
            fusion model - see :class:`~mosaic.models.fusion.modules.NoFusion`.
        target: ``(B, M, 3)``, optional. Only the diffusion decoder consumes it
            (to build its noised training pair); other decoders ignore it.
        """
        if partial.dim() != 3 or partial.shape[-1] != 3:
            raise ValueError(
                f"partial must be (B, N, 3), got {tuple(partial.shape)}"
            )

        encoded = self.geometry_encoder(partial)
        tokens, centers, global_feat = (
            encoded["tokens"],
            encoded["centers"],
            encoded["global"],
        )

        vis_tokens = None
        if self.uses_images and images is not None:
            vis_tokens = self.image_encoder(images)

        fused = self.fusion(tokens, vis_tokens)

        outputs = self.decoder(
            fused, centers, global_feat, target=target, partial=partial
        )
        outputs.setdefault("coarse", outputs["fine"])

        if return_features:
            outputs.update(
                {
                    "geo_tokens": tokens,
                    "fused_tokens": fused,
                    "centers": centers,
                    "global": global_feat,
                }
            )
            if vis_tokens is not None:
                outputs["vis_tokens"] = vis_tokens
        return outputs

    # ------------------------------------------------------------------
    @torch.no_grad()
    def complete(
        self,
        partial: torch.Tensor,
        images: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inference convenience: returns just the dense completed cloud."""
        was_training = self.training
        self.eval()
        try:
            return self.forward(partial, images=images)["fine"]
        finally:
            self.train(was_training)

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Parameter count - report this in the thesis alongside every metric.

        A model that wins by being 4x larger has not demonstrated that its
        architecture is better.
        """
        params = self.parameters()
        if trainable_only:
            params = (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)

    def parameter_summary(self) -> Dict[str, int]:
        """Per-branch parameter counts, for the thesis architecture table."""
        return {
            "geometry_encoder": _count(self.geometry_encoder),
            "image_encoder": _count(self.image_encoder),
            "fusion": _count(self.fusion),
            "decoder": _count(self.decoder),
            "total": _count(self),
            "trainable": self.num_parameters(trainable_only=True),
        }


def _count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _name_of(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Mapping):
        return str(spec.get("name", spec.get("type", "?")))
    return "?"
