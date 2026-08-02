"""Fusion modules (Bushrah's stream). Importing populates ``FUSIONS``."""

from mosaic.models.fusion.modules import (
    ConcatFusion,
    CrossAttentionFusion,
    GatedFusion,
    NoFusion,
)

__all__ = ["NoFusion", "ConcatFusion", "CrossAttentionFusion", "GatedFusion"]
