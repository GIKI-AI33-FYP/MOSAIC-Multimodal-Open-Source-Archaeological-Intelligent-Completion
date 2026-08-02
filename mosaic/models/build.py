"""Model construction from config."""

from __future__ import annotations

from typing import Mapping

import torch.nn as nn

# Importing the sub-packages populates the registries as a side effect.
from mosaic.models import decoder as _decoder  # noqa: F401
from mosaic.models import fusion as _fusion  # noqa: F401
from mosaic.models import geometry as _geometry  # noqa: F401
from mosaic.models import image as _image  # noqa: F401
from mosaic.models.completion import MosaicCompletionModel  # noqa: F401
from mosaic.registry import MODELS
from mosaic.utils.logging import get_logger

logger = get_logger("models.build")

__all__ = ["build_model"]


def build_model(cfg: Mapping) -> nn.Module:
    """Instantiate a model from a ``model`` config block.

    Defaults to ``mosaic_completion`` when no ``name`` is given, since that is
    the only top-level architecture in the project - configs should be spending
    their words on which *components* to use.
    """
    cfg = dict(cfg)
    name = cfg.pop("name", cfg.pop("type", "mosaic_completion"))
    model = MODELS.get(name)(**cfg)

    if hasattr(model, "parameter_summary"):
        summary = model.parameter_summary()
        logger.info(
            "Built model '%s': %.2fM params total, %.2fM trainable "
            "(geo %.2fM | img %.2fM | fusion %.2fM | dec %.2fM)",
            name,
            summary["total"] / 1e6,
            summary["trainable"] / 1e6,
            summary["geometry_encoder"] / 1e6,
            summary["image_encoder"] / 1e6,
            summary["fusion"] / 1e6,
            summary["decoder"] / 1e6,
        )
    return model
