"""MOSAIC - Multimodal Open-Source Archaeological Intelligent Completion.

A config-driven research codebase for the digital reconstruction of fragmented
archaeological artifacts. Every architectural choice (geometry encoder, image
encoder, fusion strategy, generative decoder) is a swappable component selected
by name from a registry, so an ablation row is a one-line config change.

Import policy
-------------
The core (config, data, models, metrics, engine) depends only on
``torch``, ``numpy`` and ``pyyaml``. Heavier or platform-fragile dependencies
(trimesh, open3d, transformers, opencv, wandb) are imported lazily inside the
functions that need them, so the package always imports and the test suite
always runs.
"""

from mosaic.config import Config, load_config, parse_overrides
from mosaic.registry import (
    DATASETS,
    DECODERS,
    FRAGMENTERS,
    FUSIONS,
    GEOMETRY_ENCODERS,
    IMAGE_ENCODERS,
    MODELS,
    Registry,
    TEXT_DETECTORS,
    TEXT_RECOGNIZERS,
)

__version__ = "0.1.0"

__all__ = [
    "Config",
    "load_config",
    "parse_overrides",
    "Registry",
    "DATASETS",
    "DECODERS",
    "FRAGMENTERS",
    "FUSIONS",
    "GEOMETRY_ENCODERS",
    "IMAGE_ENCODERS",
    "MODELS",
    "TEXT_DETECTORS",
    "TEXT_RECOGNIZERS",
    "__version__",
]
