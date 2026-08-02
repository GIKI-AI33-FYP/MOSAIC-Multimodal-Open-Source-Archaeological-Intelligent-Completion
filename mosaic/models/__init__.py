"""Model components. Importing this package registers every swappable part."""

from mosaic.models.build import build_model
from mosaic.models.completion import MosaicCompletionModel
from mosaic.models.decoder import (
    FoldingDecoder,
    PointDiffusionDecoder,
    TransformerFoldingDecoder,
)
from mosaic.models.fusion import (
    ConcatFusion,
    CrossAttentionFusion,
    GatedFusion,
    NoFusion,
)
from mosaic.models.geometry import PFNetEncoder, PoinTrEncoder, PointNetEncoder
from mosaic.models.image import (
    CLIPImageEncoder,
    NoImageEncoder,
    ResNetImageEncoder,
    SimpleCNNImageEncoder,
)

__all__ = [
    "build_model",
    "MosaicCompletionModel",
    "PoinTrEncoder",
    "PFNetEncoder",
    "PointNetEncoder",
    "NoImageEncoder",
    "SimpleCNNImageEncoder",
    "CLIPImageEncoder",
    "ResNetImageEncoder",
    "NoFusion",
    "ConcatFusion",
    "CrossAttentionFusion",
    "GatedFusion",
    "TransformerFoldingDecoder",
    "FoldingDecoder",
    "PointDiffusionDecoder",
]
