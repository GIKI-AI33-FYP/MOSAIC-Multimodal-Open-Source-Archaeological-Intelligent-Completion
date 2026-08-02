"""Image encoders for the visual branch.

All encoders take ``(B, V, 3, H, W)`` renders (V = number of views) and return
``(B, T, D)`` visual tokens plus an ``out_dim`` property. ``T`` is ``V`` for
pooled encoders and ``V * n_patches`` when patch tokens are requested.

Design note on patch tokens: CLIP's pooled embedding is a *semantic* summary
("this is a vase"). Cross-attention from a geometry token near a broken rim can
do more with *spatial* patch tokens, because it can look up the part of the
image showing that rim. Both are exposed via ``output='pooled'|'patch'`` and
which one wins is an empirical question for the FYP-II ablation, not something
to decide by argument.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mosaic.registry import IMAGE_ENCODERS
from mosaic.utils.logging import get_logger

logger = get_logger("models.image")

__all__ = [
    "NoImageEncoder",
    "SimpleCNNImageEncoder",
    "CLIPImageEncoder",
    "ResNetImageEncoder",
]

# CLIP's training-time normalisation constants. Feeding un-normalised [0, 1]
# images degrades its features noticeably, and it fails silently, so we
# normalise inside the encoder rather than trusting the data pipeline.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _BaseImageEncoder(nn.Module):
    """Common view-flattening and normalisation logic."""

    def __init__(
        self,
        normalize_input: bool = True,
        mean: Sequence[float] = CLIP_MEAN,
        std: Sequence[float] = CLIP_STD,
        image_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.normalize_input = bool(normalize_input)
        self.image_size = image_size
        self.register_buffer(
            "pixel_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "pixel_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False
        )

    def _flatten_views(self, images: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """``(B, V, 3, H, W)`` -> ``(B*V, 3, H, W)`` plus ``(B, V)``."""
        if images.dim() == 4:  # single view supplied as (B, 3, H, W)
            images = images.unsqueeze(1)
        if images.dim() != 5:
            raise ValueError(
                f"Expected images of shape (B, V, 3, H, W), got {tuple(images.shape)}"
            )
        batch, views = images.shape[:2]
        flat = images.reshape(batch * views, *images.shape[2:])

        if self.image_size is not None and flat.shape[-1] != self.image_size:
            flat = F.interpolate(
                flat,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        if self.normalize_input:
            flat = (flat - self.pixel_mean) / self.pixel_std
        return flat, batch, views

    @property
    def out_dim(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError


@IMAGE_ENCODERS.register("none", aliases=("identity", "null"))
class NoImageEncoder(nn.Module):
    """Geometry-only configurations (ablation row A).

    Returns ``None`` so the fusion module receives nothing and the model runs a
    pure-geometry forward pass with no wasted compute.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__()

    @property
    def out_dim(self) -> int:
        return 0

    def forward(self, images: Optional[torch.Tensor] = None) -> None:
        return None


@IMAGE_ENCODERS.register("simple_cnn", aliases=("cnn",))
class SimpleCNNImageEncoder(_BaseImageEncoder):
    """Small trained-from-scratch CNN.

    Two jobs: (a) let the whole multimodal pipeline be tested offline with no
    HuggingFace download, and (b) serve as the "no pretrained features" ablation
    that isolates how much of the image branch's benefit comes from CLIP's
    400M-pair pretraining versus from having pixels at all.
    """

    def __init__(
        self,
        out_dim: int = 256,
        width: int = 32,
        depth: int = 4,
        output: str = "pooled",
        normalize_input: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(normalize_input=normalize_input, **kwargs)
        self._out_dim = int(out_dim)
        if output not in ("pooled", "patch"):
            raise ValueError(f"output must be 'pooled' or 'patch', got {output!r}")
        self.output = output

        layers: list = []
        in_ch = 3
        for i in range(depth):
            out_ch = width * (2**i)
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.GroupNorm(min(8, out_ch), out_ch),
                nn.GELU(),
            ]
            in_ch = out_ch
        self.backbone = nn.Sequential(*layers)
        self.project = nn.Linear(in_ch, self._out_dim)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flat, batch, views = self._flatten_views(images)
        feat = self.backbone(flat)  # (B*V, C, h, w)

        if self.output == "pooled":
            tokens = self.project(feat.mean(dim=(2, 3)))  # (B*V, D)
            return tokens.view(batch, views, self._out_dim)

        bv, ch, h, w = feat.shape
        tokens = self.project(feat.permute(0, 2, 3, 1).reshape(bv, h * w, ch))
        return tokens.reshape(batch, views * h * w, self._out_dim)


@IMAGE_ENCODERS.register("clip", aliases=("clip_vit_b32",))
class CLIPImageEncoder(_BaseImageEncoder):
    """Frozen (or fine-tuned) CLIP vision tower via HuggingFace transformers.

    Loaded lazily on the first forward pass so that constructing a model - in a
    test, or to inspect its config - never triggers a 600 MB download.

    ``frozen=True`` is the FYP-I default. Fine-tuning CLIP on a few thousand
    depth renders is a fast route to catastrophic forgetting; the plan's
    "frozen first, fine-tune later" ordering is right, and ``freeze_until`` lets
    you unfreeze only the last N blocks as a middle ground.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        frozen: bool = True,
        output: str = "pooled",
        freeze_until: Optional[int] = None,
        image_size: int = 224,
        normalize_input: bool = True,
        local_files_only: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            normalize_input=normalize_input,
            mean=CLIP_MEAN,
            std=CLIP_STD,
            image_size=image_size,
            **kwargs,
        )
        if output not in ("pooled", "patch"):
            raise ValueError(f"output must be 'pooled' or 'patch', got {output!r}")
        self.model_name = model_name
        self.frozen = bool(frozen)
        self.output = output
        self.freeze_until = freeze_until
        self.local_files_only = bool(local_files_only)
        self._model: Optional[nn.Module] = None

        # Known dims, so out_dim is available before the weights are fetched -
        # the fusion module needs it at construction time.
        self._known_dims = {
            "openai/clip-vit-base-patch32": (512, 768),
            "openai/clip-vit-base-patch16": (512, 768),
            "openai/clip-vit-large-patch14": (768, 1024),
        }
        projected, hidden = self._known_dims.get(model_name, (512, 768))
        self._out_dim = projected if output == "pooled" else hidden

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self._model is None:
            try:
                from transformers import CLIPVisionModelWithProjection
            except ImportError as exc:  # pragma: no cover - optional dep
                raise ImportError(
                    "CLIPImageEncoder requires transformers: "
                    "pip install transformers"
                ) from exc

            logger.info("Loading CLIP vision tower '%s'", self.model_name)
            model = CLIPVisionModelWithProjection.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
            self._apply_freezing(model)
            self._model = model.to(device)

            # Verify the assumed dims rather than trusting the lookup table.
            actual_hidden = model.config.hidden_size
            actual_proj = model.config.projection_dim
            expected = actual_proj if self.output == "pooled" else actual_hidden
            if expected != self._out_dim:
                raise RuntimeError(
                    f"CLIP '{self.model_name}' has {self.output} dim {expected} but "
                    f"the model was built expecting {self._out_dim}. Rebuild the "
                    "fusion module with the correct vis_dim."
                )
        return self._model

    def _apply_freezing(self, model: nn.Module) -> None:
        if not self.frozen:
            return
        for param in model.parameters():
            param.requires_grad = False
        if self.freeze_until is not None:
            # Unfreeze the top-N encoder blocks: keeps CLIP's general features
            # while letting it adapt to depth-render statistics.
            layers = model.vision_model.encoder.layers
            for layer in layers[-int(self.freeze_until) :]:
                for param in layer.parameters():
                    param.requires_grad = True
            logger.info(
                "CLIP: unfroze the last %d of %d encoder blocks",
                self.freeze_until,
                len(layers),
            )
        model.eval() if self.freeze_until is None else None

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        # A fully frozen tower stays in eval mode so its dropout/LayerNorm
        # behaviour is identical between training and evaluation.
        if self._model is not None and self.frozen and self.freeze_until is None:
            self._model.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flat, batch, views = self._flatten_views(images)
        model = self._ensure_loaded(flat.device)

        context = torch.no_grad() if (self.frozen and self.freeze_until is None) else torch.enable_grad()
        with context:
            outputs = model(pixel_values=flat, output_hidden_states=self.output == "patch")

        if self.output == "pooled":
            tokens = outputs.image_embeds  # (B*V, projection_dim)
            return tokens.view(batch, views, self._out_dim)

        # Drop the CLS token; keep the spatial patch grid.
        hidden = outputs.last_hidden_state[:, 1:, :]  # (B*V, P, hidden)
        return hidden.reshape(batch, views * hidden.shape[1], self._out_dim)


@IMAGE_ENCODERS.register("resnet50", aliases=("resnet",))
class ResNetImageEncoder(_BaseImageEncoder):
    """ImageNet-pretrained ResNet via torchvision.

    The FYP plan lists ResNet-50 as an image-encoder alternative. Keeping it
    makes the "does CLIP's language-aligned pretraining matter, or is any
    pretrained visual feature enough?" comparison a one-line config change.
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        pretrained: bool = True,
        frozen: bool = True,
        output: str = "pooled",
        image_size: int = 224,
        **kwargs,
    ) -> None:
        super().__init__(
            normalize_input=True,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
            image_size=image_size,
            **kwargs,
        )
        if output not in ("pooled", "patch"):
            raise ValueError(f"output must be 'pooled' or 'patch', got {output!r}")
        self.model_name = model_name
        self.pretrained = bool(pretrained)
        self.frozen = bool(frozen)
        self.output = output
        self._out_dim = {"resnet18": 512, "resnet34": 512, "resnet50": 2048}.get(
            model_name, 2048
        )
        self._model: Optional[nn.Module] = None

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self._model is None:
            try:
                import torchvision
            except ImportError as exc:  # pragma: no cover - optional dep
                raise ImportError(
                    "ResNetImageEncoder requires torchvision: pip install torchvision"
                ) from exc

            weights = "DEFAULT" if self.pretrained else None
            backbone = getattr(torchvision.models, self.model_name)(weights=weights)
            # Strip avgpool+fc so we keep the spatial feature map.
            modules = list(backbone.children())[:-2]
            model = nn.Sequential(*modules)
            if self.frozen:
                for param in model.parameters():
                    param.requires_grad = False
                model.eval()
            self._model = model.to(device)
        return self._model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        flat, batch, views = self._flatten_views(images)
        model = self._ensure_loaded(flat.device)

        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context:
            feat = model(flat)  # (B*V, C, h, w)

        if self.output == "pooled":
            return feat.mean(dim=(2, 3)).view(batch, views, self._out_dim)
        bv, ch, h, w = feat.shape
        tokens = feat.permute(0, 2, 3, 1).reshape(bv, h * w, ch)
        return tokens.reshape(batch, views * h * w, self._out_dim)
