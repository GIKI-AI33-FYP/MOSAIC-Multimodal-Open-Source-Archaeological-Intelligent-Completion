"""Base dataset for point-cloud completion.

Subclasses supply complete artifacts via :meth:`_load_complete`; this class owns
everything that must be identical across data sources - fragmentation,
normalisation, resampling, multi-view rendering and augmentation - so that a
result difference between ShapeNet and Smithsonian is a *data* difference and
not a preprocessing difference.

Every sample is a dict:

===========  ==========================  ===================================
``partial``  ``(n_partial, 3)`` float32  the fragment (model input)
``complete`` ``(n_complete, 3)`` f32     ground truth (supervision target)
``images``   ``(V, 3, H, W)`` float32    optional renders for the image branch
``meta``     dict                        id / category / normalisation params
===========  ==========================  ===================================
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from mosaic.data.fragmentation import Fragmenter, build_fragmenter
from mosaic.data.render import DEFAULT_AZIMUTHS, DEFAULT_ELEVATIONS, render_multiview
from mosaic.data.transforms import Compose, build_transforms
from mosaic.utils.logging import get_logger
from mosaic.utils.pointcloud import normalize_unit_sphere, resample_points

logger = get_logger("data.datasets")

__all__ = ["CompletionDataset", "collate_completion"]


class CompletionDataset(Dataset):
    """Abstract completion dataset with on-the-fly fragmentation."""

    def __init__(
        self,
        split: str = "train",
        n_partial: int = 2048,
        n_complete: int = 8192,
        fragmenter: Union[str, Dict, Fragmenter, None] = "composite",
        transforms: Optional[Sequence] = None,
        render_images: bool = False,
        render: Optional[Dict[str, Any]] = None,
        normalize: str = "unit_sphere",
        seed: int = 0,
        deterministic: Optional[bool] = None,
        fragment_source: str = "complete",
    ) -> None:
        super().__init__()
        self.split = split
        self.n_partial = int(n_partial)
        self.n_complete = int(n_complete)
        self.fragmenter = build_fragmenter(fragmenter)
        self.transforms: Optional[Compose] = (
            transforms if isinstance(transforms, Compose) else build_transforms(transforms)
        )
        self.render_images = bool(render_images)
        self.render_kwargs = dict(render or {})
        self.normalize = normalize
        self.seed = int(seed)
        # Validation and test must be byte-identical run to run, or the ablation
        # table compares models against different fragments.
        self.deterministic = (
            deterministic if deterministic is not None else split != "train"
        )
        if fragment_source not in ("complete", "dense"):
            raise ValueError("fragment_source must be 'complete' or 'dense'")
        self.fragment_source = fragment_source

    # -- subclass API ----------------------------------------------------
    def _load_complete(self, index: int) -> np.ndarray:
        """Return the complete artifact as an ``(N, 3)`` float32 array."""
        raise NotImplementedError

    def _load_partial(self, index: int) -> Optional[np.ndarray]:
        """Return a *real* partial scan if the dataset ships one.

        Datasets with genuine pairs (PCN, Breaking Bad) override this; returning
        ``None`` - the default - means the partial is synthesised by the
        fragmenter. Note the normalisation subtlety handled in
        :meth:`__getitem__`: a real partial must be normalised with the
        *complete* cloud's centroid and scale, never its own, or the model gets
        a free hint about where the missing mass is.
        """
        return None

    def _meta(self, index: int) -> Dict[str, Any]:
        """Per-sample metadata; subclasses add id / category."""
        return {"index": index}

    def __len__(self) -> int:
        raise NotImplementedError

    # -- sample construction ---------------------------------------------
    def _rng(self, index: int) -> np.random.Generator:
        """Per-item RNG.

        Deterministic splits derive the seed from ``(dataset seed, index)`` so
        item ``k`` is always the same fragment. Training draws fresh entropy so
        each epoch sees new damage - the augmentation that matters most here.
        """
        if not self.deterministic:
            return np.random.default_rng()
        digest = hashlib.sha256(f"{self.seed}:{index}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        rng = self._rng(index)

        complete_raw = np.asarray(self._load_complete(index), dtype=np.float32)
        if complete_raw.ndim != 2 or complete_raw.shape[1] < 3:
            raise ValueError(
                f"{type(self).__name__}._load_complete({index}) returned shape "
                f"{complete_raw.shape}; expected (N, >=3)."
            )
        complete_raw = complete_raw[:, :3]

        # Normalise before fragmenting so keep-ratios and hole radii mean the
        # same thing across artifacts of wildly different physical size.
        if self.normalize == "unit_sphere":
            complete_norm, centroid, scale = normalize_unit_sphere(complete_raw)
        elif self.normalize in ("none", None, False):
            complete_norm = complete_raw
            centroid, scale = np.zeros(3, dtype=np.float32), 1.0
        else:
            raise ValueError(f"Unknown normalize mode '{self.normalize}'")

        # Prefer a real partial scan when the dataset has one; otherwise
        # synthesise damage. Fragment on the dense cloud, then resample -
        # fragmenting after downsampling to 2048 makes holes look ragged.
        real_partial = self._load_partial(index)
        if real_partial is not None:
            real_partial = np.asarray(real_partial, dtype=np.float32)[:, :3]
            # Same centroid/scale as the complete cloud - see _load_partial.
            partial_raw = (real_partial - centroid) / scale
            source = "real"
        elif self.fragmenter is not None:
            keep_mask = self.fragmenter(complete_norm, rng)
            partial_raw = complete_norm[keep_mask]
            if len(partial_raw) == 0:  # guard: never emit an empty tensor
                partial_raw = complete_norm
            source = "synthetic"
        else:
            partial_raw = complete_norm
            source = "none"

        partial = resample_points(partial_raw, self.n_partial, rng)
        complete = resample_points(complete_norm, self.n_complete, rng)

        sample: Dict[str, Any] = {"partial": partial, "complete": complete}

        if self.transforms is not None:
            sample = self.transforms(sample, rng)

        images = None
        if self.render_images:
            # Render the *partial* cloud: at inference the complete artifact is
            # exactly what we do not have. Rendering the complete one here would
            # be train/test leakage.
            images = render_multiview(
                sample["partial"],
                elevations=self.render_kwargs.get("elevations", DEFAULT_ELEVATIONS),
                azimuths=self.render_kwargs.get("azimuths", DEFAULT_AZIMUTHS),
                image_size=self.render_kwargs.get("image_size", 224),
                point_radius=self.render_kwargs.get("point_radius", 2),
                mode=self.render_kwargs.get("mode", "depth"),
                background=self.render_kwargs.get("background", 0.0),
            )
            # (V, H, W, 3) -> (V, 3, H, W) to match torch conventions.
            images = np.ascontiguousarray(images.transpose(0, 3, 1, 2))

        meta = self._meta(index)
        meta.update(
            {
                "centroid": np.asarray(centroid, dtype=np.float32),
                "scale": float(scale),
                "n_source_points": int(len(complete_raw)),
                "n_kept": int(len(partial_raw)),
                "keep_ratio": float(len(partial_raw) / max(len(complete_norm), 1)),
                "partial_source": source,
            }
        )

        out: Dict[str, Any] = {
            "partial": torch.from_numpy(np.ascontiguousarray(sample["partial"])).float(),
            "complete": torch.from_numpy(
                np.ascontiguousarray(sample["complete"])
            ).float(),
            "meta": meta,
        }
        if images is not None:
            out["images"] = torch.from_numpy(images).float()
        return out


def collate_completion(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate that stacks tensors and keeps ``meta`` as a plain list.

    The default torch collate tries to stack the metadata dict and chokes on
    the string fields, so every loader in the project uses this one.
    """
    if not batch:
        raise ValueError("collate_completion received an empty batch.")

    out: Dict[str, Any] = {}
    tensor_keys = [
        key
        for key in batch[0]
        if key != "meta" and isinstance(batch[0][key], torch.Tensor)
    ]
    for key in tensor_keys:
        shapes = {tuple(item[key].shape) for item in batch}
        if len(shapes) > 1:
            raise ValueError(
                f"Cannot collate '{key}': inconsistent shapes {sorted(shapes)}. "
                "Fixed point counts are required; check n_partial / n_complete."
            )
        out[key] = torch.stack([item[key] for item in batch], dim=0)

    out["meta"] = [item.get("meta", {}) for item in batch]
    return out
