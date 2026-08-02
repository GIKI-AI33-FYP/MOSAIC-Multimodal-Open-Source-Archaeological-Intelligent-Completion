"""Datasets over directories of real artifact geometry.

Covers the Smithsonian Open Access / Sketchfab / Stanford route from the FYP
plan: point a config at a folder of meshes and get fragment pairs out.

Surface sampling is the expensive step (seconds per mesh), so sampled clouds
are cached to ``.npy`` on first access. With caching on, epoch 2 onward costs
the same as a pre-baked dataset while epoch 1 does the work lazily - no
separate preprocessing run required, though ``experiments/prepare_data.py``
exists for warming the cache up front on a machine with spare CPU.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from mosaic.data.datasets.base import CompletionDataset
from mosaic.registry import DATASETS
from mosaic.utils.io import (
    MESH_EXTENSIONS,
    find_geometry_files,
    load_mesh,
    load_point_cloud,
    sample_mesh_surface,
)
from mosaic.utils.logging import get_logger

logger = get_logger("data.artifact")

__all__ = ["ArtifactMeshDataset", "PointCloudDirDataset", "deterministic_split"]


def deterministic_split(
    items: Sequence,
    split: str,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> List:
    """Split a list into train/val/test reproducibly.

    Hash-based rather than shuffle-based: adding new artifacts to the folder
    later leaves every existing item in the split it was already in, so a test
    set stays a test set for the whole project. A shuffled split would silently
    reshuffle and leak test items into training the moment the folder grows.
    """
    if split == "all":
        return list(items)
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train/val/test/all, got {split!r}")
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be three values summing to 1, got {ratios}")

    train_end = ratios[0]
    val_end = ratios[0] + ratios[1]

    selected = []
    for item in items:
        key = f"{seed}:{item}".encode()
        # Map the hash into [0, 1) and bucket it.
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") / 2**64
        if split == "train" and bucket < train_end:
            selected.append(item)
        elif split == "val" and train_end <= bucket < val_end:
            selected.append(item)
        elif split == "test" and bucket >= val_end:
            selected.append(item)
    return selected


@DATASETS.register("artifact_mesh", aliases=("smithsonian", "mesh_dir"))
class ArtifactMeshDataset(CompletionDataset):
    """Fragment pairs generated from a directory of meshes."""

    def __init__(
        self,
        root: Union[str, Path],
        n_source_points: int = 16384,
        extensions: Sequence[str] = MESH_EXTENSIONS,
        split_ratios: Sequence[float] = (0.8, 0.1, 0.1),
        split_seed: int = 0,
        cache_dir: Optional[Union[str, Path]] = None,
        sample_method: str = "area",
        limit: Optional[int] = None,
        samples_per_mesh: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root)
        self.n_source_points = int(n_source_points)
        self.sample_method = sample_method
        # More than one fragment pair per mesh per epoch, matching the plan's
        # "5-10 pairs each" target without duplicating any geometry on disk.
        self.samples_per_mesh = max(1, int(samples_per_mesh))

        all_files = find_geometry_files(self.root, extensions, limit=limit)
        if not all_files:
            raise FileNotFoundError(
                f"No mesh files with extensions {tuple(extensions)} under {self.root}."
            )
        relative = [str(p.relative_to(self.root)) for p in all_files]
        keep = set(deterministic_split(relative, self.split, split_ratios, split_seed))
        self.files = [p for p, r in zip(all_files, relative) if r in keep]

        if not self.files:
            raise ValueError(
                f"Split '{self.split}' is empty for {self.root} "
                f"({len(all_files)} files, ratios={tuple(split_ratios)}). "
                "With very few meshes, hash-bucketing can starve a split - "
                "either add data or use split='all'."
            )

        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "ArtifactMeshDataset[%s]: %d meshes x %d pairs = %d samples from %s",
            self.split,
            len(self.files),
            self.samples_per_mesh,
            len(self),
            self.root,
        )

    def __len__(self) -> int:
        return len(self.files) * self.samples_per_mesh

    def _file(self, index: int) -> Path:
        return self.files[index // self.samples_per_mesh]

    def _meta(self, index: int) -> Dict[str, Any]:
        path = self._file(index)
        return {
            "index": index,
            "id": path.stem,
            "path": str(path),
            # Parent folder is the category in Smithsonian-style exports.
            "category": path.parent.name,
            "dataset": "artifact_mesh",
        }

    def _cache_path(self, path: Path) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        key = hashlib.sha1(
            f"{path}:{self.n_source_points}:{self.sample_method}".encode()
        ).hexdigest()[:16]
        return self.cache_dir / f"{path.stem}_{key}.npy"

    def _load_complete(self, index: int) -> np.ndarray:
        path = self._file(index)
        cache = self._cache_path(path)
        if cache is not None and cache.is_file():
            return np.load(cache)

        mesh = load_mesh(path)
        # Fixed seed per mesh: the *surface samples* should be stable, while the
        # fragmentation RNG stays free to vary each epoch.
        points = sample_mesh_surface(
            mesh, self.n_source_points, seed=abs(hash(str(path))) % (2**31), method=self.sample_method
        )
        if cache is not None:
            np.save(cache, points)
        return points


@DATASETS.register("point_cloud_dir", aliases=("pcd_dir",))
class PointCloudDirDataset(CompletionDataset):
    """Fragment pairs from a directory of pre-sampled point clouds.

    Use this once ``prepare_data.py`` has baked meshes into ``.npy`` - it skips
    trimesh entirely, so training nodes need no geometry stack installed.
    """

    def __init__(
        self,
        root: Union[str, Path],
        extensions: Sequence[str] = (".npy", ".npz", ".ply", ".xyz", ".pcd"),
        split_ratios: Sequence[float] = (0.8, 0.1, 0.1),
        split_seed: int = 0,
        limit: Optional[int] = None,
        samples_per_cloud: int = 1,
        file_list: Optional[Union[str, Path]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root)
        self.samples_per_cloud = max(1, int(samples_per_cloud))

        if file_list is not None:
            # An explicit list file is the authoritative split when the dataset
            # ships one (ShapeNet-55, PCN); hashing is only the fallback.
            with open(file_list, "r", encoding="utf-8") as fh:
                names = [line.strip() for line in fh if line.strip()]
            self.files = [self.root / name for name in names]
            missing = [p for p in self.files[:50] if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} of the first 50 entries in {file_list} do not "
                    f"exist under {self.root}; first missing: {missing[0]}"
                )
        else:
            all_files = find_geometry_files(self.root, extensions, limit=limit)
            if not all_files:
                raise FileNotFoundError(
                    f"No point cloud files under {self.root} "
                    f"(extensions {tuple(extensions)})."
                )
            relative = [str(p.relative_to(self.root)) for p in all_files]
            keep = set(
                deterministic_split(relative, self.split, split_ratios, split_seed)
            )
            self.files = [p for p, r in zip(all_files, relative) if r in keep]

        if not self.files:
            raise ValueError(f"Split '{self.split}' is empty for {self.root}.")

        logger.info(
            "PointCloudDirDataset[%s]: %d clouds -> %d samples",
            self.split,
            len(self.files),
            len(self),
        )

    def __len__(self) -> int:
        return len(self.files) * self.samples_per_cloud

    def _file(self, index: int) -> Path:
        return self.files[index // self.samples_per_cloud]

    def _meta(self, index: int) -> Dict[str, Any]:
        path = self._file(index)
        return {
            "index": index,
            "id": path.stem,
            "path": str(path),
            "category": path.parent.name,
            "dataset": "point_cloud_dir",
        }

    def _load_complete(self, index: int) -> np.ndarray:
        return load_point_cloud(self._file(index))
