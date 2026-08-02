"""Standard completion benchmarks: ShapeNet-55, PCN, Breaking Bad.

These readers assume the datasets are laid out exactly as their authors ship
them, so nothing here needs the files to be present at import time - the tests
exercise the indexing logic against a synthetic mini-copy of each layout.

Why all three:

* **ShapeNet-55** - the benchmark PoinTr reports on. Reproducing their number is
  our correctness check on the whole training stack (FYP-I Week 7-8).
* **PCN** - the older benchmark with *real* paired partial scans from
  back-projected depth maps, not synthesised occlusion.
* **Breaking Bad** - the only public dataset of genuine *fracture* geometry,
  including an archaeology subset. This is the one whose damage process
  actually matches our problem.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from mosaic.data.datasets.base import CompletionDataset
from mosaic.registry import DATASETS
from mosaic.utils.io import load_point_cloud
from mosaic.utils.logging import get_logger

logger = get_logger("data.benchmarks")

__all__ = ["ShapeNet55Dataset", "PCNDataset", "BreakingBadDataset"]


@DATASETS.register("shapenet55", aliases=("shapenet-55", "shapenet_55"))
class ShapeNet55Dataset(CompletionDataset):
    """ShapeNet-55/34 in the layout used by the PoinTr release.

    Expected layout::

        root/
          shapenet_pc/<taxonomy_id>-<model_id>.npy     # 8192 complete points
          ShapeNet-55/train.txt
          ShapeNet-55/test.txt

    The release ships *complete* clouds only; PoinTr crops them on the fly to
    make inputs. We do the same, except through our fragmenter registry, which
    means the same code path serves both this benchmark and real artifacts -
    and lets us report the "which damage process?" ablation on ShapeNet too.
    """

    def __init__(
        self,
        root: Union[str, Path],
        pc_dir: str = "shapenet_pc",
        list_dir: str = "ShapeNet-55",
        categories: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        val_fraction: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.root = Path(root)
        self.pc_dir = self.root / pc_dir

        list_split = "train" if self.split in ("train", "val") else "test"
        list_file = self.root / list_dir / f"{list_split}.txt"
        if not list_file.is_file():
            raise FileNotFoundError(
                f"ShapeNet-55 split file not found: {list_file}. Expected the "
                "PoinTr data layout (shapenet_pc/ + ShapeNet-55/*.txt)."
            )
        with open(list_file, "r", encoding="utf-8") as fh:
            entries = [line.strip() for line in fh if line.strip()]

        if categories:
            wanted = set(categories)
            entries = [e for e in entries if e.split("-")[0] in wanted]

        # The release has no val split; carve a deterministic slice off train
        # so model selection never touches test.
        if self.split in ("train", "val"):
            n_val = max(1, int(len(entries) * val_fraction))
            entries = entries[:-n_val] if self.split == "train" else entries[-n_val:]

        self.entries: List[str] = entries[:limit] if limit else entries
        if not self.entries:
            raise ValueError(
                f"ShapeNet-55 split '{self.split}' is empty "
                f"(categories={categories})."
            )
        logger.info(
            "ShapeNet55Dataset[%s]: %d models from %s",
            self.split,
            len(self.entries),
            self.root,
        )

    def __len__(self) -> int:
        return len(self.entries)

    def _meta(self, index: int) -> Dict[str, Any]:
        entry = self.entries[index]
        taxonomy = entry.split("-")[0]
        return {
            "index": index,
            "id": entry.replace(".npy", ""),
            "category": taxonomy,
            "dataset": "shapenet55",
        }

    def _load_complete(self, index: int) -> np.ndarray:
        name = self.entries[index]
        if not name.endswith(".npy"):
            name = f"{name}.npy"
        return np.load(self.pc_dir / name).astype(np.float32)


@DATASETS.register("pcn")
class PCNDataset(CompletionDataset):
    """PCN benchmark - genuine paired partial/complete scans.

    Expected layout::

        root/
          PCN.json                       # official split file
          train/partial/<cat>/<model>/00.pcd ... 07.pcd
          train/complete/<cat>/<model>.pcd

    Each model has 8 partial views from different camera positions. ``view``
    selects one; ``view='random'`` picks per access, which is the standard
    training-time augmentation.

    The fragmenter is forced off here: these partials are real, and layering
    synthetic damage on top would make the task incomparable with published
    PCN numbers.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split_file: str = "PCN.json",
        categories: Optional[Sequence[str]] = None,
        view: Union[int, str] = "random",
        n_views: int = 8,
        limit: Optional[int] = None,
        **kwargs,
    ) -> None:
        kwargs["fragmenter"] = None  # real pairs; do not synthesise damage
        super().__init__(**kwargs)
        self.root = Path(root)
        self.view = view
        self.n_views = int(n_views)

        split_path = self.root / split_file
        if not split_path.is_file():
            raise FileNotFoundError(f"PCN split file not found: {split_path}")
        with open(split_path, "r", encoding="utf-8") as fh:
            taxonomy = json.load(fh)

        split_key = {"train": "train", "val": "val", "test": "test"}[self.split]
        self.samples: List[Tuple[str, str]] = []
        for entry in taxonomy:
            cat_id = entry.get("taxonomy_id")
            if categories and cat_id not in set(categories):
                continue
            for model_id in entry.get(split_key, []):
                self.samples.append((cat_id, model_id))

        self.samples = self.samples[:limit] if limit else self.samples
        if not self.samples:
            raise ValueError(f"PCN split '{self.split}' is empty.")
        logger.info("PCNDataset[%s]: %d models", self.split, len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def _paths(self, index: int) -> Tuple[Path, Path]:
        cat_id, model_id = self.samples[index]
        base = self.root / self.split
        complete = base / "complete" / cat_id / f"{model_id}.pcd"
        if self.view == "random":
            view_idx = int(np.random.default_rng().integers(self.n_views))
        else:
            view_idx = int(self.view)
        partial = base / "partial" / cat_id / model_id / f"{view_idx:02d}.pcd"
        return partial, complete

    def _meta(self, index: int) -> Dict[str, Any]:
        cat_id, model_id = self.samples[index]
        return {
            "index": index,
            "id": model_id,
            "category": cat_id,
            "dataset": "pcn",
        }

    def _load_complete(self, index: int) -> np.ndarray:
        return load_point_cloud(self._paths(index)[1])

    def _load_partial(self, index: int) -> Optional[np.ndarray]:
        return load_point_cloud(self._paths(index)[0])


@DATASETS.register("breaking_bad")
class BreakingBadDataset(CompletionDataset):
    """Breaking Bad (NeurIPS 2022 D&B) - real fracture geometry.

    Expected layout (as distributed)::

        root/<subset>/<category>/<object_id>/fractured_<k>/piece_<n>.obj

    We reframe reassembly as completion: sample points on each piece, keep a
    random subset of pieces as the "recovered sherds" (the partial input) and
    the union of all pieces as the complete artifact. That is exactly the
    excavation scenario, and unlike our synthetic fragmenter the break surfaces
    are physically simulated rather than assumed.

    Caveat for the thesis: the pieces are stored *in their assembled poses*, so
    this measures completion given correctly-registered fragments. Handling
    unregistered sherds is a pose-estimation problem and is out of Phase 1
    scope - state that explicitly rather than letting a reader assume otherwise.
    """

    def __init__(
        self,
        root: Union[str, Path],
        subset: str = "artifact",
        n_points_per_piece: int = 4096,
        keep_pieces: Union[float, Tuple[float, float]] = (0.3, 0.7),
        split_ratios: Sequence[float] = (0.8, 0.1, 0.1),
        split_seed: int = 0,
        limit: Optional[int] = None,
        **kwargs,
    ) -> None:
        kwargs["fragmenter"] = None  # damage comes from the real fracture data
        super().__init__(**kwargs)
        from mosaic.data.datasets.artifact import deterministic_split

        self.root = Path(root) / subset
        if not self.root.exists():
            raise FileNotFoundError(
                f"Breaking Bad subset not found: {self.root}. Expected "
                "root/<subset>/<category>/<object>/fractured_*/piece_*.obj"
            )
        self.n_points_per_piece = int(n_points_per_piece)
        if isinstance(keep_pieces, (int, float)):
            keep_pieces = (float(keep_pieces), float(keep_pieces))
        self.keep_pieces = (float(keep_pieces[0]), float(keep_pieces[1]))

        # One "sample" is one fracture instance (a directory of pieces).
        fractures = sorted(
            p for p in self.root.glob("*/*/fractured_*") if p.is_dir()
        )
        if not fractures:
            raise FileNotFoundError(f"No fractured_* directories under {self.root}")
        relative = [str(p.relative_to(self.root)) for p in fractures]
        keep = set(deterministic_split(relative, self.split, split_ratios, split_seed))
        self.fractures = [p for p, r in zip(fractures, relative) if r in keep]
        self.fractures = self.fractures[:limit] if limit else self.fractures

        if not self.fractures:
            raise ValueError(f"Breaking Bad split '{self.split}' is empty.")
        logger.info(
            "BreakingBadDataset[%s/%s]: %d fracture instances",
            subset,
            self.split,
            len(self.fractures),
        )

        self._piece_cache: Dict[int, List[np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.fractures)

    def _meta(self, index: int) -> Dict[str, Any]:
        path = self.fractures[index]
        return {
            "index": index,
            "id": f"{path.parent.name}_{path.name}",
            "category": path.parent.parent.name,
            "dataset": "breaking_bad",
        }

    def _pieces(self, index: int) -> List[np.ndarray]:
        if index in self._piece_cache:
            return self._piece_cache[index]

        from mosaic.utils.io import load_mesh, sample_mesh_surface

        piece_files = sorted(self.fractures[index].glob("piece_*.obj"))
        if not piece_files:
            piece_files = sorted(self.fractures[index].glob("*.obj"))
        if not piece_files:
            raise FileNotFoundError(f"No piece meshes in {self.fractures[index]}")

        pieces = []
        for piece_path in piece_files:
            mesh = load_mesh(piece_path)
            pieces.append(
                sample_mesh_surface(mesh, self.n_points_per_piece, seed=index)
            )
        # Bounded cache: fracture instances have up to ~20 pieces and holding
        # every one would exhaust RAM on the full 10k-object subset.
        if len(self._piece_cache) < 256:
            self._piece_cache[index] = pieces
        return pieces

    def _load_complete(self, index: int) -> np.ndarray:
        return np.concatenate(self._pieces(index), axis=0).astype(np.float32)

    def _load_partial(self, index: int) -> Optional[np.ndarray]:
        pieces = self._pieces(index)
        rng = self._rng(index)
        n_keep = max(
            1, int(round(rng.uniform(*self.keep_pieces) * len(pieces)))
        )
        chosen = rng.choice(len(pieces), size=min(n_keep, len(pieces)), replace=False)
        return np.concatenate([pieces[i] for i in chosen], axis=0).astype(np.float32)
