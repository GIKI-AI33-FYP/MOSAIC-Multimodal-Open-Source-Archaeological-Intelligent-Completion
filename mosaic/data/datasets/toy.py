"""Procedurally generated shapes - the project's CPU-runnable smoke dataset.

Purpose, in order of importance:

1. **Tests.** The full suite runs with no downloads and no GPU.
2. **Sanity checks.** A model that cannot overfit 16 toy vases is broken; find
   that out in 30 seconds rather than after a 6-hour ShapeNet run.
3. **Pipeline debugging.** Shape families here (vase, amphora, bowl) are
   deliberately artifact-like, so renders and fragment masks look plausible
   when you eyeball them.

These are *not* a research dataset and no thesis number should come from them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mosaic.data.datasets.base import CompletionDataset
from mosaic.registry import DATASETS

__all__ = ["ToyShapesDataset", "SHAPE_FAMILIES"]

SHAPE_FAMILIES: tuple = (
    "sphere",
    "cube",
    "cylinder",
    "cone",
    "torus",
    "vase",
    "amphora",
    "bowl",
)


@DATASETS.register("toy_shapes", aliases=("toy",))
class ToyShapesDataset(CompletionDataset):
    """Parametric shapes generated on the fly, deterministic per index."""

    def __init__(
        self,
        n_samples: int = 64,
        categories: Optional[Sequence[str]] = None,
        n_source_points: int = 8192,
        **kwargs,
    ) -> None:
        kwargs.setdefault("fragmenter", "composite")
        super().__init__(**kwargs)
        self.n_samples = int(n_samples)
        self.categories: List[str] = list(categories or SHAPE_FAMILIES)
        unknown = set(self.categories) - set(SHAPE_FAMILIES)
        if unknown:
            raise ValueError(
                f"Unknown toy categories {sorted(unknown)}; available: "
                f"{list(SHAPE_FAMILIES)}"
            )
        self.n_source_points = int(n_source_points)

    def __len__(self) -> int:
        return self.n_samples

    def _category(self, index: int) -> str:
        return self.categories[index % len(self.categories)]

    def _meta(self, index: int) -> Dict[str, Any]:
        category = self._category(index)
        return {
            "index": index,
            "id": f"toy_{category}_{index:05d}",
            "category": category,
            "dataset": "toy_shapes",
        }

    def _load_complete(self, index: int) -> np.ndarray:
        # Shape parameters are seeded by index so item k is always the same
        # object, independent of the fragmentation RNG.
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        return generate_shape(self._category(index), self.n_source_points, rng)


# ----------------------------------------------------------------------
# shape generators - all return (N, 3) float32 surface samples
# ----------------------------------------------------------------------
def generate_shape(
    category: str, n_points: int, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    rng = rng if rng is not None else np.random.default_rng()
    generator = _GENERATORS.get(category)
    if generator is None:
        raise ValueError(
            f"Unknown shape '{category}'; available: {sorted(_GENERATORS)}"
        )
    points = generator(n_points, rng)
    return np.ascontiguousarray(points.astype(np.float32))


def _sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform on the sphere: normalised isotropic gaussians."""
    vec = rng.normal(size=(n, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-8)
    radius = rng.uniform(0.8, 1.2)
    return vec * radius


def _cube(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform over the 6 faces (area-weighted -> equal per face)."""
    face = rng.integers(0, 6, size=n)
    uv = rng.uniform(-1.0, 1.0, size=(n, 2))
    points = np.zeros((n, 3))
    for f in range(6):
        axis, sign = f // 2, 1.0 if f % 2 == 0 else -1.0
        sel = face == f
        others = [a for a in range(3) if a != axis]
        points[sel, axis] = sign
        points[sel, others[0]] = uv[sel, 0]
        points[sel, others[1]] = uv[sel, 1]
    return points * rng.uniform(0.6, 1.0)


def _cylinder(n: int, rng: np.random.Generator) -> np.ndarray:
    radius, height = rng.uniform(0.4, 0.8), rng.uniform(1.2, 2.0)
    side_area = 2 * np.pi * radius * height
    cap_area = 2 * np.pi * radius**2
    n_side = int(n * side_area / (side_area + cap_area))

    theta = rng.uniform(0, 2 * np.pi, n_side)
    side = np.stack(
        [
            radius * np.cos(theta),
            radius * np.sin(theta),
            rng.uniform(-height / 2, height / 2, n_side),
        ],
        axis=-1,
    )

    n_cap = n - n_side
    # sqrt for uniform area density on a disk
    r_cap = radius * np.sqrt(rng.uniform(0, 1, n_cap))
    t_cap = rng.uniform(0, 2 * np.pi, n_cap)
    z_cap = np.where(rng.random(n_cap) < 0.5, -height / 2, height / 2)
    caps = np.stack([r_cap * np.cos(t_cap), r_cap * np.sin(t_cap), z_cap], axis=-1)
    return np.concatenate([side, caps], axis=0)


def _cone(n: int, rng: np.random.Generator) -> np.ndarray:
    radius, height = rng.uniform(0.5, 0.9), rng.uniform(1.2, 2.0)
    t = np.sqrt(rng.uniform(0, 1, n))  # area-correct along the slant
    theta = rng.uniform(0, 2 * np.pi, n)
    r = radius * t
    z = height * (1 - t) - height / 2
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)


def _torus(n: int, rng: np.random.Generator) -> np.ndarray:
    major, minor = rng.uniform(0.7, 1.0), rng.uniform(0.2, 0.35)
    # Rejection sampling for correct area density on a torus.
    accepted = []
    while sum(len(a) for a in accepted) < n:
        theta = rng.uniform(0, 2 * np.pi, n)
        phi = rng.uniform(0, 2 * np.pi, n)
        keep = rng.uniform(0, 1, n) < (major + minor * np.cos(phi)) / (major + minor)
        accepted.append(np.stack([theta[keep], phi[keep]], axis=-1))
    angles = np.concatenate(accepted, axis=0)[:n]
    theta, phi = angles[:, 0], angles[:, 1]
    return np.stack(
        [
            (major + minor * np.cos(phi)) * np.cos(theta),
            (major + minor * np.cos(phi)) * np.sin(theta),
            minor * np.sin(phi),
        ],
        axis=-1,
    )


def _surface_of_revolution(n, rng, profile, height, closed_bottom=True):
    """Sample a surface of revolution defined by ``profile(t) -> radius``."""
    t = rng.uniform(0, 1, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    radius = profile(t)
    z = t * height - height / 2
    points = np.stack(
        [radius * np.cos(theta), radius * np.sin(theta), z], axis=-1
    )
    if closed_bottom:
        # Cap the base so the shape is closed - open bottoms make the
        # viewpoint fragmenter behave strangely.
        n_cap = max(n // 20, 1)
        r_base = float(profile(np.zeros(1))[0])
        r_cap = r_base * np.sqrt(rng.uniform(0, 1, n_cap))
        t_cap = rng.uniform(0, 2 * np.pi, n_cap)
        cap = np.stack(
            [
                r_cap * np.cos(t_cap),
                r_cap * np.sin(t_cap),
                np.full(n_cap, -height / 2),
            ],
            axis=-1,
        )
        points = np.concatenate([points[: n - n_cap], cap], axis=0)
    return points


def _vase(n: int, rng: np.random.Generator) -> np.ndarray:
    """Belly-and-neck profile: the archetypal ceramic vessel silhouette."""
    height = rng.uniform(1.4, 2.0)
    belly = rng.uniform(0.45, 0.7)
    neck = rng.uniform(0.15, 0.3)

    def profile(t):
        return neck + (belly - neck) * np.sin(np.pi * np.clip(t, 0, 1) ** 0.75)

    return _surface_of_revolution(n, rng, profile, height)


def _amphora(n: int, rng: np.random.Generator) -> np.ndarray:
    """Vase with a pointed base and a flared rim - Mediterranean transport jar."""
    height = rng.uniform(1.6, 2.2)
    belly = rng.uniform(0.4, 0.6)

    def profile(t):
        t = np.clip(t, 0, 1)
        body = belly * np.sin(np.pi * t**0.6)
        rim = 0.15 * np.exp(-((t - 1.0) ** 2) / 0.005)  # flare near the top
        return np.maximum(body + rim, 0.03)

    return _surface_of_revolution(n, rng, profile, height, closed_bottom=False)


def _bowl(n: int, rng: np.random.Generator) -> np.ndarray:
    """Hemispherical shell, sampled on both inner and outer faces."""
    radius = rng.uniform(0.7, 1.0)
    thickness = rng.uniform(0.03, 0.08)
    vec = rng.normal(size=(n, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-8)
    vec[:, 2] = -np.abs(vec[:, 2])  # lower hemisphere
    inner = rng.random(n) < 0.5
    scale = np.where(inner, radius - thickness, radius)[:, None]
    return vec * scale


_GENERATORS = {
    "sphere": _sphere,
    "cube": _cube,
    "cylinder": _cylinder,
    "cone": _cone,
    "torus": _torus,
    "vase": _vase,
    "amphora": _amphora,
    "bowl": _bowl,
}
