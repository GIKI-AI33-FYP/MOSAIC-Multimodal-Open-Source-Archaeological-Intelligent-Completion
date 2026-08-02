"""Synthetic fragmentation - MOSAIC's self-supervised data generation engine.

Paired (fragment, complete) archaeological data essentially does not exist at
training scale, so we synthesise the supervision signal: take a complete
artifact, damage it in a controlled way, and ask the model to undo the damage.

The FYP plan specifies Voronoi fracture. We implement that plus four other
occlusion processes, because *how* an object is damaged is a confound the
thesis should measure rather than assume:

===================  ===========================================================
``plane_cut``        Clean planar breaks. Models a pot snapped along a fault.
``voronoi``          Brittle fracture into cells; keep a subset. Closest to a
                     shattered ceramic vessel.
``crop_sphere``      A chunk gouged out of the surface. Models impact damage
                     and erosion pits.
``viewpoint``        Self-occlusion from a single camera (Katz et al. hidden
                     point removal). This is *not* breakage - it is what a
                     single-pass scan of an intact object looks like, and it is
                     the process PCN/ShapeNet benchmarks actually use.
``random_drop``      Uniform random thinning. A deliberately weak control: a
                     model that only improves here has learned denoising, not
                     completion.
``composite``        Samples one of the above per call - our training default.
===================  ===========================================================

Every fragmenter returns a boolean *keep mask* over the input points, so the
caller decides how to resample. Keep ratios are hit by quantile selection
rather than rejection sampling wherever possible, which makes the target ratio
exact instead of approximate.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from mosaic.registry import FRAGMENTERS
from mosaic.utils.logging import get_logger

logger = get_logger("data.fragmentation")

__all__ = [
    "Fragmenter",
    "PlaneCutFragmenter",
    "VoronoiFragmenter",
    "CropSphereFragmenter",
    "ViewpointFragmenter",
    "RandomDropFragmenter",
    "CompositeFragmenter",
    "build_fragmenter",
    "hidden_point_removal",
]

KeepRatio = Union[float, Tuple[float, float], Sequence[float]]


class Fragmenter:
    """Base class: propose a keep mask, retry until the keep ratio is in range.

    Subclasses implement :meth:`_propose`. The retry loop exists because some
    processes (Voronoi, viewpoint) cannot hit an exact ratio analytically; we
    keep the attempt whose ratio is closest to the midpoint of the target band.
    """

    def __init__(
        self,
        keep_ratio: KeepRatio = (0.4, 0.7),
        max_attempts: int = 8,
        min_points: int = 32,
    ) -> None:
        if isinstance(keep_ratio, (int, float)):
            keep_ratio = (float(keep_ratio), float(keep_ratio))
        low, high = float(keep_ratio[0]), float(keep_ratio[1])
        if not 0.0 < low <= high <= 1.0:
            raise ValueError(
                f"keep_ratio must satisfy 0 < low <= high <= 1, got {keep_ratio}"
            )
        self.keep_ratio = (low, high)
        self.max_attempts = int(max_attempts)
        self.min_points = int(min_points)

    # -- API -------------------------------------------------------------
    def _propose(
        self, points: np.ndarray, rng: np.random.Generator, target: float
    ) -> np.ndarray:
        raise NotImplementedError

    def __call__(
        self, points: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected (N, 3) points, got {points.shape}")
        rng = rng if rng is not None else np.random.default_rng()

        low, high = self.keep_ratio
        midpoint = (low + high) / 2.0
        best_mask: Optional[np.ndarray] = None
        best_error = np.inf

        for _ in range(self.max_attempts):
            target = float(rng.uniform(low, high))
            mask = np.asarray(self._propose(points, rng, target), dtype=bool)
            kept = int(mask.sum())
            if kept < self.min_points:
                continue
            ratio = kept / len(points)
            if low <= ratio <= high:
                return mask
            error = abs(ratio - midpoint)
            if error < best_error:
                best_error, best_mask = error, mask

        if best_mask is not None:
            return best_mask

        # Degenerate input (tiny or duplicated cloud): fall back to a random
        # keep so the data loader never hands the model an empty tensor.
        logger.debug(
            "%s could not hit keep_ratio %s in %d attempts; falling back to "
            "random subsampling.",
            type(self).__name__,
            self.keep_ratio,
            self.max_attempts,
        )
        n_keep = max(self.min_points, int(round(midpoint * len(points))))
        n_keep = min(n_keep, len(points))
        mask = np.zeros(len(points), dtype=bool)
        mask[rng.choice(len(points), n_keep, replace=False)] = True
        return mask

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(keep_ratio={self.keep_ratio})"


@FRAGMENTERS.register("plane_cut")
class PlaneCutFragmenter(Fragmenter):
    """Slice with one or more random planes and keep one side.

    The plane offset is chosen as a quantile of the projected coordinates, so a
    single cut hits the target keep ratio exactly regardless of how the points
    are distributed. Multiple cuts split the ratio geometrically across them.
    """

    def __init__(self, n_cuts: Union[int, Tuple[int, int]] = (1, 3), **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_cuts = (n_cuts, n_cuts) if isinstance(n_cuts, int) else tuple(n_cuts)

    def _propose(self, points, rng, target):
        n_cuts = int(rng.integers(self.n_cuts[0], self.n_cuts[1] + 1))
        n_cuts = max(1, n_cuts)
        per_cut_keep = target ** (1.0 / n_cuts)

        mask = np.ones(len(points), dtype=bool)
        for _ in range(n_cuts):
            active = np.flatnonzero(mask)
            if len(active) <= self.min_points:
                break
            normal = _random_unit_vector(rng)
            projection = points[active] @ normal
            offset = np.quantile(projection, per_cut_keep)
            mask[active[projection > offset]] = False
        return mask


@FRAGMENTERS.register("voronoi")
class VoronoiFragmenter(Fragmenter):
    """Brittle fracture: partition into Voronoi cells, keep a subset.

    Seeds are drawn from the surface itself rather than from the bounding box,
    so cells follow the object's mass distribution and no cell comes out empty.
    Cells are accumulated in random order until the target ratio is reached,
    which reproduces the "we recovered 3 of the 7 sherds" situation directly.
    """

    def __init__(
        self,
        n_cells: Union[int, Tuple[int, int]] = (3, 8),
        contiguous: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.n_cells = (n_cells, n_cells) if isinstance(n_cells, int) else tuple(n_cells)
        # contiguous=True grows the kept set from one seed outward (a single
        # large sherd); False picks scattered cells (several disjoint sherds).
        self.contiguous = bool(contiguous)

    def _propose(self, points, rng, target):
        n_cells = int(rng.integers(self.n_cells[0], self.n_cells[1] + 1))
        n_cells = max(2, min(n_cells, len(points)))

        seed_idx = rng.choice(len(points), n_cells, replace=False)
        seeds = points[seed_idx]
        # (N, K) distances -> nearest seed defines the cell membership.
        labels = np.argmin(
            ((points[:, None, :] - seeds[None, :, :]) ** 2).sum(-1), axis=1
        )

        if self.contiguous:
            # Visit cells in order of distance from a random start cell, so the
            # kept fragment is one connected chunk.
            start = int(rng.integers(n_cells))
            order = np.argsort(((seeds - seeds[start]) ** 2).sum(-1))
        else:
            order = rng.permutation(n_cells)

        mask = np.zeros(len(points), dtype=bool)
        n_target = int(round(target * len(points)))
        for cell in order:
            mask |= labels == cell
            if mask.sum() >= n_target:
                break
        return mask


@FRAGMENTERS.register("crop_sphere")
class CropSphereFragmenter(Fragmenter):
    """Gouge out spherical regions - impact damage, erosion, missing rim."""

    def __init__(self, n_holes: Union[int, Tuple[int, int]] = (1, 2), **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_holes = (n_holes, n_holes) if isinstance(n_holes, int) else tuple(n_holes)

    def _propose(self, points, rng, target):
        n_holes = max(1, int(rng.integers(self.n_holes[0], self.n_holes[1] + 1)))
        # Split the removal budget across holes.
        per_hole_remove = (1.0 - target) / n_holes

        mask = np.ones(len(points), dtype=bool)
        for _ in range(n_holes):
            active = np.flatnonzero(mask)
            if len(active) <= self.min_points:
                break
            centre = points[rng.choice(len(points))]
            dist = np.linalg.norm(points[active] - centre, axis=1)
            # Radius = quantile of distances -> removes exactly the budget.
            radius = np.quantile(dist, min(per_hole_remove, 0.99))
            mask[active[dist <= radius]] = False
        return mask


@FRAGMENTERS.register("viewpoint")
class ViewpointFragmenter(Fragmenter):
    """Single-viewpoint self-occlusion (Katz et al. hidden point removal).

    This is the process behind PCN-style benchmarks: the object is intact, but
    only the surface facing the scanner was captured. Keeping it separate from
    the breakage processes lets the thesis report the domain gap between
    "occluded but whole" and "actually broken" - which is precisely the gap
    published completion models were never trained on.
    """

    def __init__(self, radius_factor: float = 100.0, **kwargs) -> None:
        kwargs.setdefault("keep_ratio", (0.25, 0.65))
        super().__init__(**kwargs)
        self.radius_factor = float(radius_factor)

    def _propose(self, points, rng, target):
        direction = _random_unit_vector(rng)
        radius = float(np.linalg.norm(points, axis=1).max()) + 1e-6
        # Place the camera outside the object along a random direction.
        camera = direction * radius * float(rng.uniform(1.5, 3.0))
        visible = hidden_point_removal(points, camera, self.radius_factor)

        mask = np.zeros(len(points), dtype=bool)
        mask[visible] = True
        return mask


@FRAGMENTERS.register("random_drop")
class RandomDropFragmenter(Fragmenter):
    """Uniform random thinning - the control condition, not a realistic damage
    model. A model that improves only here has learned upsampling/denoising."""

    def _propose(self, points, rng, target):
        n_keep = max(self.min_points, int(round(target * len(points))))
        n_keep = min(n_keep, len(points))
        mask = np.zeros(len(points), dtype=bool)
        mask[rng.choice(len(points), n_keep, replace=False)] = True
        return mask


@FRAGMENTERS.register("composite")
class CompositeFragmenter(Fragmenter):
    """Sample one strategy per call from a weighted mixture.

    This is the training default. Mixing damage processes is what stops the
    model from overfitting to a single occlusion prior - the standard failure of
    models trained purely on PCN-style viewpoint occlusion, which fall apart on
    genuinely broken objects.
    """

    def __init__(
        self,
        strategies: Optional[Sequence[Union[str, Dict]]] = None,
        weights: Optional[Sequence[float]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        strategies = strategies or [
            "plane_cut",
            "voronoi",
            "crop_sphere",
            "viewpoint",
        ]
        self.children = [
            build_fragmenter(spec, keep_ratio=self.keep_ratio) for spec in strategies
        ]
        if weights is None:
            weights = [1.0] * len(self.children)
        if len(weights) != len(self.children):
            raise ValueError(
                f"Got {len(weights)} weights for {len(self.children)} strategies."
            )
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Fragmenter weights must sum to a positive value.")
        self.weights = [float(w) / total for w in weights]

    def __call__(self, points, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        child = self.children[int(rng.choice(len(self.children), p=self.weights))]
        return child(points, rng)

    def _propose(self, points, rng, target):  # pragma: no cover - unused
        raise NotImplementedError("CompositeFragmenter overrides __call__ directly.")


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def hidden_point_removal(
    points: np.ndarray, camera: np.ndarray, radius_factor: float = 100.0
) -> np.ndarray:
    """Indices of points visible from ``camera`` (Katz et al., SIGGRAPH 2007).

    Spherical flipping followed by a convex hull: a point is visible iff its
    flipped image lies on the hull of the flipped set together with the camera
    origin. No surface reconstruction required, which is why it works directly
    on raw scans.
    """
    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError as exc:  # pragma: no cover - scipy is a listed dep
        raise ImportError("Viewpoint fragmentation requires scipy.") from exc

    points = np.asarray(points, dtype=np.float64)
    camera = np.asarray(camera, dtype=np.float64).reshape(3)

    relative = points - camera
    norms = np.linalg.norm(relative, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    radius = float(norms.max()) * float(radius_factor)

    flipped = relative + 2.0 * (radius - norms) * relative / norms
    augmented = np.vstack([flipped, np.zeros((1, 3))])

    try:
        hull = ConvexHull(augmented)
    except (QhullError, ValueError):
        # Degenerate (coplanar / duplicated) input - treat everything as visible
        # rather than crashing the data loader.
        return np.arange(len(points))

    vertices = hull.vertices
    return vertices[vertices < len(points)]


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed direction on the unit sphere."""
    vec = rng.normal(size=3)
    norm = np.linalg.norm(vec)
    while norm < 1e-8:  # astronomically unlikely, but cheap to guard
        vec = rng.normal(size=3)
        norm = np.linalg.norm(vec)
    return (vec / norm).astype(np.float64)


def build_fragmenter(
    spec: Union[str, Dict, Fragmenter, None], **defaults
) -> Optional[Fragmenter]:
    """Build a fragmenter from a config block, a name, or pass one through."""
    if spec is None:
        return None
    if isinstance(spec, Fragmenter):
        return spec
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name", spec.pop("type", None))
    if name is None:
        raise KeyError(f"Fragmenter config needs a 'name' key: {spec!r}")
    if name in ("none", "identity"):
        return None
    kwargs = {**defaults, **spec}
    return FRAGMENTERS.get(name)(**kwargs)
