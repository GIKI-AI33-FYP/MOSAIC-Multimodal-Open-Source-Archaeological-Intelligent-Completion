"""Sample-level augmentation.

Transforms operate on the whole sample dict, not on a single cloud. This is not
an aesthetic choice: the partial and complete clouds of a pair must receive the
*same* rotation and scale, or the supervision signal is silently corrupted. Any
per-cloud transform API makes that bug easy to write and hard to notice.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Transform",
    "Compose",
    "RandomRotateZ",
    "RandomRotateSO3",
    "RandomScale",
    "RandomTranslate",
    "Jitter",
    "RandomMirror",
    "build_transforms",
]

# Keys carrying geometry that must be transformed together.
GEOMETRY_KEYS = ("partial", "complete", "coarse")


class Transform:
    """Base class. Subclasses implement :meth:`apply`."""

    def apply(
        self, sample: Dict[str, Any], rng: np.random.Generator
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def __call__(
        self, sample: Dict[str, Any], rng: Optional[np.random.Generator] = None
    ) -> Dict[str, Any]:
        rng = rng if rng is not None else np.random.default_rng()
        return self.apply(sample, rng)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}()"


class Compose(Transform):
    """Chain transforms, threading one RNG through all of them."""

    def __init__(self, transforms: Sequence[Transform]) -> None:
        self.transforms = list(transforms)

    def apply(self, sample, rng):
        for transform in self.transforms:
            sample = transform.apply(sample, rng)
        return sample

    def __len__(self) -> int:
        return len(self.transforms)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class RandomRotateZ(Transform):
    """Rotate about the world up axis.

    The default augmentation for artifacts: a pot has a canonical upright
    orientation and full SO(3) rotation destroys that prior. Use
    :class:`RandomRotateSO3` only when evaluating rotation robustness.
    """

    def __init__(self, probability: float = 1.0) -> None:
        self.probability = float(probability)

    def apply(self, sample, rng):
        if rng.random() > self.probability:
            return sample
        theta = rng.uniform(0.0, 2.0 * np.pi)
        cos, sin = np.cos(theta), np.sin(theta)
        rot = np.array(
            [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        return _apply_matrix(sample, rot)


class RandomRotateSO3(Transform):
    """Uniform random 3D rotation (QR of a gaussian matrix)."""

    def __init__(self, probability: float = 1.0) -> None:
        self.probability = float(probability)

    def apply(self, sample, rng):
        if rng.random() > self.probability:
            return sample
        mat = rng.normal(size=(3, 3))
        q, r = np.linalg.qr(mat)
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        return _apply_matrix(sample, q.astype(np.float32))


class RandomScale(Transform):
    """Isotropic rescaling. Anisotropic scaling is deliberately not offered -
    it would turn a cylindrical vessel into one that never existed."""

    def __init__(self, scale_range: Tuple[float, float] = (0.9, 1.1)) -> None:
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))

    def apply(self, sample, rng):
        factor = float(rng.uniform(*self.scale_range))
        for key in GEOMETRY_KEYS:
            if key in sample and sample[key] is not None:
                sample[key] = (sample[key] * factor).astype(np.float32)
        return sample


class RandomTranslate(Transform):
    """Small rigid shift; keeps the network from latching onto absolute
    position, which it otherwise will when clouds are centred perfectly."""

    def __init__(self, magnitude: float = 0.05) -> None:
        self.magnitude = float(magnitude)

    def apply(self, sample, rng):
        shift = rng.uniform(-self.magnitude, self.magnitude, size=(1, 3)).astype(
            np.float32
        )
        for key in GEOMETRY_KEYS:
            if key in sample and sample[key] is not None:
                sample[key] = (sample[key] + shift).astype(np.float32)
        return sample


class Jitter(Transform):
    """Gaussian noise on the *partial* cloud only.

    Deliberately asymmetric: the input is a noisy scan, the target is the clean
    ground truth. Jittering the target would teach the model to reproduce
    sensor noise.
    """

    def __init__(self, sigma: float = 0.005, clip: float = 0.02) -> None:
        self.sigma = float(sigma)
        self.clip = float(clip)

    def apply(self, sample, rng):
        if "partial" not in sample or sample["partial"] is None:
            return sample
        points = sample["partial"]
        noise = np.clip(
            rng.normal(0.0, self.sigma, points.shape), -self.clip, self.clip
        )
        sample["partial"] = (points + noise).astype(np.float32)
        return sample


class RandomMirror(Transform):
    """Mirror across a vertical plane.

    Valid for the many artifact classes with bilateral or rotational symmetry;
    switch it off for inscribed surfaces, where mirroring produces text that
    reads backwards and would poison a joint 3D+text model.
    """

    def __init__(self, probability: float = 0.5, axes: Sequence[int] = (0, 1)) -> None:
        self.probability = float(probability)
        self.axes = tuple(int(a) for a in axes)

    def apply(self, sample, rng):
        if rng.random() > self.probability:
            return sample
        axis = int(rng.choice(self.axes))
        for key in GEOMETRY_KEYS:
            if key in sample and sample[key] is not None:
                mirrored = sample[key].copy()
                mirrored[:, axis] *= -1.0
                sample[key] = mirrored.astype(np.float32)
        return sample


def _apply_matrix(sample: Dict[str, Any], matrix: np.ndarray) -> Dict[str, Any]:
    for key in GEOMETRY_KEYS:
        if key in sample and sample[key] is not None:
            sample[key] = (sample[key] @ matrix.T).astype(np.float32)
    return sample


_TRANSFORM_REGISTRY = {
    "random_rotate_z": RandomRotateZ,
    "random_rotate_so3": RandomRotateSO3,
    "random_scale": RandomScale,
    "random_translate": RandomTranslate,
    "jitter": Jitter,
    "random_mirror": RandomMirror,
}


def build_transforms(
    specs: Optional[Sequence[Union[str, Dict[str, Any]]]],
) -> Optional[Compose]:
    """Build a :class:`Compose` from a list of names or config blocks.

    ``None`` or an empty list disables augmentation, which is what validation
    and test splits should always use.
    """
    if not specs:
        return None
    built: List[Transform] = []
    for spec in specs:
        if isinstance(spec, Transform):
            built.append(spec)
            continue
        if isinstance(spec, str):
            spec = {"name": spec}
        spec = dict(spec)
        name = spec.pop("name", spec.pop("type", None))
        if name is None:
            raise KeyError(f"Transform config needs a 'name': {spec!r}")
        if name not in _TRANSFORM_REGISTRY:
            raise KeyError(
                f"Unknown transform '{name}'. Available: "
                f"{sorted(_TRANSFORM_REGISTRY)}"
            )
        built.append(_TRANSFORM_REGISTRY[name](**spec))
    return Compose(built)
