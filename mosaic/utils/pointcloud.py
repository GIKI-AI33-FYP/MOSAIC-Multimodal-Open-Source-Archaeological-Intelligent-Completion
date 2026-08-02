"""Pure-PyTorch point-cloud primitives.

These deliberately avoid the custom CUDA kernels shipped by PoinTr / PointNet++
(`pointnet2_ops`, `chamfer_distance` extensions). Those kernels are faster but
are a recurring build nightmare on Windows and on Kaggle/Colab image updates,
and they make the codebase impossible to unit-test on CPU. Everything here runs
on CPU and CUDA with no compilation step.

Shape convention: point clouds are ``(B, N, 3)`` batched or ``(N, 3)``
unbatched. Helper ``as_batched`` normalises the two.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch

__all__ = [
    "as_batched",
    "square_distance",
    "index_points",
    "farthest_point_sample",
    "fps_subsample",
    "knn",
    "knn_group",
    "resample_points",
    "normalize_unit_sphere",
    "normalize_unit_cube",
    "denormalize",
    "random_rotate_z",
    "random_rotate_so3",
    "jitter_points",
    "random_scale_translate",
    "bounding_box_diagonal",
    "to_tensor",
]


# ----------------------------------------------------------------------
# shape helpers
# ----------------------------------------------------------------------
def as_batched(points: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return ``(batched_points, was_unbatched)``."""
    if points.dim() == 2:
        return points.unsqueeze(0), True
    if points.dim() == 3:
        return points, False
    raise ValueError(
        f"Expected point cloud of shape (N, 3) or (B, N, 3), got {tuple(points.shape)}"
    )


def to_tensor(
    points: Union[np.ndarray, torch.Tensor],
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert numpy/torch input to a contiguous float tensor."""
    if isinstance(points, np.ndarray):
        tensor = torch.from_numpy(np.ascontiguousarray(points))
    elif isinstance(points, torch.Tensor):
        tensor = points
    else:
        tensor = torch.as_tensor(points)
    return tensor.to(dtype=dtype, device=device)


# ----------------------------------------------------------------------
# distances / gathering
# ----------------------------------------------------------------------
def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Pairwise squared euclidean distance, ``(B, N, M)``.

    Uses ``torch.cdist`` (which picks a numerically stable path) and squares
    the result, rather than the classic ``-2 x y^T`` expansion which loses
    precision in fp16.
    """
    return torch.cdist(src, dst, p=2).pow(2)


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index.

    Parameters
    ----------
    points: ``(B, N, C)``
    idx: ``(B, S)`` or ``(B, S, K)``

    Returns
    -------
    ``(B, S, C)`` or ``(B, S, K, C)``
    """
    batch = points.shape[0]
    channels = points.shape[-1]
    flat_idx = idx.reshape(batch, -1).long()
    gathered = torch.gather(
        points, 1, flat_idx.unsqueeze(-1).expand(-1, -1, channels)
    )
    return gathered.reshape(*idx.shape, channels)


def farthest_point_sample(
    xyz: torch.Tensor, n_samples: int, deterministic: bool = False
) -> torch.Tensor:
    """Farthest point sampling; returns indices ``(B, n_samples)``.

    If ``n_samples > N`` the indices are cycled so downstream shapes stay
    valid (this happens with tiny toy clouds in tests).
    """
    xyz, unbatched = as_batched(xyz)
    batch, num, _ = xyz.shape
    device = xyz.device

    if n_samples >= num:
        idx = torch.arange(num, device=device).repeat(
            (n_samples + num - 1) // num
        )[:n_samples]
        idx = idx.unsqueeze(0).expand(batch, -1).contiguous()
        return idx.squeeze(0) if unbatched else idx

    centroids = torch.zeros(batch, n_samples, dtype=torch.long, device=device)
    distance = torch.full((batch, num), float("inf"), device=device)
    if deterministic:
        farthest = torch.zeros(batch, dtype=torch.long, device=device)
    else:
        farthest = torch.randint(0, num, (batch,), dtype=torch.long, device=device)
    batch_idx = torch.arange(batch, dtype=torch.long, device=device)

    for i in range(n_samples):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest].view(batch, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, dim=-1).indices

    return centroids.squeeze(0) if unbatched else centroids


def fps_subsample(
    xyz: torch.Tensor, n_samples: int, deterministic: bool = False
) -> torch.Tensor:
    """Farthest-point-subsample a cloud, returning points rather than indices."""
    xyz_b, unbatched = as_batched(xyz)
    idx = farthest_point_sample(xyz_b, n_samples, deterministic=deterministic)
    out = index_points(xyz_b, idx)
    return out.squeeze(0) if unbatched else out


def knn(query: torch.Tensor, support: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the ``k`` nearest ``support`` points for each ``query`` point.

    Returns ``(B, Q, k)``. ``k`` is clamped to the number of support points.
    """
    k = min(k, support.shape[1])
    dist = square_distance(query, support)
    return dist.topk(k, dim=-1, largest=False).indices


def knn_group(
    query_xyz: torch.Tensor,
    support_xyz: torch.Tensor,
    k: int,
    features: Optional[torch.Tensor] = None,
    relative: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Group the ``k`` nearest neighbours around each query point.

    Returns ``(grouped_xyz, grouped_features, idx)`` where ``grouped_xyz`` is
    ``(B, Q, k, 3)`` and is expressed relative to the query point when
    ``relative`` is True (standard practice - it makes the local descriptor
    translation invariant).
    """
    idx = knn(query_xyz, support_xyz, k)
    grouped_xyz = index_points(support_xyz, idx)
    if relative:
        grouped_xyz = grouped_xyz - query_xyz.unsqueeze(2)
    grouped_feats = index_points(features, idx) if features is not None else None
    return grouped_xyz, grouped_feats, idx


# ----------------------------------------------------------------------
# resampling / normalisation
# ----------------------------------------------------------------------
def resample_points(
    points: np.ndarray,
    n_points: int,
    rng: Optional[np.random.Generator] = None,
    allow_duplicates: bool = True,
) -> np.ndarray:
    """Resample a ``(N, 3)`` numpy cloud to exactly ``n_points``.

    Downsampling is without replacement; upsampling repeats points (with a tiny
    jitter avoided on purpose so we never invent geometry that was not scanned).
    """
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) array, got {points.shape}")
    rng = rng if rng is not None else np.random.default_rng()
    num = points.shape[0]

    if num == 0:
        raise ValueError("Cannot resample an empty point cloud.")
    if num == n_points:
        return points.copy()
    if num > n_points:
        idx = rng.choice(num, n_points, replace=False)
        return points[idx]
    if not allow_duplicates:
        raise ValueError(
            f"Cloud has {num} points but {n_points} were requested and "
            "allow_duplicates=False."
        )
    # Keep every original point at least once, then top up by sampling.
    extra = rng.choice(num, n_points - num, replace=True)
    idx = np.concatenate([np.arange(num), extra])
    rng.shuffle(idx)
    return points[idx]


def bounding_box_diagonal(points: torch.Tensor) -> torch.Tensor:
    """Length of the axis-aligned bounding box diagonal, ``(B,)``."""
    pts, unbatched = as_batched(points)
    extent = pts.max(dim=1).values - pts.min(dim=1).values
    diag = extent.norm(dim=-1)
    return diag.squeeze(0) if unbatched else diag


def normalize_unit_sphere(
    points: Union[np.ndarray, torch.Tensor],
    center: bool = True,
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], float]:
    """Scale a cloud into the unit sphere.

    Returns ``(normalized, centroid, scale)`` so the transform can be inverted
    for visualisation and for metric reporting in original units.
    """
    is_numpy = isinstance(points, np.ndarray)
    pts = points.astype(np.float64) if is_numpy else points.double()

    if center:
        centroid = pts.mean(axis=0) if is_numpy else pts.mean(dim=0)
    else:
        centroid = (
            np.zeros(pts.shape[-1]) if is_numpy else torch.zeros(pts.shape[-1]).double()
        )
    centered = pts - centroid

    if is_numpy:
        scale = float(np.max(np.linalg.norm(centered, axis=-1)))
    else:
        scale = float(centered.norm(dim=-1).max())
    scale = scale if scale > 1e-12 else 1.0

    normalized = centered / scale
    if is_numpy:
        return normalized.astype(np.float32), np.asarray(centroid, dtype=np.float32), scale
    return normalized.float(), centroid.float(), scale


def normalize_unit_cube(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Scale a cloud into ``[-0.5, 0.5]^3`` (bounding-box normalisation)."""
    pts = points.astype(np.float64)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centroid = (lo + hi) / 2.0
    scale = float(np.max(hi - lo))
    scale = scale if scale > 1e-12 else 1.0
    normalized = (pts - centroid) / scale
    return normalized.astype(np.float32), centroid.astype(np.float32), scale


def denormalize(
    points: Union[np.ndarray, torch.Tensor],
    centroid: Union[np.ndarray, torch.Tensor],
    scale: float,
) -> Union[np.ndarray, torch.Tensor]:
    """Invert :func:`normalize_unit_sphere` / :func:`normalize_unit_cube`."""
    return points * scale + centroid


# ----------------------------------------------------------------------
# augmentation
# ----------------------------------------------------------------------
def random_rotate_z(
    points: np.ndarray, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Random rotation about the up axis (z).

    Upright-preserving: artifacts in a museum scan have a canonical up
    direction, so full SO(3) augmentation is usually the wrong prior.
    """
    rng = rng if rng is not None else np.random.default_rng()
    theta = rng.uniform(0.0, 2.0 * np.pi)
    cos, sin = np.cos(theta), np.sin(theta)
    rot = np.array(
        [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    return points @ rot.T


def random_rotate_so3(
    points: np.ndarray, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Uniform random rotation in SO(3) via QR of a gaussian matrix."""
    rng = rng if rng is not None else np.random.default_rng()
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:  # ensure a rotation, not a reflection
        q[:, 0] *= -1
    return (points @ q.T).astype(np.float32)


def jitter_points(
    points: np.ndarray,
    sigma: float = 0.01,
    clip: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Additive gaussian noise, simulating scanner measurement error."""
    rng = rng if rng is not None else np.random.default_rng()
    noise = np.clip(rng.normal(0.0, sigma, points.shape), -clip, clip)
    return (points + noise).astype(np.float32)


def random_scale_translate(
    points: np.ndarray,
    scale_range: Tuple[float, float] = (0.8, 1.2),
    translate: float = 0.1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Random anisotropic-free scaling plus a small translation."""
    rng = rng if rng is not None else np.random.default_rng()
    scale = rng.uniform(*scale_range)
    shift = rng.uniform(-translate, translate, size=(1, 3))
    return (points * scale + shift).astype(np.float32)
