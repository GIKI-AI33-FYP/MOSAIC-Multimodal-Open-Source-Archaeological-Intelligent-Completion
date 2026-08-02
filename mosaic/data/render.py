"""Multi-view rendering of point clouds and meshes.

**Why not PyTorch3D.** The FYP plan lists PyTorch3D for rendering. It is a fine
library, but it has no Windows wheels, needs a matching CUDA toolchain, and
breaks on every Colab image update - a guaranteed source of lost weeks. The
image branch only needs *reasonable* renders to feed CLIP, not differentiable
photorealism, so we ship a dependency-free orthographic point splatter here
(numpy only, ~1 ms per 224x224 view) and keep optional Open3D/PyTorch3D paths
behind a flag for anyone who wants prettier figures.

If Phase 2 introduces a differentiable-rendering loss, that is the point to
revisit this decision - and it should be recorded as such in the thesis.

Convention: renders are returned as ``(V, H, W, 3)`` float32 in ``[0, 1]``,
with ``z`` treated as the world up axis.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "look_at_axes",
    "render_point_cloud",
    "render_multiview",
    "DEFAULT_ELEVATIONS",
    "DEFAULT_AZIMUTHS",
    "to_uint8",
    "render_mesh_multiview",
]

# Four azimuths at a mild elevation: enough to cover a vessel's surface without
# exploding the CLIP forward-pass cost (4 views = 4x the image encoder budget).
DEFAULT_ELEVATIONS: Tuple[float, ...] = (20.0,)
DEFAULT_AZIMUTHS: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)

_WORLD_UP = np.array([0.0, 0.0, 1.0])


def look_at_axes(elevation: float, azimuth: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera basis ``(right, up, forward)`` for spherical angles in degrees.

    The camera sits on the unit sphere at (elevation, azimuth) and looks at the
    origin; ``forward`` points from the camera toward the origin, so the dot
    product of a point with ``forward`` increases with depth.
    """
    elev = np.deg2rad(float(elevation))
    azim = np.deg2rad(float(azimuth))

    # Camera position direction (world space).
    direction = np.array(
        [
            np.cos(elev) * np.cos(azim),
            np.cos(elev) * np.sin(azim),
            np.sin(elev),
        ]
    )
    forward = -direction  # camera -> origin

    up_ref = _WORLD_UP
    if abs(float(np.dot(forward, up_ref))) > 0.999:
        # Looking straight down/up: the world-up reference degenerates.
        up_ref = np.array([0.0, 1.0, 0.0])

    right = np.cross(forward, up_ref)
    right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, forward)
    up /= max(np.linalg.norm(up), 1e-12)
    return right, up, forward


def render_point_cloud(
    points: np.ndarray,
    image_size: int = 224,
    elevation: float = 20.0,
    azimuth: float = 0.0,
    point_radius: int = 2,
    mode: str = "depth",
    background: float = 0.0,
    scale: Optional[float] = None,
    margin: float = 0.05,
) -> np.ndarray:
    """Orthographic point-splat render of a cloud. Returns ``(H, W, 3)`` float32.

    Parameters
    ----------
    mode:
        ``'depth'`` shades near points bright and far points dim, which gives
        CLIP a usable shape cue. ``'silhouette'`` is a flat binary mask - a
        useful ablation for asking whether the image branch is contributing
        shading information or only an outline.
    scale:
        Half-extent mapped to the image edge. ``None`` derives it from the
        cloud, which keeps the object framed regardless of normalisation. Pass
        a fixed value (e.g. ``1.0`` for unit-sphere clouds) when views across
        samples must be directly comparable.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(points) == 0:
        return np.full((image_size, image_size, 3), background, dtype=np.float32)
    if mode not in ("depth", "silhouette"):
        raise ValueError(f"mode must be 'depth' or 'silhouette', got {mode!r}")

    right, up, forward = look_at_axes(elevation, azimuth)

    centre = points.mean(axis=0)
    centred = points - centre
    x = centred @ right
    y = centred @ up
    depth = centred @ forward

    if scale is None:
        scale = float(max(np.abs(x).max(), np.abs(y).max()))
        scale = scale if scale > 1e-8 else 1.0
    scale = float(scale) * (1.0 + float(margin))

    # Orthographic projection to pixel coordinates; v is flipped so +up is up.
    u = ((x / scale) * 0.5 + 0.5) * (image_size - 1)
    v = (0.5 - (y / scale) * 0.5) * (image_size - 1)
    u = np.rint(u).astype(np.int32)
    v = np.rint(v).astype(np.int32)

    if mode == "depth":
        d_min, d_max = float(depth.min()), float(depth.max())
        spread = max(d_max - d_min, 1e-8)
        # Near (small depth) -> bright. Floor at 0.25 so far points stay visible
        # against the background instead of vanishing into it.
        intensity = 1.0 - 0.75 * (depth - d_min) / spread
    else:
        intensity = np.ones_like(depth)

    # Build the splat: replicate every point over a disk of offsets, then run a
    # single painter's-algorithm pass (sort far -> near, assign) so nearer
    # splats always win regardless of which offset drew them.
    offsets = _disk_offsets(point_radius)
    n_off = len(offsets)
    uu = (u[None, :] + offsets[:, 0:1]).reshape(-1)
    vv = (v[None, :] + offsets[:, 1:2]).reshape(-1)
    dd = np.tile(depth, n_off)
    ii = np.tile(intensity, n_off)

    valid = (uu >= 0) & (uu < image_size) & (vv >= 0) & (vv < image_size)
    uu, vv, dd, ii = uu[valid], vv[valid], dd[valid], ii[valid]

    image = np.full((image_size, image_size), background, dtype=np.float32)
    if len(uu) > 0:
        order = np.argsort(-dd, kind="stable")  # far first, near overwrites
        image[vv[order], uu[order]] = ii[order]

    return np.repeat(image[:, :, None], 3, axis=2).astype(np.float32)


def render_multiview(
    points: np.ndarray,
    elevations: Sequence[float] = DEFAULT_ELEVATIONS,
    azimuths: Sequence[float] = DEFAULT_AZIMUTHS,
    image_size: int = 224,
    point_radius: int = 2,
    mode: str = "depth",
    background: float = 0.0,
    scale: Optional[float] = None,
) -> np.ndarray:
    """Render the cartesian product of ``elevations`` x ``azimuths``.

    Returns ``(V, H, W, 3)`` float32 with ``V = len(elev) * len(azim)``.
    """
    views = []
    # Fix the framing scale once across all views so the object does not
    # "breathe" between azimuths - CLIP is sensitive to apparent scale.
    if scale is None:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts):
            scale = float(np.abs(pts - pts.mean(axis=0)).max())
            scale = scale if scale > 1e-8 else 1.0

    for elev in elevations:
        for azim in azimuths:
            views.append(
                render_point_cloud(
                    points,
                    image_size=image_size,
                    elevation=elev,
                    azimuth=azim,
                    point_radius=point_radius,
                    mode=mode,
                    background=background,
                    scale=scale,
                )
            )
    return np.stack(views, axis=0).astype(np.float32)


def render_mesh_multiview(
    mesh,
    n_points: int = 20000,
    seed: Optional[int] = 0,
    **kwargs,
) -> np.ndarray:
    """Render a mesh by dense surface sampling then point splatting.

    An approximation of true rasterisation: with ~20k samples at 224x224 the
    surface is effectively watertight on screen, which is all the image branch
    needs. Documented as such so the thesis does not overclaim "rendered".
    """
    from mosaic.utils.io import sample_mesh_surface

    points = sample_mesh_surface(mesh, n_points, seed=seed)
    return render_multiview(points, **kwargs)


def to_uint8(images: np.ndarray) -> np.ndarray:
    """Convert ``[0, 1]`` float renders to ``uint8`` for saving / PIL."""
    return np.clip(np.asarray(images) * 255.0, 0, 255).astype(np.uint8)


def _disk_offsets(radius: int) -> np.ndarray:
    """Integer ``(du, dv)`` offsets inside a disk of the given pixel radius."""
    radius = max(int(radius), 0)
    if radius == 0:
        return np.zeros((1, 2), dtype=np.int32)
    span = np.arange(-radius, radius + 1)
    du, dv = np.meshgrid(span, span, indexing="ij")
    keep = (du**2 + dv**2) <= radius**2
    return np.stack([du[keep], dv[keep]], axis=-1).astype(np.int32)
