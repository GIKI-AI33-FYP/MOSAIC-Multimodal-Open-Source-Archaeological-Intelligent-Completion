"""Synthetic fragmentation: turn a complete mesh into (partial, complete)
point cloud pairs for training PoinTr-style completion models.

DESIGN NOTE on "Voronoi-based fracture": this does a Voronoi *surface
partition*, not a true CSG mesh cut. A true fracture (as in the Breaking
Bad dataset, built with Blender's cell-fracture / bullet physics) cuts the
mesh into separate watertight sub-meshes and exposes new interior faces at
the break. That needs a boolean-mesh engine (Blender/manifold3d), which is
a large extra dependency this repo doesn't have yet.

What this does instead: densely sample the complete surface, scatter K
random seed points, and assign every sampled point to its nearest seed
(scipy cKDTree) -- literally a Voronoi partition of the point set. A random
subset of the K cells is kept as the "partial" input. This is also, not
coincidentally, how PoinTr's own ShapeNet-55/34 partial point clouds are
generated upstream (random patch/viewpoint removal on the point cloud, not
mesh-level CSG) -- so it's a reasonable match for what the model actually
expects at its input, even though it doesn't render a realistic exposed
fracture face. If exposed-face realism turns out to matter later, swap
this module's core for a manifold3d-based CSG cut without touching
anything downstream (the Dataset class only ever sees the .npz output).

Output format: one .npz per generated sample with:
    partial  : (2048, 3) float32 -- points from the kept fragments
    complete : (2048, 3) float32 -- points from the full surface
    meta     : dict-like (num_fragments_total, num_fragments_kept,
               fraction_kept, source_mesh, seed)
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import trimesh
from scipy.spatial import cKDTree

DENSE_SAMPLE_POINTS = 20000  # surface points sampled before partitioning/downsampling


@dataclass
class FragmentConfig:
    num_points: int = 2048
    min_fragments: int = 8
    max_fragments: int = 16
    keep_fraction_range: tuple = (0.40, 0.70)
    dense_samples: int = DENSE_SAMPLE_POINTS


def _resample_to_n_points(pc: np.ndarray, n_points: int, rng: np.random.Generator) -> np.ndarray:
    """Random tile-and-subsample to exactly n_points (same convention PoinTr
    itself uses -- see models/geometry/pointr_adapted.py -- kept as a small
    standalone copy here rather than importing across the models/ <-> data/
    boundary for a 10-line function)."""
    curr = pc.shape[0]
    need = n_points - curr

    if need < 0:
        return pc[rng.permutation(pc.shape[0])[:n_points]]

    out = pc
    while curr <= need:
        out = np.tile(out, (2, 1))
        need -= curr
        curr *= 2

    choice = rng.permutation(out.shape[0])[:need]
    return np.concatenate([out, out[choice]], axis=0)


def voronoi_fracture(
    mesh: trimesh.Trimesh,
    cfg: FragmentConfig,
    rng: np.random.Generator,
) -> dict:
    """Returns dict with 'partial', 'complete' (both (num_points,3) float32)
    and 'meta' (fragment bookkeeping)."""
    dense_points, _ = trimesh.sample.sample_surface(mesh, cfg.dense_samples)
    dense_points = np.asarray(dense_points, dtype=np.float64)

    num_fragments = int(rng.integers(cfg.min_fragments, cfg.max_fragments + 1))
    # Seeds drawn from the sampled surface itself (not the bounding box) so
    # every Voronoi cell is guaranteed non-empty on a thin/hollow shape.
    seed_idx = rng.choice(dense_points.shape[0], size=num_fragments, replace=False)
    seeds = dense_points[seed_idx]

    tree = cKDTree(seeds)
    _, fragment_id = tree.query(dense_points, k=1)

    keep_fraction = rng.uniform(*cfg.keep_fraction_range)
    fragment_order = rng.permutation(num_fragments)
    fragment_sizes = np.bincount(fragment_id, minlength=num_fragments)
    total_points = fragment_sizes.sum()

    kept_fragments = []
    running = 0
    target = keep_fraction * total_points
    for frag in fragment_order:
        if running >= target and len(kept_fragments) >= 1:
            break
        kept_fragments.append(int(frag))
        running += fragment_sizes[frag]
    kept_fragments = np.array(kept_fragments)

    partial_mask = np.isin(fragment_id, kept_fragments)
    partial_points = dense_points[partial_mask]

    if partial_points.shape[0] < 32:
        # Degenerate draw (tiny sliver kept) -- caller retries with a new seed.
        raise ValueError("kept fragment set too small, retry with different seed")

    complete_out = _resample_to_n_points(dense_points.astype(np.float32), cfg.num_points, rng)
    partial_out = _resample_to_n_points(partial_points.astype(np.float32), cfg.num_points, rng)

    meta = {
        "num_fragments_total": num_fragments,
        "num_fragments_kept": len(kept_fragments),
        "fraction_kept_target": float(keep_fraction),
        "fraction_kept_actual_points": float(partial_points.shape[0] / total_points),
    }
    return {"partial": partial_out, "complete": complete_out, "meta": meta}


def generate_sample(
    mesh_path: str,
    out_path: str,
    cfg: FragmentConfig,
    seed: int,
    max_retries: int = 5,
) -> dict:
    mesh = trimesh.load(mesh_path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{mesh_path} did not load as a single Trimesh (got {type(mesh)})")

    rng = np.random.default_rng(seed)
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            result = voronoi_fracture(mesh, cfg, rng)
            break
        except ValueError as e:
            last_err = e
            continue
    else:
        raise RuntimeError(f"failed to fracture {mesh_path} after {max_retries} retries") from last_err

    result["meta"]["source_mesh"] = os.path.basename(mesh_path)
    result["meta"]["seed"] = seed

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path,
        partial=result["partial"],
        complete=result["complete"],
        meta=json.dumps(result["meta"]),
    )
    return result["meta"]


def procedural_test_meshes() -> dict:
    """A handful of built-in shapes so the pipeline is testable with zero
    downloaded assets (per the task's "even just a few synthetic/procedural
    test shapes" fallback)."""
    return {
        "sphere": trimesh.creation.icosphere(subdivisions=3, radius=1.0),
        "box": trimesh.creation.box(extents=(1.5, 1.0, 0.8)),
        "cylinder": trimesh.creation.cylinder(radius=0.7, height=1.6, sections=32),
        "torus": trimesh.creation.torus(major_radius=1.0, minor_radius=0.35),
        "capsule": trimesh.creation.capsule(radius=0.5, height=1.2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=None, help="Path to a single mesh file")
    parser.add_argument("--mesh_dir", default=None, help="Directory of mesh files to process")
    parser.add_argument(
        "--procedural",
        action="store_true",
        help="Ignore --mesh/--mesh_dir and generate from built-in primitive shapes instead",
    )
    parser.add_argument("--out_dir", default="data/datasets/fragments")
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--samples_per_mesh", type=int, default=1, help="How many fracture draws per mesh")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = FragmentConfig(num_points=args.num_points)

    jobs = []  # list of (name, mesh_path_or_None, mesh_object_or_None)
    if args.procedural:
        for name, mesh in procedural_test_meshes().items():
            jobs.append((name, None, mesh))
    elif args.mesh:
        jobs.append((os.path.splitext(os.path.basename(args.mesh))[0], args.mesh, None))
    elif args.mesh_dir:
        for fname in sorted(os.listdir(args.mesh_dir)):
            if os.path.splitext(fname)[1].lower() in (".obj", ".ply", ".stl", ".off", ".glb"):
                jobs.append((os.path.splitext(fname)[0], os.path.join(args.mesh_dir, fname), None))
    else:
        parser.error("one of --mesh, --mesh_dir, --procedural is required")

    written = []
    for name, mesh_path, mesh_obj in jobs:
        for i in range(args.samples_per_mesh):
            sample_seed = args.seed + hash((name, i)) % 10_000
            out_path = os.path.join(args.out_dir, f"{name}_{i:03d}.npz")

            if mesh_obj is not None:
                rng = np.random.default_rng(sample_seed)
                for attempt in range(5):
                    try:
                        result = voronoi_fracture(mesh_obj, cfg, rng)
                        break
                    except ValueError:
                        continue
                else:
                    print(f"SKIP {name}_{i:03d}: failed to fracture after retries")
                    continue
                result["meta"]["source_mesh"] = name
                result["meta"]["seed"] = sample_seed
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                np.savez(
                    out_path,
                    partial=result["partial"],
                    complete=result["complete"],
                    meta=json.dumps(result["meta"]),
                )
                meta = result["meta"]
            else:
                meta = generate_sample(mesh_path, out_path, cfg, sample_seed)

            written.append(out_path)
            print(f"wrote {out_path}  ({meta['num_fragments_kept']}/{meta['num_fragments_total']} fragments kept)")

    print(f"\n{len(written)} sample(s) written to {args.out_dir}")


if __name__ == "__main__":
    main()
