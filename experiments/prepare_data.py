"""Bake a directory of meshes into sampled point clouds.

    python experiments/prepare_data.py --input data/raw/smithsonian \
        --output data/processed/smithsonian --n-points 16384

Optional but useful: surface sampling costs seconds per mesh, and doing it
lazily during training wastes GPU time waiting on CPU. Run this once on any
machine (it needs no GPU), then point a ``point_cloud_dir`` dataset at the
output - training nodes then need no trimesh install at all.

Also emits ``manifest.json`` recording point counts and source paths, which is
the dataset-statistics table for the thesis.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.utils.io import (  # noqa: E402
    MESH_EXTENSIONS,
    find_geometry_files,
    load_mesh,
    sample_mesh_surface,
)
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.pointcloud import normalize_unit_sphere  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample meshes into point clouds.")
    parser.add_argument("--input", required=True, help="Directory of meshes.")
    parser.add_argument("--output", required=True, help="Destination directory.")
    parser.add_argument("--n-points", type=int, default=16384)
    parser.add_argument(
        "--method",
        default="area",
        choices=["area", "poisson"],
        help="'poisson' is slower but distributes points more evenly - "
        "noticeably better on thin features like handles and rims.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Store unit-sphere normalised clouds. Off by default so the "
        "original scale stays recoverable for metric-unit reporting.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--extensions", nargs="*", default=list(MESH_EXTENSIONS))
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level, force=True)
    logger = get_logger("prepare_data")

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = find_geometry_files(input_dir, args.extensions, limit=args.limit)
    if not files:
        logger.error("No meshes found under %s (extensions %s)", input_dir, args.extensions)
        return 1
    logger.info("Found %d meshes under %s", len(files), input_dir)

    try:
        from tqdm.auto import tqdm

        iterator = tqdm(files, desc="sampling")
    except ImportError:  # pragma: no cover
        iterator = files

    manifest: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for path in iterator:
        # Mirror the input folder structure so category information survives.
        relative = path.relative_to(input_dir)
        destination = (output_dir / relative).with_suffix(".npy")
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.is_file() and not args.overwrite:
            continue

        try:
            mesh = load_mesh(path)
            points = sample_mesh_surface(
                mesh, args.n_points, seed=abs(hash(str(relative))) % (2**31),
                method=args.method,
            )
            scale = 1.0
            if args.normalize:
                points, _, scale = normalize_unit_sphere(points)

            np.save(destination, points.astype(np.float32))
            manifest.append(
                {
                    "source": str(relative),
                    "output": str(destination.relative_to(output_dir)),
                    "n_points": int(len(points)),
                    "category": relative.parent.name,
                    "original_scale": float(scale),
                    "watertight": bool(getattr(mesh, "is_watertight", False)),
                    "n_faces": int(len(mesh.faces)),
                }
            )
        except Exception as exc:  # noqa: BLE001 - one bad mesh must not stop the batch
            # Museum scan dumps reliably contain a few corrupt or empty files;
            # record them and continue rather than restarting the whole job.
            logger.warning("Failed on %s: %s", relative, exc)
            logger.debug(traceback.format_exc())
            failures.append({"source": str(relative), "error": str(exc)})

    report = {
        "input": str(input_dir),
        "output": str(output_dir),
        "n_points": args.n_points,
        "method": args.method,
        "normalized": bool(args.normalize),
        "n_processed": len(manifest),
        "n_failed": len(failures),
        "items": manifest,
        "failures": failures,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info(
        "Processed %d meshes (%d failed). Manifest: %s",
        len(manifest),
        len(failures),
        output_dir / "manifest.json",
    )
    if manifest:
        categories: Dict[str, int] = {}
        for item in manifest:
            categories[item["category"]] = categories.get(item["category"], 0) + 1
        logger.info("Categories: %s", dict(sorted(categories.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
