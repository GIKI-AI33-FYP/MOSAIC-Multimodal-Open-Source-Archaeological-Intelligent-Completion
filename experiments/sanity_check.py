"""Step 1 verification: load the pretrained PoinTr checkpoint and run
inference on a single sample, to confirm the environment actually works.

Must run on a CUDA GPU machine (see models/geometry/colab_bootstrap.sh) --
pointr_adapted.py will raise PoinTrEnvironmentError with a clear message if
run on CPU, rather than failing confusingly deep inside torch.

Usage:
    python experiments/sanity_check.py --ckpt models/geometry/PoinTr/ckpts/PoinTr_ShapeNet55.pth
    python experiments/sanity_check.py --ckpt <path> --pc path/to/partial_pointcloud.npy
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "geometry"))
import pointr_adapted as pa  # noqa: E402


def synthetic_partial_shape(n_points: int = 1400, seed: int = 0) -> np.ndarray:
    """A deterministic stand-in for a real fractured-object scan: points
    sampled on a unit sphere with one octant removed, so the model has
    genuine missing geometry to complete. Good enough to prove the
    pipeline runs end to end; not a benchmark sample.
    """
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n_points * 3, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    keep = ~((pts[:, 0] > 0) & (pts[:, 1] > 0) & (pts[:, 2] > 0))
    pts = pts[keep]
    return pts[:n_points].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to PoinTr_ShapeNet55.pth")
    parser.add_argument("--pc", default=None, help="Optional .npy (N,3) partial point cloud; else synthetic")
    parser.add_argument("--out", default=None, help="Optional path to save the completed point cloud (.npy)")
    args = parser.parse_args()

    print("== environment report ==")
    report = pa.describe_environment()
    print(json.dumps(report, indent=2))

    if not report["cuda_available"]:
        print(
            "\nSANITY CHECK CANNOT RUN HERE: no CUDA device. "
            "Run this on Colab via models/geometry/colab_bootstrap.sh.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("\n== building model ==")
    cfg = pa.PoinTrModelConfig()  # defaults match the ShapeNet-55 pretrained checkpoint
    model = pa.build_model(cfg)
    print(f"model built: {sum(p.numel() for p in model.parameters()):,} params")

    print(f"\n== loading checkpoint: {args.ckpt} ==")
    meta = pa.load_checkpoint(model, args.ckpt)
    print(f"checkpoint metadata: {meta}")

    partial = np.load(args.pc) if args.pc else synthetic_partial_shape()
    print(f"\n== running inference on partial point cloud, shape={partial.shape} ==")
    result = pa.run_inference(model, partial, n_points=cfg.num_input_points)
    print(f"coarse output shape: {result['coarse'].shape}")
    print(f"fine output shape:   {result['fine'].shape}")

    expected_fold_step = int(round((cfg.num_pred // cfg.num_query) ** 0.5))
    expected_coarse_n = cfg.num_query * 2
    expected_fine_n = cfg.num_query * expected_fold_step * expected_fold_step + cfg.num_input_points
    assert result["coarse"].shape == (expected_coarse_n, 3), result["coarse"].shape
    assert result["fine"].shape == (expected_fine_n, 3), result["fine"].shape
    assert np.isfinite(result["fine"]).all(), "non-finite values in output point cloud"

    if args.out:
        np.save(args.out, result["fine"])
        print(f"saved completed point cloud to {args.out}")

    print("\nSANITY CHECK PASSED")


if __name__ == "__main__":
    main()
