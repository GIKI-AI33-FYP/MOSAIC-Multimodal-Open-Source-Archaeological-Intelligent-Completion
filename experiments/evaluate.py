"""Evaluate a PoinTr checkpoint on a held-out test split: CD-L1, CD-L2, EMD.

Run twice -- once with the original upstream pretrained checkpoint, once
with the fine-tuned one from train.py -- to get a before/after table. Like
train.py, real evaluation of PoinTr needs CUDA; --dummy_model exists only
to smoke-test the metrics/table-formatting plumbing on CPU (see
train.py's module docstring for why this split exists).

Usage:
    # CPU smoke test of the eval loop + table formatting, no GPU needed:
    python experiments/evaluate.py --config configs/pointr_baseline.yaml \\
        --data_dir data/datasets/fragments --dummy_model --device cpu \\
        --before_ckpt experiments/checkpoints/dummy_before.pth \\
        --after_ckpt experiments/checkpoints/dummy_after.pth

    # Real before/after comparison, on a CUDA machine:
    python experiments/evaluate.py --config configs/pointr_baseline.yaml \\
        --data_dir data/datasets/fragments --device cuda \\
        --before_ckpt models/geometry/PoinTr/ckpts/PoinTr_ShapeNet55.pth \\
        --after_ckpt experiments/checkpoints/pointr_finetuned.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "geometry"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "datasets"))

from metrics import chamfer_distance, earth_movers_distance  # noqa: E402
from fragment_dataset import FragmentPairDataset  # noqa: E402
from train import DummyCompletionModel, build_real_model  # noqa: E402


@torch.no_grad()
def evaluate_checkpoint(model, loader, device: str) -> dict:
    # chamfer_distance/earth_movers_distance return a batch-mean scalar, so
    # weight each batch's contribution by its actual size before averaging
    # -- otherwise an uneven last batch (drop_last=False) would be over- or
    # under-counted relative to how many point clouds it actually covers.
    cd_l1_vals, cd_l2_vals, emd_vals, batch_sizes = [], [], [], []
    model.eval()
    for batch in loader:
        partial = batch["partial"].to(device)
        complete = batch["complete"].to(device)
        _, fine = model(partial)

        bs = partial.shape[0]
        batch_sizes.append(bs)
        cd_l1_vals.append(chamfer_distance(fine, complete, norm=1).item())
        cd_l2_vals.append(chamfer_distance(fine, complete, norm=2).item())
        emd_vals.append(earth_movers_distance(fine, complete).item())

    total = max(1, sum(batch_sizes))

    def weighted_mean(vals):
        return sum(v * bs for v, bs in zip(vals, batch_sizes)) / total

    return {
        "CD-L1": weighted_mean(cd_l1_vals),
        "CD-L2": weighted_mean(cd_l2_vals),
        "EMD": weighted_mean(emd_vals),
        "num_samples": total,
    }


def load_model_for_eval(args, config, ckpt_path: str):
    if args.dummy_model:
        model = DummyCompletionModel().to(args.device)
        if ckpt_path and os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=args.device)
            model.load_state_dict(state["model"])
        return model
    return build_real_model(config["geometry_encoder"]["model"], ckpt_path, args.device)


def print_comparison_table(before: dict, after: dict):
    headers = ["Metric", "Before (pretrained)", "After (fine-tuned)", "Delta"]
    rows = []
    for metric in ["CD-L1", "CD-L2", "EMD"]:
        b, a = before[metric], after[metric]
        rows.append([metric, f"{b:.6f}", f"{a:.6f}", f"{a - b:+.6f}"])

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    print(f"\n(evaluated on {before['num_samples']} test samples)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pointr_baseline.yaml")
    parser.add_argument("--data_dir", default="data/datasets/fragments")
    parser.add_argument("--before_ckpt", required=True, help="Original pretrained checkpoint")
    parser.add_argument("--after_ckpt", required=True, help="Fine-tuned checkpoint from train.py")
    parser.add_argument("--dummy_model", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if not args.dummy_model and args.device == "cpu":
        print(
            "ERROR: real PoinTr cannot run on CPU. Use --dummy_model for a CPU plumbing "
            "smoke test, or --device cuda on a GPU machine for a real evaluation.",
            file=sys.stderr,
        )
        sys.exit(1)

    test_ds = FragmentPairDataset(args.data_dir, split="test", train_fraction=config["data"]["train_split"])
    print(f"test set: {len(test_ds)} samples")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    print(f"\n== evaluating BEFORE checkpoint: {args.before_ckpt} ==")
    before_model = load_model_for_eval(args, config, args.before_ckpt)
    before_results = evaluate_checkpoint(before_model, loader, args.device)
    print(before_results)

    print(f"\n== evaluating AFTER checkpoint: {args.after_ckpt} ==")
    after_model = load_model_for_eval(args, config, args.after_ckpt)
    after_results = evaluate_checkpoint(after_model, loader, args.device)
    print(after_results)

    print("\n== before vs after ==")
    print_comparison_table(before_results, after_results)


if __name__ == "__main__":
    main()
