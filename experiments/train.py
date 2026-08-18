"""Fine-tune PoinTr on fragment pairs produced by
data/preprocessing/fragment_generator.py.

Real fine-tuning of PoinTr REQUIRES a CUDA GPU -- pointnet2_ops (used
inside the encoder's forward pass) has no CPU kernels, this is not a
"slow on CPU" situation. See models/geometry/pointr_adapted.py's module
docstring.

Because of that, this script separates two concerns that a single
`--device cpu` flag can't honestly cover:
  - `--dummy_model`: swaps in a tiny placeholder network with the same
    (partial_xyz) -> (coarse, fine) contract as PoinTr, so the training
    LOOP ITSELF (dataloading, loss, backward, optimizer step,
    checkpointing) can be verified end-to-end on CPU. It does NOT verify
    anything about PoinTr's actual architecture or trainability.
  - default (no --dummy_model): builds the real PoinTr model via
    pointr_adapted.py, which will raise a clear PoinTrEnvironmentError
    immediately if run without CUDA, rather than pretending to work.

Usage:
    # CPU smoke test of the training loop's plumbing, no GPU needed:
    python experiments/train.py --config configs/pointr_baseline.yaml \\
        --data_dir data/datasets/fragments --dummy_model --device cpu \\
        --epochs 2 --batch_size 2

    # Real fine-tuning, on a CUDA machine (e.g. via colab_bootstrap.sh):
    python experiments/train.py --config configs/pointr_baseline.yaml \\
        --data_dir data/datasets/fragments --device cuda
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "geometry"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "datasets"))

from metrics import chamfer_distance  # noqa: E402
from fragment_dataset import FragmentPairDataset  # noqa: E402


class DummyCompletionModel(nn.Module):
    """NOT PoinTr. A tiny genuinely-trainable stand-in with PoinTr's
    (B,N,3) -> (coarse (B,M,3), fine (B,K,3)) interface, used only to
    exercise the training loop on CPU when no GPU is available. See the
    module docstring above -- do not use this for anything result-bearing.
    """

    def __init__(self, num_coarse: int = 192, num_fine: int = 2048, hidden: int = 128):
        super().__init__()
        self.num_coarse = num_coarse
        self.num_fine = num_fine
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden)
        )
        self.coarse_head = nn.Linear(hidden, num_coarse * 3)
        self.fine_head = nn.Linear(hidden, num_fine * 3)

    def forward(self, xyz: torch.Tensor):
        feat = self.encoder(xyz).max(dim=1).values  # (B, hidden) global feature
        coarse = self.coarse_head(feat).view(-1, self.num_coarse, 3)
        fine = self.fine_head(feat).view(-1, self.num_fine, 3)
        return coarse, fine


def build_real_model(model_cfg: dict, pretrained_ckpt, device: str):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "geometry"))
    import pointr_adapted as pa

    cfg = pa.PoinTrModelConfig(
        name=model_cfg.get("NAME", "PoinTr"),
        num_pred=model_cfg.get("num_pred", 6144),
        num_query=model_cfg.get("num_query", 96),
        knn_layer=model_cfg.get("knn_layer", 1),
        trans_dim=model_cfg.get("trans_dim", 384),
    )
    model = pa.build_model(cfg, device=device)
    if pretrained_ckpt:
        meta = pa.load_checkpoint(model, pretrained_ckpt)
        print(f"loaded pretrained checkpoint, meta={meta}")
    return model


def train(args):
    with open(args.config) as f:
        config = yaml.safe_load(f)

    train_ds = FragmentPairDataset(args.data_dir, split="train", train_fraction=config["data"]["train_split"])
    print(f"train set: {len(train_ds)} samples")
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    if args.dummy_model:
        print("*** using DummyCompletionModel -- verifies the training LOOP only, not PoinTr itself ***")
        model = DummyCompletionModel().to(args.device)
    else:
        model = build_real_model(config["geometry_encoder"]["model"], args.pretrained_ckpt, args.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    os.makedirs(os.path.dirname(args.checkpoint_out), exist_ok=True)
    history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        t0 = time.time()
        for step, batch in enumerate(loader):
            partial = batch["partial"].to(args.device)
            complete = batch["complete"].to(args.device)

            optimizer.zero_grad()
            coarse, fine = model(partial)
            loss_coarse = chamfer_distance(coarse, complete, norm=1)
            loss_fine = chamfer_distance(fine, complete, norm=1)
            loss = loss_coarse + loss_fine
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            if (step + 1) % args.log_every == 0:
                print(f"  epoch {epoch+1} step {step+1}/{len(loader)}  loss={loss.item():.6f}")

        mean_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        history.append(mean_loss)
        print(f"epoch {epoch+1}/{args.epochs}  mean_loss={mean_loss:.6f}  ({time.time()-t0:.1f}s)")

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": args.epochs,
            "metrics": {"final_train_loss": history[-1] if history else None},
        },
        args.checkpoint_out,
    )
    print(f"saved checkpoint to {args.checkpoint_out}")
    print(f"loss history: {history}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pointr_baseline.yaml")
    parser.add_argument("--data_dir", default="data/datasets/fragments")
    parser.add_argument("--pretrained_ckpt", default=None, help="Upstream PoinTr_ShapeNet55.pth to fine-tune from")
    parser.add_argument("--dummy_model", action="store_true", help="CPU-safe loop smoke test, NOT real PoinTr")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--checkpoint_out", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.batch_size is None:
        args.batch_size = config["training"]["batch_size"]
    if args.epochs is None:
        args.epochs = config["training"]["epochs"]
    if args.checkpoint_out is None:
        args.checkpoint_out = config["training"]["checkpoint_out"]

    if not args.dummy_model and args.device == "cpu":
        print(
            "ERROR: real PoinTr cannot run on CPU (pointnet2_ops has no CPU kernels). "
            "Use --dummy_model to smoke-test the training loop on CPU, or --device cuda "
            "on a GPU machine for real fine-tuning.",
            file=sys.stderr,
        )
        sys.exit(1)

    train(args)


if __name__ == "__main__":
    main()
