"""Train a MOSAIC completion model.

    python experiments/train.py --config configs/smoke.yaml
    python experiments/train.py --config configs/ablation/d_fusion_cross_attention.yaml
    python experiments/train.py --config configs/base.yaml \
        --set model.fusion.name=concat trainer.epochs=50 output_dir=runs/quick

The resolved config (after inheritance and CLI overrides) is written to the
output directory. That file, not the one on the command line, is the record of
what was actually run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a script from anywhere without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import Config, load_config, save_config  # noqa: E402
from mosaic.data import build_dataloader  # noqa: E402
from mosaic.engine import Evaluator, Trainer  # noqa: E402
from mosaic.losses import build_loss  # noqa: E402
from mosaic.models import build_model  # noqa: E402
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.seed import seed_everything  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a MOSAIC completion model.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        dest="overrides",
        metavar="KEY=VALUE",
        help="Dot-path config overrides, e.g. model.fusion.name=concat",
    )
    parser.add_argument("--output-dir", default=None, help="Override output_dir.")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from.")
    parser.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build everything and run one batch, then exit. Use this to catch "
        "shape/config errors before booking GPU time.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, overrides=args.overrides)

    # Explicit flags win over --set, which wins over the file.
    if args.output_dir:
        cfg.set_path("output_dir", args.output_dir)
    if args.device:
        cfg.set_path("device", args.device)
    if args.epochs is not None:
        cfg.set_path("trainer.epochs", args.epochs)

    output_dir = Path(cfg.get_path("output_dir", "runs/default"))
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(args.log_level, log_file=output_dir / "train.log", force=True)
    logger = get_logger("train")

    seed_everything(
        int(cfg.get_path("seed", 42)), bool(cfg.get_path("deterministic", False))
    )
    save_config(cfg, output_dir / "config.resolved.yaml")
    logger.info("Experiment '%s' -> %s", cfg.get_path("experiment.name", "?"), output_dir)

    # -- data ----------------------------------------------------------
    data_cfg = cfg.get_path("data")
    train_loader = build_dataloader(data_cfg, "train")
    try:
        val_loader = build_dataloader(data_cfg, "val")
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("No validation split (%s); training without one.", exc)
        val_loader = None

    # -- model ---------------------------------------------------------
    model = build_model(cfg.get_path("model"))
    loss_fn = build_loss(cfg.get_path("loss", {}))

    if args.dry_run:
        return _dry_run(model, loss_fn, train_loader, cfg, logger)

    # -- trainer -------------------------------------------------------
    trainer_cfg = dict(cfg.get_path("trainer", {}))
    eval_cfg = dict(cfg.get_path("eval", {}))

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=cfg.to_dict(),
        output_dir=output_dir,
        device=cfg.get_path("device", "auto"),
        optimizer=cfg.get_path("optimizer", {}),
        scheduler=cfg.get_path("scheduler", {}),
        use_images=bool(cfg.get_path("data.render_images", False)),
        wandb_config=cfg.get_path("wandb", {}),
        evaluator=Evaluator(**eval_cfg) if eval_cfg else None,
        **trainer_cfg,
    )

    summary = trainer.fit(resume_from=args.resume)
    logger.info(
        "Done. Best %s = %.4f after %d epochs. Checkpoints in %s",
        summary["monitor"],
        summary["best_metric"],
        summary["epochs_run"],
        output_dir / "checkpoints",
    )
    return 0


def _dry_run(model, loss_fn, train_loader, cfg: Config, logger) -> int:
    """One forward/backward pass, then report shapes and parameter counts."""
    import torch

    from mosaic.engine.trainer import resolve_device

    device = resolve_device(cfg.get_path("device", "auto"))
    model = model.to(device)
    batch = next(iter(train_loader))

    partial = batch["partial"].to(device)
    complete = batch["complete"].to(device)
    images = batch.get("images")
    images = images.to(device) if images is not None else None

    outputs = model(partial, images=images, target=complete)
    loss, logs = loss_fn(outputs, complete)
    loss.backward()

    logger.info("--- dry run ---")
    logger.info("device        : %s", device)
    logger.info("partial       : %s", tuple(partial.shape))
    logger.info("complete      : %s", tuple(complete.shape))
    logger.info("images        : %s", tuple(images.shape) if images is not None else None)
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            logger.info("out[%-10s]: %s", key, tuple(value.shape))
    logger.info("loss terms    : %s", {k: round(v, 5) for k, v in logs.items()})
    if hasattr(model, "parameter_summary"):
        for key, value in model.parameter_summary().items():
            logger.info("params[%-16s]: %.3fM", key, value / 1e6)
    logger.info("--- dry run OK ---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
