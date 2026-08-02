"""Evaluate a trained checkpoint and write a metrics report.

    python experiments/evaluate.py --config runs/xyz/config.resolved.yaml \
        --checkpoint runs/xyz/checkpoints/best.pt --split test

Prefer the *resolved* config from the run directory over the original config
file: it is the record of what actually trained, including CLI overrides.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import load_config  # noqa: E402
from mosaic.data import build_dataloader  # noqa: E402
from mosaic.engine import Evaluator, evaluate_model, load_model_weights  # noqa: E402
from mosaic.engine.trainer import resolve_device  # noqa: E402
from mosaic.models import build_model  # noqa: E402
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.seed import seed_everything  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a MOSAIC checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None, help="Omit to evaluate an untrained model.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default=None, help="Path for the JSON report.")
    parser.add_argument("--emd", action="store_true", help="Also compute Sinkhorn EMD (slow).")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level, force=True)
    logger = get_logger("evaluate")

    cfg = load_config(args.config, overrides=args.overrides)
    seed_everything(int(cfg.get_path("seed", 42)), deterministic=True)

    device = resolve_device(args.device or cfg.get_path("device", "auto"))
    loader = build_dataloader(cfg.get_path("data"), args.split, shuffle=False, drop_last=False)

    model = build_model(cfg.get_path("model"))
    if args.checkpoint:
        load_model_weights(model, args.checkpoint, map_location=device)
    else:
        logger.warning(
            "No --checkpoint given: evaluating a randomly initialised model. "
            "These numbers are a sanity floor, not a result."
        )
    model = model.to(device)

    eval_cfg = dict(cfg.get_path("eval", {}))
    if args.emd:
        eval_cfg["compute_emd"] = True

    results = evaluate_model(
        model,
        loader,
        device=device,
        evaluator=Evaluator(**eval_cfg),
        max_batches=args.max_batches,
        use_images=bool(cfg.get_path("data.render_images", False)),
        progress=True,
    )

    report = {
        "experiment": cfg.get_path("experiment.name", "?"),
        "config": args.config,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "metrics": results,
    }

    logger.info("--- %s [%s] ---", report["experiment"], args.split)
    for key, value in sorted(results.items()):
        if not isinstance(value, dict):
            logger.info("%-24s %.4f", key, value)
    if "per_category" in results:
        logger.info("--- per category (cd_l1_x1000) ---")
        for category, metrics in sorted(results["per_category"].items()):
            logger.info("%-24s %.4f", category, metrics.get("cd_l1_x1000", float("nan")))

    output = Path(
        args.output
        or (Path(args.checkpoint).parent.parent if args.checkpoint else Path("runs"))
        / f"eval_{args.split}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Report written to %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
