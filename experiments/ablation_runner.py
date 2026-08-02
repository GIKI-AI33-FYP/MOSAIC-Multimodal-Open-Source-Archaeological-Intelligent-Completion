"""Run a set of configs sequentially and emit the thesis results table.

    # Everything under configs/ablation/
    python experiments/ablation_runner.py --configs configs/ablation/*.yaml

    # Or sweep one axis without writing any config files
    python experiments/ablation_runner.py --config configs/base.yaml \
        --sweep model.fusion.name=none,concat,cross_attention,gate

Writes ``results.md`` (paste-ready markdown), ``results.csv`` (for plotting)
and ``results.json`` (everything, including per-category breakdowns).

Runs are sequential by design: on one GPU, two concurrent trainings are slower
than two sequential ones and the memory contention causes OOMs that look like
model bugs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import Config, apply_overrides, load_config, save_config  # noqa: E402
from mosaic.data import build_dataloader  # noqa: E402
from mosaic.engine import Evaluator, Trainer, evaluate_model  # noqa: E402
from mosaic.engine.trainer import resolve_device  # noqa: E402
from mosaic.losses import build_loss  # noqa: E402
from mosaic.models import build_model  # noqa: E402
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.seed import seed_everything  # noqa: E402

logger = get_logger("ablation")

# Columns in the markdown table, in order. Keep this short - a table with 20
# columns communicates nothing.
TABLE_COLUMNS = [
    ("experiment", "Config", "{}"),
    ("geometry_encoder", "Geo", "{}"),
    ("image_encoder", "Image", "{}"),
    ("fusion", "Fusion", "{}"),
    ("decoder", "Decoder", "{}"),
    ("params_m", "Params (M)", "{:.2f}"),
    ("cd_l1_x1000", "CD-L1 x1000 (lower better)", "{:.3f}"),
    ("cd_l2_x1000", "CD-L2 x1000 (lower better)", "{:.3f}"),
    ("f_score@0.01", "F@1% (higher better)", "{:.4f}"),
    ("train_minutes", "Train (min)", "{:.1f}"),
]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a MOSAIC ablation sweep.")
    parser.add_argument("--configs", nargs="*", default=[], help="Config files to run.")
    parser.add_argument("--config", default=None, help="Base config for --sweep.")
    parser.add_argument(
        "--sweep",
        nargs="*",
        default=[],
        metavar="KEY=V1,V2",
        help="Sweep one or more dot-paths over comma-separated values "
        "(cartesian product across multiple --sweep entries).",
    )
    parser.add_argument("--set", nargs="*", default=[], dest="overrides",
                        help="Overrides applied to every run.")
    parser.add_argument("--output-dir", default="runs/ablation")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override for all runs.")
    parser.add_argument("--emd", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip runs whose results.json already exists.")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Record the failure and move on to the next config.")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def build_run_list(args) -> List[Config]:
    """Expand --configs and --sweep into a list of resolved configs."""
    runs: List[Config] = []

    for path in args.configs:
        runs.append(load_config(path, overrides=args.overrides))

    if args.sweep:
        if not args.config:
            raise ValueError("--sweep requires --config to supply the base config.")
        base = load_config(args.config, overrides=args.overrides)

        axes: List[List[tuple]] = []
        for entry in args.sweep:
            if "=" not in entry:
                raise ValueError(f"Malformed --sweep entry '{entry}'; use key=v1,v2")
            key, _, values = entry.partition("=")
            import yaml

            axes.append([(key.strip(), yaml.safe_load(v)) for v in values.split(",")])

        import itertools

        for combo in itertools.product(*axes):
            cfg = apply_overrides(base, {k: v for k, v in combo})
            suffix = "_".join(f"{k.split('.')[-1]}-{v}" for k, v in combo)
            cfg.set_path("experiment.name", f"{base.get_path('experiment.name', 'sweep')}_{suffix}")
            cfg.set_path("output_dir", str(Path(args.output_dir) / suffix))
            runs.append(cfg)

    if not runs:
        raise ValueError("Nothing to run: pass --configs and/or --config + --sweep.")
    return runs


def run_one(cfg: Config, args) -> Dict[str, Any]:
    """Train and evaluate one configuration."""
    name = str(cfg.get_path("experiment.name", "unnamed"))
    output_dir = Path(cfg.get_path("output_dir", Path(args.output_dir) / name))
    output_dir.mkdir(parents=True, exist_ok=True)

    result_path = output_dir / "results.json"
    if args.skip_existing and result_path.is_file():
        logger.info("Skipping '%s' - results.json already exists.", name)
        with open(result_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    if args.device:
        cfg.set_path("device", args.device)
    if args.epochs is not None:
        cfg.set_path("trainer.epochs", args.epochs)

    logger.info("=" * 72)
    logger.info("RUN: %s -> %s", name, output_dir)
    logger.info("=" * 72)

    seed_everything(int(cfg.get_path("seed", 42)), bool(cfg.get_path("deterministic", False)))
    save_config(cfg, output_dir / "config.resolved.yaml")

    data_cfg = cfg.get_path("data")
    train_loader = build_dataloader(data_cfg, "train")
    val_loader = build_dataloader(data_cfg, "val")

    model = build_model(cfg.get_path("model"))
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    eval_cfg = dict(cfg.get_path("eval", {}))
    if args.emd:
        eval_cfg["compute_emd"] = True

    start = time.time()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=build_loss(cfg.get_path("loss", {})),
        config=cfg.to_dict(),
        output_dir=output_dir,
        device=cfg.get_path("device", "auto"),
        optimizer=cfg.get_path("optimizer", {}),
        scheduler=cfg.get_path("scheduler", {}),
        use_images=bool(cfg.get_path("data.render_images", False)),
        wandb_config=cfg.get_path("wandb", {}),
        evaluator=Evaluator(**eval_cfg),
        **dict(cfg.get_path("trainer", {})),
    )
    summary = trainer.fit()
    train_minutes = (time.time() - start) / 60.0

    # Always evaluate the *best* checkpoint, not the final one, or the table
    # silently compares "model after N epochs" rather than "best model".
    best = output_dir / "checkpoints" / "best.pt"
    if best.is_file():
        from mosaic.engine import load_model_weights

        load_model_weights(model, best, map_location=trainer.device)

    test_loader = build_dataloader(data_cfg, args.split, shuffle=False, drop_last=False)
    metrics = evaluate_model(
        model,
        test_loader,
        device=trainer.device,
        evaluator=Evaluator(**eval_cfg),
        use_images=bool(cfg.get_path("data.render_images", False)),
    )

    record: Dict[str, Any] = {
        "experiment": name,
        "output_dir": str(output_dir),
        "geometry_encoder": _component(cfg, "geometry_encoder"),
        "image_encoder": _component(cfg, "image_encoder"),
        "fusion": _component(cfg, "fusion"),
        "decoder": _component(cfg, "decoder"),
        "params_m": params_m,
        "train_minutes": train_minutes,
        "epochs_run": summary["epochs_run"],
        "best_val_metric": summary["best_metric"],
        "split": args.split,
        **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
        "per_category": metrics.get("per_category", {}),
    }
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return record


def _component(cfg: Config, key: str) -> str:
    value = cfg.get_path(f"model.{key}", "?")
    if isinstance(value, str):
        return value
    return str(value.get("name", "?"))


def write_reports(records: List[Dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)

    scalar_keys: List[str] = []
    for record in records:
        for key, value in record.items():
            if not isinstance(value, dict) and key not in scalar_keys:
                scalar_keys.append(key)
    with open(output_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=scalar_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    header = "| " + " | ".join(label for _, label, _ in TABLE_COLUMNS) + " |"
    divider = "|" + "|".join("---" for _ in TABLE_COLUMNS) + "|"
    lines = [header, divider]
    for record in records:
        cells = []
        for key, _, fmt in TABLE_COLUMNS:
            value = record.get(key)
            if value is None:
                cells.append("-")
            elif isinstance(value, str):
                cells.append(value)
            else:
                try:
                    cells.append(fmt.format(value))
                except (ValueError, TypeError):
                    cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    failed = [r for r in records if r.get("error")]
    if failed:
        lines.append("")
        lines.append("**Failed runs**")
        for record in failed:
            lines.append(f"- `{record['experiment']}`: {record['error']}")

    text = "\n".join(lines) + "\n"
    with open(output_dir / "results.md", "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_level, log_file=output_dir / "ablation.log", force=True)

    runs = build_run_list(args)
    logger.info("Ablation: %d configurations queued.", len(runs))

    records: List[Dict[str, Any]] = []
    for i, cfg in enumerate(runs, start=1):
        name = str(cfg.get_path("experiment.name", f"run_{i}"))
        logger.info("[%d/%d] %s", i, len(runs), name)
        try:
            records.append(run_one(cfg, args))
        except Exception as exc:  # noqa: BLE001 - we want the sweep to survive
            logger.error("Run '%s' failed: %s", name, exc)
            logger.debug(traceback.format_exc())
            records.append({"experiment": name, "error": str(exc)})
            if not args.continue_on_error:
                write_reports(records, output_dir)
                raise
        # Write after every run: a sweep that dies at hour 5 should not lose
        # the four results it already has.
        write_reports(records, output_dir)

    logger.info("Ablation complete. Reports in %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
