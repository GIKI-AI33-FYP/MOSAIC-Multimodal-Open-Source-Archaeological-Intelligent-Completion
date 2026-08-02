"""Run and score the inscription pipeline on a labelled image set.

    python experiments/run_inscription.py --config configs/inscription.yaml \
        --images data/inscriptions/images --labels data/inscriptions/labels.csv

``labels.csv`` needs two columns: ``filename`` and ``text``. Anything else
(EDH id, provenance, date) is carried through into the report untouched, which
is useful for slicing CER by inscription condition later.

Without ``--labels`` the script runs in prediction-only mode and writes the
transcriptions - which is how you produce candidate labels for manual
correction when building the fine-tuning set.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import load_config  # noqa: E402
from mosaic.inscription import build_inscription_pipeline  # noqa: E402
from mosaic.metrics.text import evaluate_transcriptions  # noqa: E402
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.seed import seed_everything  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MOSAIC inscription pipeline.")
    parser.add_argument("--config", default="configs/inscription.yaml")
    parser.add_argument("--images", required=True, help="Image file or directory.")
    parser.add_argument("--labels", default=None, help="CSV with filename,text columns.")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def load_labels(path: Path) -> Dict[str, str]:
    """Read ``filename -> text``; tolerant of column-name variations."""
    labels: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header row.")

        lowered = {name.lower().strip(): name for name in reader.fieldnames}
        file_col = next(
            (lowered[c] for c in ("filename", "file", "image", "id", "name") if c in lowered),
            None,
        )
        text_col = next(
            (lowered[c] for c in ("text", "transcription", "label", "inscription") if c in lowered),
            None,
        )
        if file_col is None or text_col is None:
            raise ValueError(
                f"{path} needs a filename column and a text column. "
                f"Found: {reader.fieldnames}"
            )
        for row in reader:
            key = str(row[file_col]).strip()
            labels[key] = str(row[text_col] or "")
            # Also index by stem, so labels.csv can omit the extension.
            labels.setdefault(Path(key).stem, str(row[text_col] or ""))
    return labels


def collect_images(path: Path, limit: Optional[int] = None) -> List[Path]:
    if path.is_file():
        return [path]
    files = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return files[:limit] if limit else files


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level, force=True)
    logger = get_logger("inscription")

    cfg = load_config(args.config, overrides=args.overrides)
    seed_everything(int(cfg.get_path("seed", 42)))

    images = collect_images(Path(args.images), args.limit)
    if not images:
        logger.error("No images found at %s", args.images)
        return 1
    logger.info("Running on %d images", len(images))

    pipeline = build_inscription_pipeline(cfg.get_path("inscription", {}))

    labels = load_labels(Path(args.labels)) if args.labels else {}
    predictions: List[Dict[str, str]] = []
    matched: List[Tuple[str, str]] = []

    try:
        from tqdm.auto import tqdm

        iterator = tqdm(images, desc="inscriptions")
    except ImportError:  # pragma: no cover
        iterator = images

    for image_path in iterator:
        result = pipeline.run(image_path)
        entry = {
            "filename": image_path.name,
            "prediction": result.text,
            "n_regions": len(result),
        }
        reference = labels.get(image_path.name, labels.get(image_path.stem))
        if reference is not None:
            entry["reference"] = reference
            matched.append((reference, result.text))
        predictions.append(entry)

    report: Dict[str, object] = {
        "experiment": cfg.get_path("experiment.name", "inscription"),
        "detector": cfg.get_path("inscription.detector.name", "?"),
        "recognizer": cfg.get_path("inscription.recognizer.name", "?"),
        "n_images": len(images),
        "predictions": predictions,
    }

    if matched:
        references = [r for r, _ in matched]
        hypotheses = [h for _, h in matched]
        metrics = evaluate_transcriptions(
            references, hypotheses, normalize=bool(cfg.get_path("metrics.normalize", True))
        )
        metrics["empty_output_rate"] = sum(1 for h in hypotheses if not h.strip()) / len(
            hypotheses
        )
        report["metrics"] = metrics

        logger.info("--- inscription results (%d labelled images) ---", len(matched))
        for key, value in metrics.items():
            logger.info("%-24s %.4f", key, value)
        if metrics["empty_output_rate"] > 0.3:
            logger.warning(
                "%.0f%% of images produced no text at all. That is a *detector* "
                "failure, not a recogniser one - inspect the detected regions "
                "before tuning TrOCR.",
                metrics["empty_output_rate"] * 100,
            )
    else:
        logger.info("No labels supplied - prediction-only mode.")

    output = Path(args.output or Path(cfg.get_path("output_dir", "runs/inscription")) / "results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    logger.info("Report written to %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
