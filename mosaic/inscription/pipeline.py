"""End-to-end inscription pipeline: image -> regions -> crops -> transliteration.

Both stages are registry-driven, so the detector x recogniser grid in the FYP
plan (CRAFT vs SAM, TrOCR vs Tesseract) is a config sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from mosaic.inscription.detectors import TextRegion
from mosaic.metrics.text import evaluate_transcriptions
from mosaic.registry import TEXT_DETECTORS, TEXT_RECOGNIZERS
from mosaic.utils.logging import get_logger

logger = get_logger("inscription.pipeline")

__all__ = ["InscriptionResult", "InscriptionPipeline", "build_inscription_pipeline"]


@dataclass
class InscriptionResult:
    """Everything the pipeline produced for one image."""

    text: str
    regions: List[TextRegion] = field(default_factory=list)
    region_texts: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "regions": [r.to_dict() for r in self.regions],
            "region_texts": list(self.region_texts),
            "meta": dict(self.meta),
        }

    def __len__(self) -> int:
        return len(self.regions)


class InscriptionPipeline:
    """Detector + recogniser, with reading-order assembly."""

    def __init__(
        self,
        detector: Any = "mser",
        recognizer: Any = "echo",
        crop_padding: int = 4,
        reading_order: str = "reading",
        join: str = " ",
        min_region_score: float = 0.0,
        detect_only: bool = False,
    ) -> None:
        self.detector = (
            detector
            if hasattr(detector, "detect")
            else TEXT_DETECTORS.build(detector)
        )
        self.recognizer = (
            recognizer
            if hasattr(recognizer, "recognize")
            else TEXT_RECOGNIZERS.build(recognizer)
        )
        self.crop_padding = int(crop_padding)
        if reading_order not in ("reading", "score", "none"):
            raise ValueError("reading_order must be 'reading', 'score' or 'none'")
        self.reading_order = reading_order
        self.join = join
        self.min_region_score = float(min_region_score)
        self.detect_only = bool(detect_only)

    def __call__(self, image: Union[np.ndarray, str, Path]) -> InscriptionResult:
        return self.run(image)

    def run(self, image: Union[np.ndarray, str, Path]) -> InscriptionResult:
        """Detect, crop, recognise, assemble."""
        array = _load_image(image)
        regions = [
            r for r in self.detector(array) if r.score >= self.min_region_score
        ]

        if self.reading_order == "reading":
            regions = _sort_reading_order(regions)
        elif self.reading_order == "score":
            regions.sort(key=lambda r: r.score, reverse=True)

        if not regions:
            return InscriptionResult(
                text="",
                meta={"n_regions": 0, "note": "no text regions detected"},
            )

        if self.detect_only:
            return InscriptionResult(
                text="", regions=regions, meta={"n_regions": len(regions)}
            )

        crops = [r.crop(array, padding=self.crop_padding) for r in regions]
        texts = self.recognizer.recognize_batch(crops)
        # Blank recognitions are dropped from the joined text but kept in
        # region_texts, so a failed crop stays visible in the diagnostics.
        combined = self.join.join(t.strip() for t in texts if t and t.strip())

        return InscriptionResult(
            text=combined,
            regions=regions,
            region_texts=list(texts),
            meta={
                "n_regions": len(regions),
                "detector": type(self.detector).__name__,
                "recognizer": type(self.recognizer).__name__,
            },
        )

    def run_batch(
        self, images: Sequence[Union[np.ndarray, str, Path]]
    ) -> List[InscriptionResult]:
        return [self.run(image) for image in images]

    def evaluate(
        self,
        images: Sequence[Union[np.ndarray, str, Path]],
        references: Sequence[str],
        normalize: bool = True,
    ) -> Dict[str, Any]:
        """Run the pipeline over a labelled set and report CER/WER."""
        if len(images) != len(references):
            raise ValueError(
                f"Got {len(images)} images but {len(references)} references."
            )
        results = self.run_batch(images)
        hypotheses = [r.text for r in results]
        metrics = evaluate_transcriptions(references, hypotheses, normalize=normalize)
        metrics["mean_regions_per_image"] = (
            sum(len(r) for r in results) / max(len(results), 1)
        )
        # A high empty-output rate points at the *detector*, while a high CER
        # with regions found points at the *recogniser*. Separating the two is
        # the difference between a useful error analysis and a shrug.
        metrics["empty_output_rate"] = sum(
            1 for h in hypotheses if not h.strip()
        ) / max(len(hypotheses), 1)
        return {"metrics": metrics, "predictions": hypotheses, "results": results}


def build_inscription_pipeline(cfg: Optional[Mapping] = None) -> InscriptionPipeline:
    """Build the pipeline from an ``inscription`` config block."""
    cfg = dict(cfg or {})
    cfg.pop("name", None)
    cfg.pop("type", None)
    return InscriptionPipeline(**cfg)


# ----------------------------------------------------------------------
def _load_image(image: Union[np.ndarray, str, Path]) -> np.ndarray:
    if isinstance(image, (str, Path)):
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover - listed dep
            raise ImportError("Loading images from a path requires Pillow.") from exc
        return np.asarray(Image.open(image).convert("RGB"))
    return np.asarray(image)


def _sort_reading_order(
    regions: Sequence[TextRegion], line_tolerance: float = 0.5
) -> List[TextRegion]:
    """Sort top-to-bottom then left-to-right, grouping into lines first.

    Naive ``sort(key=y)`` interleaves words from adjacent lines whenever a line
    is slightly tilted, which is the normal case for text carved on a curved
    vessel. Bucketing by vertical overlap first avoids that.
    """
    if not regions:
        return []

    ordered = sorted(regions, key=lambda r: r.y)
    lines: List[List[TextRegion]] = [[ordered[0]]]

    for region in ordered[1:]:
        current = lines[-1]
        ref_height = float(np.mean([r.height for r in current]))
        ref_y = float(np.mean([r.y + r.height / 2 for r in current]))
        if abs((region.y + region.height / 2) - ref_y) <= line_tolerance * ref_height:
            current.append(region)
        else:
            lines.append([region])

    out: List[TextRegion] = []
    for line in lines:
        out.extend(sorted(line, key=lambda r: r.x))
    return out
