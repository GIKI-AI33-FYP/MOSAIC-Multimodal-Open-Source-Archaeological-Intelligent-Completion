"""Text region detection on artifact surfaces.

Contract: ``detect(image: np.ndarray HxWx3 uint8) -> List[TextRegion]``.

Three detectors, spanning the plan's CRAFT-vs-SAM comparison plus a
dependency-free control:

``mser``    OpenCV MSER + geometric filtering. No weights, no download. Weak on
            eroded stone, but it is the honest "classical CV" baseline that
            tells you how much the learned detectors are actually buying.
``craft``   CRAFT (Baek et al. 2019). Character-region awareness; the standard
            choice for curved and irregular text. Needs the official weights.
``sam``     Segment Anything, filtered to text-like masks. SAM segments
            *everything*, so its usefulness here depends entirely on the mask
            filtering - which is why it is worth measuring rather than assuming.

Detectors are lazy: constructing one never downloads anything, so the whole
pipeline is testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mosaic.registry import TEXT_DETECTORS
from mosaic.utils.logging import get_logger

logger = get_logger("inscription.detectors")

__all__ = ["TextRegion", "MSERTextDetector", "CRAFTTextDetector", "SAMTextDetector"]


@dataclass
class TextRegion:
    """An axis-aligned text box in pixel coordinates.

    ``polygon`` keeps the original (possibly rotated or curved) contour when the
    detector produced one - inscriptions on curved vessel surfaces are rarely
    axis-aligned, and cropping the tight box loses characters at the edges.
    """

    x: int
    y: int
    width: int
    height: int
    score: float = 1.0
    polygon: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def box(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    @property
    def area(self) -> int:
        return int(self.width * self.height)

    def crop(self, image: np.ndarray, padding: int = 4) -> np.ndarray:
        """Crop this region out of ``image`` with a little context padding."""
        h, w = image.shape[:2]
        x0 = max(0, self.x - padding)
        y0 = max(0, self.y - padding)
        x1 = min(w, self.x + self.width + padding)
        y1 = min(h, self.y + self.height + padding)
        return image[y0:y1, x0:x1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
            "score": float(self.score),
        }


class BaseTextDetector:
    """Shared filtering so detectors are compared on equal terms."""

    def __init__(
        self,
        min_area: int = 64,
        max_area_ratio: float = 0.5,
        min_aspect: float = 0.05,
        max_aspect: float = 30.0,
        max_regions: int = 64,
        merge_iou: float = 0.3,
    ) -> None:
        self.min_area = int(min_area)
        # A "text region" covering half the photo is the artifact itself.
        self.max_area_ratio = float(max_area_ratio)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.max_regions = int(max_regions)
        self.merge_iou = float(merge_iou)

    def detect(self, image: np.ndarray) -> List[TextRegion]:
        raise NotImplementedError

    def __call__(self, image: np.ndarray) -> List[TextRegion]:
        image = _as_uint8_rgb(image)
        regions = self.detect(image)
        regions = self._filter(regions, image.shape[:2])
        return regions[: self.max_regions]

    def _filter(
        self, regions: Sequence[TextRegion], shape: Tuple[int, int]
    ) -> List[TextRegion]:
        height, width = shape
        image_area = float(height * width)
        kept: List[TextRegion] = []
        for region in regions:
            if region.width <= 0 or region.height <= 0:
                continue
            if region.area < self.min_area:
                continue
            if region.area > image_area * self.max_area_ratio:
                continue
            aspect = region.width / max(region.height, 1)
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue
            kept.append(region)

        kept.sort(key=lambda r: r.score, reverse=True)
        return _nms(kept, self.merge_iou)


@TEXT_DETECTORS.register("mser", aliases=("contour", "classical"))
class MSERTextDetector(BaseTextDetector):
    """Maximally Stable Extremal Regions - the offline classical baseline.

    Inscriptions are carved, not printed: the signal is a shadow gradient, not
    an ink/paper contrast. CLAHE before MSER matters a lot here, because it
    locally amplifies exactly that shallow relief contrast.
    """

    def __init__(
        self,
        delta: int = 5,
        min_area: int = 64,
        max_area: int = 14400,
        use_clahe: bool = True,
        group_lines: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(min_area=min_area, **kwargs)
        self.delta = int(delta)
        self.max_area_px = int(max_area)
        self.use_clahe = bool(use_clahe)
        # Individual characters are useless to an OCR model expecting a line;
        # grouping horizontally-adjacent components approximates line detection.
        self.group_lines = bool(group_lines)

    def detect(self, image: np.ndarray) -> List[TextRegion]:
        cv2 = _require_cv2()
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

        mser = cv2.MSER_create()
        mser.setDelta(self.delta)
        mser.setMinArea(self.min_area)
        mser.setMaxArea(self.max_area_px)
        contours, _ = mser.detectRegions(gray)

        boxes: List[Tuple[int, int, int, int]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour.reshape(-1, 1, 2))
            boxes.append((x, y, w, h))

        if self.group_lines:
            boxes = _group_into_lines(boxes)

        return [TextRegion(x, y, w, h, score=1.0) for x, y, w, h in boxes]


@TEXT_DETECTORS.register("craft")
class CRAFTTextDetector(BaseTextDetector):
    """CRAFT (Character Region Awareness For Text detection).

    Requires a CRAFT implementation and its weights. We support the pip package
    ``craft-text-detector``; the original clovaai repo can be wired in through
    the same interface.

    Not vendored deliberately: the weights are ~80 MB and the license terms are
    the authors' to grant, so the repo stays clean and the download is an
    explicit, documented setup step.
    """

    def __init__(
        self,
        text_threshold: float = 0.7,
        link_threshold: float = 0.4,
        low_text: float = 0.4,
        cuda: bool = False,
        weights_path: Optional[str] = None,
        long_size: int = 1280,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.text_threshold = float(text_threshold)
        self.link_threshold = float(link_threshold)
        self.low_text = float(low_text)
        self.cuda = bool(cuda)
        self.weights_path = weights_path
        self.long_size = int(long_size)
        self._net = None
        self._refine_net = None

    def _ensure_loaded(self):
        if self._net is None:
            try:
                from craft_text_detector import load_craftnet_model, load_refinenet_model
            except ImportError as exc:  # pragma: no cover - optional dep
                raise ImportError(
                    "CRAFTTextDetector requires the craft-text-detector package: "
                    "pip install craft-text-detector\n"
                    "Alternatively use detector 'mser' for an offline baseline."
                ) from exc
            logger.info("Loading CRAFT weights (cuda=%s)", self.cuda)
            self._net = load_craftnet_model(
                cuda=self.cuda, weight_path=self.weights_path
            )
            self._refine_net = load_refinenet_model(cuda=self.cuda)
        return self._net, self._refine_net

    def detect(self, image: np.ndarray) -> List[TextRegion]:
        from craft_text_detector import get_prediction  # pragma: no cover

        net, refine_net = self._ensure_loaded()
        prediction = get_prediction(
            image=image,
            craft_net=net,
            refine_net=refine_net,
            text_threshold=self.text_threshold,
            link_threshold=self.link_threshold,
            low_text=self.low_text,
            cuda=self.cuda,
            long_size=self.long_size,
        )

        regions: List[TextRegion] = []
        for polygon in prediction["boxes"]:
            poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            regions.append(
                TextRegion(
                    int(x0),
                    int(y0),
                    int(x1 - x0),
                    int(y1 - y0),
                    score=1.0,
                    polygon=poly,
                )
            )
        return regions


@TEXT_DETECTORS.register("sam")
class SAMTextDetector(BaseTextDetector):
    """Segment Anything, filtered down to text-like masks.

    SAM has no notion of "text", so everything depends on the filtering below:
    keep masks whose area, aspect ratio and solidity look like carved glyphs or
    glyph groups. Expect low precision. The interesting question the FYP can
    answer is whether SAM's *recall* on eroded inscriptions (where CRAFT's
    character-region heatmap fails) is high enough to be worth the false
    positives, given TrOCR downstream can reject noise crops.
    """

    def __init__(
        self,
        model_type: str = "vit_b",
        checkpoint: Optional[str] = None,
        device: str = "cpu",
        points_per_side: int = 32,
        min_solidity: float = 0.3,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.model_type = model_type
        self.checkpoint = checkpoint
        self.device = device
        self.points_per_side = int(points_per_side)
        self.min_solidity = float(min_solidity)
        self._generator = None

    def _ensure_loaded(self):
        if self._generator is None:
            try:
                from segment_anything import (
                    SamAutomaticMaskGenerator,
                    sam_model_registry,
                )
            except ImportError as exc:  # pragma: no cover - optional dep
                raise ImportError(
                    "SAMTextDetector requires segment-anything: "
                    "pip install git+https://github.com/facebookresearch/segment-anything.git"
                ) from exc
            if not self.checkpoint:
                raise ValueError(
                    "SAMTextDetector needs 'checkpoint' - the path to a SAM "
                    "checkpoint (e.g. sam_vit_b_01ec64.pth)."
                )
            sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
            sam.to(self.device)
            self._generator = SamAutomaticMaskGenerator(
                sam, points_per_side=self.points_per_side
            )
        return self._generator

    def detect(self, image: np.ndarray) -> List[TextRegion]:
        generator = self._ensure_loaded()
        masks = generator.generate(image)

        regions: List[TextRegion] = []
        for mask in masks:
            x, y, w, h = (int(v) for v in mask["bbox"])
            # Solidity = mask area / bbox area. Glyph strokes are thin, so very
            # low solidity is expected; very high solidity means a solid blob
            # (a surface patch, not text).
            solidity = float(mask["area"]) / max(w * h, 1)
            if solidity < self.min_solidity:
                continue
            regions.append(
                TextRegion(
                    x, y, w, h, score=float(mask.get("predicted_iou", 1.0)),
                    meta={"solidity": solidity},
                )
            )
        return regions


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _require_cv2():
    try:
        import cv2

        return cv2
    except ImportError as exc:  # pragma: no cover - listed dep
        raise ImportError(
            "This detector requires OpenCV: pip install opencv-python"
        ) from exc


def _as_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Coerce float/grayscale input to HxWx3 uint8."""
    array = np.asarray(image)
    if array.dtype != np.uint8:
        if array.max() <= 1.0 + 1e-6:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an HxW or HxWx3 image, got {array.shape}")
    return np.ascontiguousarray(array)


def _iou(a: TextRegion, b: TextRegion) -> float:
    ax0, ay0, ax1, ay1 = a.x, a.y, a.x + a.width, a.y + a.height
    bx0, by0, bx1, by1 = b.x, b.y, b.x + b.width, b.y + b.height
    inter_w = max(0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0, min(ay1, by1) - max(ay0, by0))
    intersection = inter_w * inter_h
    union = a.area + b.area - intersection
    return intersection / union if union > 0 else 0.0


def _nms(regions: List[TextRegion], iou_threshold: float) -> List[TextRegion]:
    """Greedy non-maximum suppression by score."""
    kept: List[TextRegion] = []
    for region in regions:
        if all(_iou(region, other) < iou_threshold for other in kept):
            kept.append(region)
    return kept


def _group_into_lines(
    boxes: Sequence[Tuple[int, int, int, int]],
    y_tolerance: float = 0.6,
    x_gap_ratio: float = 1.5,
) -> List[Tuple[int, int, int, int]]:
    """Merge character-level boxes into line-level boxes.

    Two boxes join a line if their vertical centres are within ``y_tolerance``
    of a character height and their horizontal gap is under ``x_gap_ratio``
    character widths - the standard heuristic, and good enough given that the
    learned detectors do this properly.
    """
    if not boxes:
        return []

    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    lines: List[List[Tuple[int, int, int, int]]] = []

    for box in ordered:
        x, y, w, h = box
        centre_y = y + h / 2
        placed = False
        for line in lines:
            ref_h = np.mean([b[3] for b in line])
            ref_centre = np.mean([b[1] + b[3] / 2 for b in line])
            if abs(centre_y - ref_centre) > y_tolerance * ref_h:
                continue
            last = max(line, key=lambda b: b[0] + b[2])
            gap = x - (last[0] + last[2])
            if gap <= x_gap_ratio * np.mean([b[2] for b in line]):
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    merged: List[Tuple[int, int, int, int]] = []
    for line in lines:
        x0 = min(b[0] for b in line)
        y0 = min(b[1] for b in line)
        x1 = max(b[0] + b[2] for b in line)
        y1 = max(b[1] + b[3] for b in line)
        merged.append((x0, y0, x1 - x0, y1 - y0))
    return merged
