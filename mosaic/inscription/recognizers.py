"""Inscription text recognition.

Contract: ``recognize(crop: np.ndarray) -> str`` and
``recognize_batch(crops) -> List[str]``.

``trocr``      TrOCR (Li et al. 2021), the plan's primary recogniser.
``tesseract``  Classical OCR baseline; the table needs a non-neural row.
``echo``       Offline stub for tests - returns a fixed or configured string.

A note that belongs in the thesis rather than in a code comment, but is easy to
forget: ``microsoft/trocr-base-printed`` is trained on modern printed receipts
and documents. Roman epigraphy differs in script (square capitals, no
lowercase, interpuncts), medium (carved shadow rather than ink), and
convention (ligatures, abbreviations). Zero-shot CER in the 60-90% range is the
*expected* result, not a bug - and demonstrating that gap quantitatively, then
closing part of it by fine-tuning, is the contribution.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mosaic.registry import TEXT_RECOGNIZERS
from mosaic.utils.logging import get_logger

logger = get_logger("inscription.recognizers")

__all__ = ["EchoRecognizer", "TrOCRRecognizer", "TesseractRecognizer"]


class BaseRecognizer:
    """Common preprocessing shared by all recognisers."""

    def __init__(self, preprocess: bool = True, min_size: int = 8) -> None:
        self.preprocess = bool(preprocess)
        self.min_size = int(min_size)

    def recognize(self, crop: np.ndarray) -> str:
        raise NotImplementedError

    def recognize_batch(self, crops: Sequence[np.ndarray]) -> List[str]:
        """Default: loop. Override where the backend supports real batching."""
        return [self.recognize(crop) for crop in crops]

    def __call__(self, crop: np.ndarray) -> str:
        return self.recognize(crop)

    def _prepare(self, crop: np.ndarray) -> Optional[np.ndarray]:
        array = _as_uint8_rgb(crop)
        if array.shape[0] < self.min_size or array.shape[1] < self.min_size:
            return None
        if not self.preprocess:
            return array
        return _enhance_carved_text(array)


@TEXT_RECOGNIZERS.register("echo", aliases=("dummy", "stub"))
class EchoRecognizer(BaseRecognizer):
    """Deterministic stub so the pipeline is testable with no model download."""

    def __init__(self, text: str = "", per_call_texts: Optional[Sequence[str]] = None, **kwargs):
        super().__init__(**kwargs)
        self.text = text
        self.per_call_texts = list(per_call_texts) if per_call_texts else None
        self._calls = 0

    def recognize(self, crop: np.ndarray) -> str:
        if self.per_call_texts:
            value = self.per_call_texts[self._calls % len(self.per_call_texts)]
        else:
            value = self.text
        self._calls += 1
        return value


@TEXT_RECOGNIZERS.register("trocr")
class TrOCRRecognizer(BaseRecognizer):
    """TrOCR via HuggingFace. Weights load lazily on first use."""

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-printed",
        device: str = "cpu",
        max_new_tokens: int = 64,
        num_beams: int = 1,
        batch_size: int = 8,
        local_files_only: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        self.num_beams = int(num_beams)
        self.batch_size = int(batch_size)
        self.local_files_only = bool(local_files_only)
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is None:
            try:
                import torch
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            except ImportError as exc:  # pragma: no cover - optional dep
                raise ImportError(
                    "TrOCRRecognizer requires transformers: pip install transformers"
                ) from exc

            logger.info("Loading TrOCR '%s' on %s", self.model_name, self.device)
            self._processor = TrOCRProcessor.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
            self._model = VisionEncoderDecoderModel.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            ).to(self.device)
            self._model.eval()
        return self._model, self._processor

    def recognize(self, crop: np.ndarray) -> str:
        results = self.recognize_batch([crop])
        return results[0] if results else ""

    def recognize_batch(self, crops: Sequence[np.ndarray]) -> List[str]:
        import torch
        from PIL import Image

        model, processor = self._ensure_loaded()

        prepared: List[np.ndarray] = []
        valid_idx: List[int] = []
        for i, crop in enumerate(crops):
            array = self._prepare(crop)
            if array is not None:
                prepared.append(array)
                valid_idx.append(i)

        outputs = [""] * len(crops)
        for start in range(0, len(prepared), self.batch_size):
            chunk = prepared[start : start + self.batch_size]
            images = [Image.fromarray(a) for a in chunk]
            pixel_values = processor(images=images, return_tensors="pt").pixel_values
            with torch.no_grad():
                generated = model.generate(
                    pixel_values.to(self.device),
                    max_new_tokens=self.max_new_tokens,
                    num_beams=self.num_beams,
                )
            decoded = processor.batch_decode(generated, skip_special_tokens=True)
            for offset, text in enumerate(decoded):
                outputs[valid_idx[start + offset]] = text
        return outputs

    def fine_tune_components(self):
        """Expose ``(model, processor)`` for the fine-tuning script.

        Fine-tuning happens in ``experiments/train_inscription.py`` with the
        HuggingFace Trainer rather than inside this wrapper - keeping inference
        and training paths separate stops one from silently constraining the
        other.
        """
        return self._ensure_loaded()


@TEXT_RECOGNIZERS.register("tesseract")
class TesseractRecognizer(BaseRecognizer):
    """Tesseract via pytesseract - the classical OCR row in the results table."""

    def __init__(
        self,
        lang: str = "lat",
        psm: int = 7,
        oem: int = 3,
        whitelist: Optional[str] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ ",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lang = lang
        # psm 7 = "treat the image as a single text line", which matches what
        # our detectors emit.
        self.psm = int(psm)
        self.oem = int(oem)
        # Roman monumental inscriptions are uppercase-only; restricting the
        # character set is a legitimate, documented domain prior that
        # substantially helps the baseline.
        self.whitelist = whitelist

    def recognize(self, crop: np.ndarray) -> str:
        try:
            import pytesseract
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "TesseractRecognizer requires pytesseract and the Tesseract "
                "binary: pip install pytesseract (plus a system install of "
                "tesseract-ocr, with the 'lat' language pack for Latin)."
            ) from exc

        array = self._prepare(crop)
        if array is None:
            return ""

        config = f"--oem {self.oem} --psm {self.psm}"
        if self.whitelist:
            config += f" -c tessedit_char_whitelist={self.whitelist}"
        try:
            return pytesseract.image_to_string(
                array, lang=self.lang, config=config
            ).strip()
        except Exception as exc:  # pragma: no cover - depends on system install
            logger.warning(
                "Tesseract failed (lang=%s). Is the '%s' language pack "
                "installed? Falling back to empty string. Error: %s",
                self.lang,
                self.lang,
                exc,
            )
            return ""


# ----------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------
def _enhance_carved_text(image: np.ndarray) -> np.ndarray:
    """Boost shallow relief contrast before recognition.

    Carved text has no ink: the only signal is a shadow gradient that depends
    on the raking light at photograph time. CLAHE on the luminance channel
    locally normalises that gradient, which is the single highest-value
    preprocessing step for epigraphic images. Kept simple and documented
    because it is itself an ablation row: report CER with and without it.
    """
    try:
        import cv2
    except ImportError:  # pragma: no cover - listed dep
        return image

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    merged = cv2.merge([lightness, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _as_uint8_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        if array.size and array.max() <= 1.0 + 1e-6:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an HxW or HxWx3 image, got {array.shape}")
    return np.ascontiguousarray(array)
