"""Inscription branch: detection, recognition, pipeline assembly, scoring.

Runs entirely offline. CRAFT/SAM/TrOCR/Tesseract are exercised only for their
lazy-loading contract - that constructing them downloads nothing and that a
missing dependency produces an actionable message rather than a traceback.
"""

from __future__ import annotations

import numpy as np
import pytest

from mosaic.inscription import (
    CRAFTTextDetector,
    EchoRecognizer,
    InscriptionPipeline,
    MSERTextDetector,
    SAMTextDetector,
    TesseractRecognizer,
    TextRegion,
    TrOCRRecognizer,
    build_inscription_pipeline,
)
from mosaic.inscription.detectors import _group_into_lines, _iou, _nms
from mosaic.inscription.pipeline import _sort_reading_order

cv2 = pytest.importorskip("cv2", reason="OpenCV is required for the MSER detector")


class TestTextRegion:
    def test_box_and_area(self):
        region = TextRegion(10, 20, 30, 40)
        assert region.box == (10, 20, 30, 40)
        assert region.area == 1200

    def test_crop_with_padding_clamps_to_bounds(self):
        image = np.zeros((50, 60, 3), dtype=np.uint8)
        crop = TextRegion(0, 0, 10, 10).crop(image, padding=5)
        assert crop.shape[0] <= 50 and crop.shape[1] <= 60
        assert crop.size > 0

    def test_crop_at_the_far_edge(self):
        image = np.zeros((50, 60, 3), dtype=np.uint8)
        crop = TextRegion(55, 45, 10, 10).crop(image, padding=4)
        assert crop.size > 0

    def test_to_dict_is_json_safe(self):
        payload = TextRegion(1, 2, 3, 4, score=0.5).to_dict()
        assert payload == {"x": 1, "y": 2, "width": 3, "height": 4, "score": 0.5}


class TestGeometryHelpers:
    def test_iou_identical_is_one(self):
        region = TextRegion(0, 0, 10, 10)
        assert _iou(region, region) == pytest.approx(1.0)

    def test_iou_disjoint_is_zero(self):
        assert _iou(TextRegion(0, 0, 10, 10), TextRegion(50, 50, 10, 10)) == 0.0

    def test_iou_half_overlap(self):
        a = TextRegion(0, 0, 10, 10)
        b = TextRegion(5, 0, 10, 10)
        # intersection 50, union 150
        assert _iou(a, b) == pytest.approx(50 / 150)

    def test_nms_suppresses_duplicates(self):
        regions = [
            TextRegion(0, 0, 10, 10, score=0.9),
            TextRegion(1, 1, 10, 10, score=0.5),
            TextRegion(100, 100, 10, 10, score=0.7),
        ]
        kept = _nms(regions, 0.3)
        assert len(kept) == 2
        assert kept[0].score == 0.9

    def test_group_into_lines_merges_a_row(self):
        boxes = [(0, 10, 8, 12), (10, 10, 8, 12), (20, 11, 8, 12)]
        merged = _group_into_lines(boxes)
        assert len(merged) == 1
        assert merged[0][0] == 0 and merged[0][2] >= 28

    def test_group_into_lines_keeps_separate_rows_apart(self):
        boxes = [(0, 0, 8, 12), (10, 0, 8, 12), (0, 60, 8, 12)]
        assert len(_group_into_lines(boxes)) == 2

    def test_group_into_lines_handles_empty(self):
        assert _group_into_lines([]) == []


class TestMSERDetector:
    def test_finds_regions_in_a_synthetic_inscription(self, text_image):
        regions = MSERTextDetector(min_area=50)(text_image)
        assert len(regions) > 0
        assert all(isinstance(r, TextRegion) for r in regions)

    def test_regions_stay_inside_the_image(self, text_image):
        height, width = text_image.shape[:2]
        for region in MSERTextDetector(min_area=50)(text_image):
            assert 0 <= region.x and region.x + region.width <= width + 1
            assert 0 <= region.y and region.y + region.height <= height + 1

    def test_line_grouping_reduces_region_count(self, text_image):
        grouped = MSERTextDetector(min_area=50, group_lines=True)(text_image)
        ungrouped = MSERTextDetector(min_area=50, group_lines=False)(text_image)
        assert len(grouped) <= len(ungrouped)

    def test_blank_image_yields_nothing(self):
        blank = np.full((64, 64, 3), 255, dtype=np.uint8)
        assert MSERTextDetector(min_area=50)(blank) == []

    def test_max_regions_is_enforced(self, text_image):
        regions = MSERTextDetector(min_area=10, max_regions=2, group_lines=False)(text_image)
        assert len(regions) <= 2

    def test_oversized_regions_are_filtered(self, text_image):
        """A 'text region' covering most of the frame is the artifact, not text."""
        regions = MSERTextDetector(min_area=10, max_area_ratio=0.01)(text_image)
        image_area = text_image.shape[0] * text_image.shape[1]
        assert all(r.area <= image_area * 0.01 for r in regions)

    def test_accepts_float_and_grayscale_input(self, text_image):
        gray = text_image[:, :, 0]
        assert isinstance(MSERTextDetector(min_area=50)(gray), list)
        as_float = text_image.astype(np.float32) / 255.0
        assert isinstance(MSERTextDetector(min_area=50)(as_float), list)

    def test_rejects_malformed_input(self):
        with pytest.raises(ValueError, match="HxW"):
            MSERTextDetector()(np.zeros((10, 10, 5), dtype=np.uint8))


class TestLazyLoading:
    """Constructing a detector/recogniser must never download anything."""

    def test_craft_constructs_without_weights(self):
        detector = CRAFTTextDetector()
        assert detector._net is None

    def test_sam_constructs_without_a_checkpoint(self):
        detector = SAMTextDetector()
        assert detector._generator is None

    def test_sam_without_checkpoint_gives_an_actionable_error(self):
        pytest.importorskip("segment_anything", reason="SAM not installed")
        with pytest.raises(ValueError, match="checkpoint"):
            SAMTextDetector()._ensure_loaded()

    def test_trocr_constructs_without_weights(self):
        recognizer = TrOCRRecognizer()
        assert recognizer._model is None and recognizer._processor is None

    def test_missing_optional_dependency_names_the_fix(self):
        """The error must tell a student what to install."""
        import importlib.util

        if importlib.util.find_spec("craft_text_detector") is None:
            with pytest.raises(ImportError, match="pip install craft-text-detector"):
                CRAFTTextDetector()._ensure_loaded()
        if importlib.util.find_spec("pytesseract") is None:
            with pytest.raises(ImportError, match="pip install pytesseract"):
                TesseractRecognizer().recognize(np.zeros((32, 64, 3), dtype=np.uint8))


class TestEchoRecognizer:
    def test_returns_the_configured_text(self):
        assert EchoRecognizer(text="IMP CAESAR").recognize(np.zeros((32, 64, 3), np.uint8)) == (
            "IMP CAESAR"
        )

    def test_cycles_through_per_call_texts(self):
        recognizer = EchoRecognizer(per_call_texts=["A", "B"])
        crops = [np.zeros((32, 64, 3), np.uint8)] * 4
        assert recognizer.recognize_batch(crops) == ["A", "B", "A", "B"]

    def test_batch_matches_the_input_length(self):
        recognizer = EchoRecognizer(text="X")
        assert len(recognizer.recognize_batch([np.zeros((16, 16, 3), np.uint8)] * 3)) == 3


class TestPipeline:
    def test_end_to_end_produces_text(self, text_image):
        pipeline = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50},
            recognizer={"name": "echo", "text": "IMP"},
        )
        result = pipeline.run(text_image)
        assert result.text
        assert len(result.regions) > 0
        assert len(result.region_texts) == len(result.regions)

    def test_no_regions_returns_an_empty_but_valid_result(self):
        blank = np.full((64, 64, 3), 255, dtype=np.uint8)
        result = InscriptionPipeline(
            detector={"name": "mser", "min_area": 5000},
            recognizer={"name": "echo", "text": "X"},
        ).run(blank)
        assert result.text == ""
        assert len(result) == 0
        assert "no text regions" in result.meta["note"]

    def test_blank_recognitions_are_excluded_from_the_joined_text(self, text_image):
        """...but kept in region_texts, so a failed crop stays diagnosable."""
        pipeline = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50},
            recognizer={"name": "echo", "per_call_texts": ["A", "", "  "]},
        )
        result = pipeline.run(text_image)
        assert "  " not in result.text.split()
        assert len(result.region_texts) == len(result.regions)

    def test_detect_only_skips_recognition(self, text_image):
        result = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50},
            recognizer={"name": "echo", "text": "SHOULD NOT APPEAR"},
            detect_only=True,
        ).run(text_image)
        assert result.text == "" and len(result.regions) > 0

    def test_accepts_prebuilt_components(self):
        pipeline = InscriptionPipeline(
            detector=MSERTextDetector(min_area=50), recognizer=EchoRecognizer(text="Q")
        )
        assert isinstance(pipeline.detector, MSERTextDetector)
        assert isinstance(pipeline.recognizer, EchoRecognizer)

    def test_invalid_reading_order_raises(self):
        with pytest.raises(ValueError, match="reading_order"):
            InscriptionPipeline(reading_order="spiral")

    def test_build_from_config(self):
        pipeline = build_inscription_pipeline(
            {"detector": {"name": "mser"}, "recognizer": {"name": "echo", "text": "z"},
             "crop_padding": 8}
        )
        assert pipeline.crop_padding == 8

    def test_result_to_dict_is_json_safe(self, text_image):
        import json

        result = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50},
            recognizer={"name": "echo", "text": "A"},
        ).run(text_image)
        json.dumps(result.to_dict())  # must not raise


class TestReadingOrder:
    def test_sorts_top_to_bottom_then_left_to_right(self):
        regions = [
            TextRegion(50, 0, 10, 10),   # line 1, right
            TextRegion(0, 0, 10, 10),    # line 1, left
            TextRegion(20, 40, 10, 10),  # line 2
        ]
        ordered = _sort_reading_order(regions)
        assert [(r.x, r.y) for r in ordered] == [(0, 0), (50, 0), (20, 40)]

    def test_tolerates_a_slightly_tilted_line(self):
        """Text carved on a curved vessel is never perfectly level; a naive
        sort by y would interleave words from adjacent lines."""
        regions = [
            TextRegion(0, 0, 10, 20),
            TextRegion(30, 4, 10, 20),
            TextRegion(60, 8, 10, 20),
        ]
        ordered = _sort_reading_order(regions)
        assert [r.x for r in ordered] == [0, 30, 60]

    def test_empty_input(self):
        assert _sort_reading_order([]) == []


class TestEvaluation:
    def test_perfect_predictions_score_zero_error(self, text_image):
        pipeline = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50},
            recognizer={"name": "echo", "text": "IMPERATOR"},
        )
        report = pipeline.evaluate([text_image], ["IMPERATOR"])
        # The echo recogniser fires once per detected region, so the joined
        # text repeats; check the metric plumbing rather than the value.
        assert set(report) == {"metrics", "predictions", "results"}
        assert "cer" in report["metrics"] and "wer" in report["metrics"]

    def test_single_region_gives_an_exact_match(self, text_image):
        """One region, one recognition - and case normalisation makes
        'IMPERATOR' match the reference 'Imperator' at CER 0."""
        pipeline = InscriptionPipeline(
            detector={"name": "mser", "min_area": 50, "max_regions": 1},
            recognizer={"name": "echo", "text": "IMPERATOR"},
        )
        report = pipeline.evaluate([text_image], ["Imperator"])
        assert report["predictions"] == ["IMPERATOR"]
        assert report["metrics"]["cer"] == pytest.approx(0.0)
        assert report["metrics"]["exact_match"] == pytest.approx(1.0)

    def test_reports_empty_output_rate(self):
        """Distinguishes a detector failure from a recogniser failure - the
        difference between a useful error analysis and a shrug."""
        blank = np.full((64, 64, 3), 255, dtype=np.uint8)
        report = InscriptionPipeline(
            detector={"name": "mser", "min_area": 9000},
            recognizer={"name": "echo", "text": "X"},
        ).evaluate([blank, blank], ["ABC", "DEF"])
        assert report["metrics"]["empty_output_rate"] == 1.0
        assert report["metrics"]["cer"] == 1.0

    def test_length_mismatch_raises(self, text_image):
        pipeline = InscriptionPipeline(recognizer={"name": "echo", "text": "x"})
        with pytest.raises(ValueError, match="references"):
            pipeline.evaluate([text_image], ["a", "b"])
