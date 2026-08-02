"""Metric correctness.

These are the numbers that go in the thesis, so the tests check *values*
against analytically known answers, not just shapes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mosaic.metrics import (
    chamfer_distance,
    corpus_cer,
    corpus_wer,
    character_error_rate,
    density_aware_chamfer,
    earth_mover_distance,
    emd_exact,
    emd_sinkhorn,
    f_score,
    levenshtein,
    normalize_transliteration,
    precision_recall,
    word_error_rate,
)
from mosaic.metrics.text import evaluate_transcriptions


# ----------------------------------------------------------------------
# Chamfer
# ----------------------------------------------------------------------
class TestChamfer:
    def test_identical_clouds_are_zero_in_fp64(self):
        points = torch.randn(2, 128, 3)
        for norm in ("l1", "l2"):
            value = chamfer_distance(
                points, points, norm=norm, double_precision=True
            ).item()
            assert value == pytest.approx(0, abs=1e-9)

    def test_fp32_has_a_noise_floor_fp64_does_not(self):
        """Documents *why* the evaluator runs in fp64.

        cdist's matmul expansion cancels catastrophically on coincident points.
        In fp32 that leaves CD-L1 ~1e-4 for two identical clouds - about 1% of
        a published ShapeNet CD-L1 (~8e-3), which is the same order as the
        ablation differences we need to resolve.
        """
        points = torch.randn(1, 512, 3)
        fp32 = chamfer_distance(points, points, norm="l1").item()
        fp64 = chamfer_distance(points, points, norm="l1", double_precision=True).item()
        assert fp32 > 1e-6, "expected a measurable fp32 noise floor"
        assert fp64 < fp32 / 100

    def test_symmetric(self):
        a, b = torch.randn(2, 64, 3), torch.randn(2, 96, 3)
        assert chamfer_distance(a, b, norm="l1").item() == pytest.approx(
            chamfer_distance(b, a, norm="l1").item(), rel=1e-5
        )

    def test_l1_equals_translation_distance(self):
        """Translate a cloud rigidly by d: every nearest-neighbour distance is
        exactly d as long as d is small relative to point spacing... which is
        not generally true. Use a single point per cloud so it is exact."""
        a = torch.zeros(1, 1, 3)
        b = torch.tensor([[[3.0, 4.0, 0.0]]])  # distance 5
        assert chamfer_distance(a, b, norm="l1").item() == pytest.approx(5.0, rel=1e-5)

    def test_l2_is_squared_and_summed_over_directions(self):
        a = torch.zeros(1, 1, 3)
        b = torch.tensor([[[3.0, 4.0, 0.0]]])
        # L2 convention: mean squared distance summed over both directions.
        assert chamfer_distance(a, b, norm="l2").item() == pytest.approx(50.0, rel=1e-5)

    def test_unbatched_input_is_promoted(self):
        a, b = torch.randn(64, 3), torch.randn(64, 3)
        assert chamfer_distance(a, b).dim() == 0

    def test_reduction_none_gives_per_sample(self):
        a, b = torch.randn(4, 32, 3), torch.randn(4, 32, 3)
        per_sample = chamfer_distance(a, b, reduction="none")
        assert per_sample.shape == (4,)
        assert per_sample.mean().item() == pytest.approx(
            chamfer_distance(a, b, reduction="mean").item(), rel=1e-5
        )

    def test_directional_terms_reveal_asymmetry(self):
        """pred covers only half the target -> the target->pred term dominates."""
        target = torch.randn(1, 200, 3)
        pred = target[:, :100].clone()
        _, pred_to_target, target_to_pred = chamfer_distance(
            pred, target, return_directional=True
        )
        assert pred_to_target.item() < target_to_pred.item()

    def test_chunking_matches_unchunked(self):
        a, b = torch.randn(1, 300, 3), torch.randn(1, 300, 3)
        assert chamfer_distance(a, b, chunk_size=37).item() == pytest.approx(
            chamfer_distance(a, b, chunk_size=10_000).item(), rel=1e-5
        )

    def test_gradient_is_finite_at_zero_distance(self):
        """sqrt(0) has infinite gradient; the clamp must prevent NaNs."""
        pred = torch.randn(1, 16, 3, requires_grad=True)
        target = pred.detach().clone()
        chamfer_distance(pred, target, norm="l1").backward()
        assert torch.isfinite(pred.grad).all()

    def test_invalid_norm_raises(self):
        with pytest.raises(ValueError, match="norm must be"):
            chamfer_distance(torch.randn(1, 4, 3), torch.randn(1, 4, 3), norm="l3")

    def test_batch_mismatch_raises(self):
        with pytest.raises(ValueError, match="Batch size mismatch"):
            chamfer_distance(torch.randn(2, 4, 3), torch.randn(3, 4, 3))

    def test_density_aware_penalises_clumping(self):
        """A prediction collapsed onto one region should score worse under DACD
        than a spread-out one, even at comparable Chamfer."""
        target = torch.rand(1, 256, 3) * 2 - 1
        spread = target + torch.randn_like(target) * 0.01
        clumped = target[:, :1].repeat(1, 256, 1) + torch.randn_like(target) * 0.01
        assert density_aware_chamfer(clumped, target) > density_aware_chamfer(spread, target)


# ----------------------------------------------------------------------
# EMD
# ----------------------------------------------------------------------
class TestEMD:
    def test_identical_clouds_near_zero(self):
        points = torch.rand(1, 64, 3)
        assert emd_sinkhorn(points, points, eps=0.001, max_iter=200).item() < 0.05

    def test_translation_recovers_the_shift(self):
        points = torch.rand(1, 64, 3)
        shifted = points + torch.tensor([0.5, 0.0, 0.0])
        value = emd_sinkhorn(shifted, points, eps=0.001, max_iter=300).item()
        assert value == pytest.approx(0.5, abs=0.05)

    def test_exact_matches_sinkhorn_at_small_eps(self):
        a, b = torch.rand(1, 32, 3), torch.rand(1, 32, 3)
        exact = emd_exact(a, b).item()
        approx = emd_sinkhorn(a, b, eps=0.001, max_iter=500).item()
        assert approx == pytest.approx(exact, rel=0.15)

    def test_sinkhorn_overestimates(self):
        """Entropic regularisation relaxes the transport plan, so the reported
        cost is >= the exact optimum. Worth asserting: it is the direction of
        bias the thesis must state."""
        a, b = torch.rand(1, 32, 3), torch.rand(1, 32, 3)
        assert emd_sinkhorn(a, b, eps=0.05, max_iter=200).item() >= emd_exact(a, b).item() - 1e-4

    def test_exact_rejects_unequal_sizes(self):
        with pytest.raises(ValueError, match="equal point counts"):
            emd_exact(torch.rand(1, 16, 3), torch.rand(1, 32, 3))

    def test_exact_rejects_large_clouds_by_default(self):
        with pytest.raises(ValueError, match="max_points"):
            emd_exact(torch.rand(1, 2048, 3), torch.rand(1, 2048, 3))

    def test_dispatch(self):
        a, b = torch.rand(1, 16, 3), torch.rand(1, 16, 3)
        assert torch.isfinite(earth_mover_distance(a, b, method="sinkhorn"))
        assert torch.isfinite(earth_mover_distance(a, b, method="exact"))
        with pytest.raises(ValueError, match="Unknown EMD method"):
            earth_mover_distance(a, b, method="bogus")

    def test_is_differentiable(self):
        a = torch.rand(1, 16, 3, requires_grad=True)
        emd_sinkhorn(a, torch.rand(1, 16, 3), max_iter=20).backward()
        assert a.grad is not None and torch.isfinite(a.grad).all()

    def test_stable_at_tiny_eps(self):
        """Log-domain Sinkhorn must not produce NaN where the kernel form would
        underflow."""
        a, b = torch.rand(1, 32, 3), torch.rand(1, 32, 3)
        assert torch.isfinite(emd_sinkhorn(a, b, eps=1e-4, max_iter=50))


# ----------------------------------------------------------------------
# F-Score
# ----------------------------------------------------------------------
class TestFScore:
    def test_identical_clouds_score_one(self):
        points = torch.rand(2, 64, 3)
        assert f_score(points, points, threshold=0.01).item() == pytest.approx(1.0)

    def test_distant_clouds_score_zero(self):
        a = torch.rand(1, 32, 3)
        b = a + 100.0
        assert f_score(a, b, threshold=0.01).item() == pytest.approx(0.0)

    def test_monotone_in_threshold(self):
        a = torch.rand(1, 128, 3)
        b = a + torch.randn_like(a) * 0.01
        scores = [f_score(a, b, threshold=t).item() for t in (0.001, 0.01, 0.1)]
        assert scores[0] <= scores[1] <= scores[2]

    def test_precision_recall_asymmetry(self):
        """Predicting only half the object: precision high, recall ~0.5."""
        target = torch.rand(1, 200, 3)
        pred = target[:, :100].clone()
        precision, recall = precision_recall(
            pred, target, threshold=1e-4, double_precision=True
        )
        assert precision.item() == pytest.approx(1.0)
        assert recall.item() == pytest.approx(0.5, abs=0.02)

    def test_fp32_would_miss_exact_matches_at_tight_thresholds(self):
        """The same asymmetry check in fp32 under-reports precision, because
        cdist's noise floor exceeds a 1e-4 threshold."""
        target = torch.rand(1, 200, 3)
        pred = target[:, :100].clone()
        fp32_precision, _ = precision_recall(pred, target, threshold=1e-4)
        fp64_precision, _ = precision_recall(
            pred, target, threshold=1e-4, double_precision=True
        )
        assert fp32_precision.item() < fp64_precision.item()

    def test_components_dict(self):
        a = torch.rand(1, 32, 3)
        out = f_score(a, a, threshold=0.01, return_components=True)
        assert set(out) == {"f_score", "precision", "recall"}

    def test_relative_threshold_is_scale_invariant(self):
        a = torch.rand(1, 64, 3)
        b = a + torch.randn_like(a) * 0.01
        small = f_score(a, b, threshold=0.05, relative_to_diagonal=True).item()
        large = f_score(a * 100, b * 100, threshold=0.05, relative_to_diagonal=True).item()
        assert small == pytest.approx(large, abs=0.02)

    def test_no_nan_when_nothing_matches(self):
        a, b = torch.zeros(1, 8, 3), torch.full((1, 8, 3), 50.0)
        assert torch.isfinite(f_score(a, b, threshold=0.001))


# ----------------------------------------------------------------------
# Text metrics
# ----------------------------------------------------------------------
class TestLevenshtein:
    @pytest.mark.parametrize(
        "a,b,expected",
        [
            ("", "", 0),
            ("abc", "abc", 0),
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("", "abc", 3),
            ("abc", "", 3),
        ],
    )
    def test_known_values(self, a, b, expected):
        assert levenshtein(a, b) == expected

    def test_symmetric(self):
        assert levenshtein("saturday", "sunday") == levenshtein("sunday", "saturday")

    def test_works_on_word_lists(self):
        assert levenshtein(["a", "b", "c"], ["a", "x", "c"]) == 1


class TestNormalization:
    def test_expands_abbreviations_and_restorations(self):
        """EDH convention: IMP(erator) is the abbreviation IMP expanded to
        'imperator', and CAES[AR] is text the editor restored. Both should
        score as the reading a human epigrapher produces, so the brackets go
        and the letters inside stay."""
        assert normalize_transliteration("IMP(erator) CAES[AR]") == "imperator caesar"

    def test_illegible_markers_are_dropped(self):
        assert normalize_transliteration("AVG+++") == "avg"
        assert normalize_transliteration("DIVI|FILIVS") == "divi filivs"

    def test_strips_accents(self):
        assert normalize_transliteration("Ménérva") == "menerva"

    def test_collapses_whitespace(self):
        assert normalize_transliteration("  A   B  ") == "a b"

    def test_none_becomes_empty(self):
        assert normalize_transliteration(None) == ""

    def test_can_be_disabled(self):
        out = normalize_transliteration(
            "IMP[ERATOR]", lowercase=False, expand_epigraphic=False
        )
        assert out == "IMP[ERATOR]"


class TestCERWER:
    def test_perfect_match_is_zero(self):
        assert character_error_rate("IMPERATOR", "imperator") == 0.0
        assert word_error_rate("DIVI FILIUS", "divi filius") == 0.0

    def test_known_cer(self):
        # 'abcd' -> 'abxd' is one substitution over 4 reference characters.
        assert character_error_rate("abcd", "abxd", normalize=False) == pytest.approx(0.25)

    def test_known_wer(self):
        assert word_error_rate("a b c d", "a b x d", normalize=False) == pytest.approx(0.25)

    def test_empty_reference_does_not_divide_by_zero(self):
        assert character_error_rate("", "") == 0.0
        assert character_error_rate("", "spurious") == 1.0
        assert word_error_rate("", "spurious") == 1.0

    def test_corpus_differs_from_per_sample_mean(self):
        """Short inscriptions dominate a per-sample mean. The thesis reports
        both, so both must be computed - and they must not be the same number."""
        refs = ["a", "a" * 100]
        hyps = ["x", "a" * 100]
        report = evaluate_transcriptions(refs, hyps, normalize=False)
        assert report["cer"] == pytest.approx(1 / 101, abs=1e-6)
        assert report["cer_per_sample_mean"] == pytest.approx(0.5, abs=1e-6)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="references"):
            corpus_cer(["a"], ["a", "b"])

    def test_full_report_keys(self):
        report = evaluate_transcriptions(["ABC"], ["abc"])
        assert report["exact_match"] == 1.0
        assert report["n_samples"] == 1.0
        assert set(report) >= {"cer", "wer", "cer_per_sample_mean", "exact_match"}

    def test_corpus_wer_totals(self):
        assert corpus_wer(["a b", "c"], ["a x", "c"], normalize=False) == pytest.approx(1 / 3)
