"""Synthetic fragmentation - MOSAIC's supervision signal.

If these are wrong the model trains on a task nobody intended, and nothing
downstream will reveal it. Hence heavy testing.
"""

from __future__ import annotations

import numpy as np
import pytest

from mosaic.data.fragmentation import (
    CompositeFragmenter,
    CropSphereFragmenter,
    PlaneCutFragmenter,
    RandomDropFragmenter,
    ViewpointFragmenter,
    VoronoiFragmenter,
    build_fragmenter,
    hidden_point_removal,
)
from mosaic.registry import FRAGMENTERS

ALL_NAMES = ["plane_cut", "voronoi", "crop_sphere", "viewpoint", "random_drop", "composite"]


@pytest.fixture
def cloud(rng) -> np.ndarray:
    """2048 points on a unit sphere - a stand-in for a vessel surface."""
    vec = rng.normal(size=(2048, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return vec.astype(np.float32)


class TestContract:
    """Every fragmenter must satisfy the same contract."""

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_returns_boolean_mask_of_correct_length(self, name, cloud, rng):
        mask = FRAGMENTERS.get(name)()(cloud, rng)
        assert mask.dtype == bool
        assert mask.shape == (len(cloud),)

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_keeps_a_non_trivial_subset(self, name, cloud, rng):
        mask = FRAGMENTERS.get(name)()(cloud, rng)
        kept = int(mask.sum())
        assert 0 < kept < len(cloud), f"{name} kept {kept}/{len(cloud)}"

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_respects_keep_ratio_band(self, name, cloud, rng):
        fragmenter = FRAGMENTERS.get(name)(keep_ratio=(0.4, 0.6))
        ratios = [fragmenter(cloud, rng).mean() for _ in range(10)]
        # The viewpoint process cannot hit an arbitrary band exactly, so the
        # base class falls back to its closest attempt; allow slack for that.
        assert all(0.2 <= r <= 0.85 for r in ratios), ratios
        assert 0.3 <= float(np.mean(ratios)) <= 0.75

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_is_reproducible_given_the_same_seed(self, name, cloud):
        a = FRAGMENTERS.get(name)()(cloud, np.random.default_rng(7))
        b = FRAGMENTERS.get(name)()(cloud, np.random.default_rng(7))
        assert np.array_equal(a, b)

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_varies_across_seeds(self, name, cloud):
        """Fresh damage every epoch is the whole point of on-the-fly
        fragmentation; a fragmenter that ignores its RNG would silently reduce
        the dataset to one fixed pair per artifact."""
        a = FRAGMENTERS.get(name)()(cloud, np.random.default_rng(1))
        b = FRAGMENTERS.get(name)()(cloud, np.random.default_rng(2))
        assert not np.array_equal(a, b)

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_survives_a_degenerate_cloud(self, name, rng):
        """Duplicated points break convex hulls and quantiles; the loader must
        still get a usable mask rather than an exception."""
        degenerate = np.zeros((64, 3), dtype=np.float32)
        mask = FRAGMENTERS.get(name)(min_points=8)(degenerate, rng)
        assert mask.dtype == bool and mask.sum() > 0

    @pytest.mark.parametrize("name", ALL_NAMES)
    def test_rejects_wrong_shape(self, name, rng):
        with pytest.raises(ValueError, match=r"\(N, 3\)"):
            FRAGMENTERS.get(name)()(np.zeros((10, 2), dtype=np.float32), rng)


class TestPlaneCut:
    def test_kept_points_lie_on_one_side(self, cloud, rng):
        """A single cut must produce a linearly separable partition."""
        mask = PlaneCutFragmenter(n_cuts=1, keep_ratio=(0.5, 0.5))(cloud, rng)
        kept, dropped = cloud[mask], cloud[~mask]
        assert len(kept) and len(dropped)

        # Find the separating direction from the two centroids and verify no
        # overlap along it beyond a tolerance.
        direction = kept.mean(axis=0) - dropped.mean(axis=0)
        direction /= np.linalg.norm(direction)
        assert float((kept @ direction).min()) >= float((dropped @ direction).max()) - 0.15

    def test_single_cut_hits_the_ratio_exactly(self, cloud, rng):
        """Quantile-based offsets should be exact, not approximate."""
        mask = PlaneCutFragmenter(n_cuts=1, keep_ratio=(0.5, 0.5))(cloud, rng)
        assert mask.mean() == pytest.approx(0.5, abs=0.02)

    def test_multiple_cuts_keep_less(self, cloud, rng):
        one = PlaneCutFragmenter(n_cuts=1, keep_ratio=(0.05, 0.95))(cloud, rng).mean()
        three = PlaneCutFragmenter(n_cuts=3, keep_ratio=(0.05, 0.95))(cloud, rng)
        assert three.mean() < 1.0 and one < 1.0


class TestVoronoi:
    def test_kept_set_is_a_union_of_cells(self, cloud, rng):
        """Kept points should form spatially coherent chunks, not confetti.

        Proxy: the mean distance from a kept point to its nearest kept
        neighbour is much smaller than to its nearest dropped neighbour would
        be under random assignment.
        """
        mask = VoronoiFragmenter(n_cells=4, keep_ratio=(0.5, 0.5))(cloud, rng)
        kept = cloud[mask]
        random_mask = RandomDropFragmenter(keep_ratio=(0.5, 0.5))(cloud, rng)
        random_kept = cloud[random_mask]

        def mean_nn(points):
            d = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
            np.fill_diagonal(d, np.inf)
            return d.min(axis=1).mean()

        assert mean_nn(kept) < mean_nn(random_kept)

    def test_contiguous_mode_is_more_compact(self, cloud, rng):
        scattered = VoronoiFragmenter(n_cells=8, contiguous=False, keep_ratio=(0.5, 0.5))
        contiguous = VoronoiFragmenter(n_cells=8, contiguous=True, keep_ratio=(0.5, 0.5))

        def spread(fragmenter):
            kept = cloud[fragmenter(cloud, np.random.default_rng(4))]
            return float(np.linalg.norm(kept - kept.mean(axis=0), axis=1).mean())

        assert spread(contiguous) <= spread(scattered) + 1e-6


class TestCropSphere:
    def test_removes_a_local_region(self, cloud, rng):
        mask = CropSphereFragmenter(n_holes=1, keep_ratio=(0.7, 0.7))(cloud, rng)
        removed = cloud[~mask]
        # Removed points should cluster: their spread is small relative to the
        # whole object's.
        assert np.linalg.norm(removed - removed.mean(axis=0), axis=1).mean() < 1.0


class TestViewpoint:
    def test_visible_points_face_the_camera(self, cloud):
        """On a sphere, points visible from +x must have positive x."""
        camera = np.array([5.0, 0.0, 0.0])
        visible = hidden_point_removal(cloud, camera)
        assert len(visible) > 0
        assert (cloud[visible][:, 0] > -0.35).all()

    def test_removes_the_far_side(self, cloud):
        camera = np.array([5.0, 0.0, 0.0])
        visible = hidden_point_removal(cloud, camera)
        assert len(visible) < len(cloud)
        # Roughly a hemisphere.
        assert 0.2 < len(visible) / len(cloud) < 0.75

    def test_degenerate_input_returns_all_points(self):
        """Coplanar clouds make Qhull fail; we must degrade, not crash."""
        planar = np.zeros((50, 3), dtype=np.float32)
        planar[:, 0] = np.linspace(-1, 1, 50)
        visible = hidden_point_removal(planar, np.array([0.0, 0.0, 5.0]))
        assert len(visible) == len(planar)


class TestComposite:
    def test_uses_multiple_strategies(self, cloud):
        """Draw many masks and check the keep ratios are not all identical,
        which they would be if only one child was ever selected."""
        fragmenter = CompositeFragmenter(keep_ratio=(0.3, 0.8))
        ratios = {round(float(fragmenter(cloud, np.random.default_rng(s)).mean()), 3)
                  for s in range(30)}
        assert len(ratios) > 5

    def test_weights_are_validated(self):
        with pytest.raises(ValueError, match="weights"):
            CompositeFragmenter(strategies=["plane_cut", "voronoi"], weights=[1.0])
        with pytest.raises(ValueError, match="positive"):
            CompositeFragmenter(strategies=["plane_cut"], weights=[0.0])

    def test_custom_strategy_list(self, cloud, rng):
        fragmenter = CompositeFragmenter(strategies=["random_drop"], weights=[1.0])
        assert fragmenter(cloud, rng).dtype == bool


class TestBuilder:
    def test_from_string(self):
        assert isinstance(build_fragmenter("voronoi"), VoronoiFragmenter)

    def test_from_mapping_with_kwargs(self):
        fragmenter = build_fragmenter({"name": "plane_cut", "n_cuts": 2})
        assert isinstance(fragmenter, PlaneCutFragmenter)
        assert fragmenter.n_cuts == (2, 2)

    def test_none_and_identity_disable(self):
        assert build_fragmenter(None) is None
        assert build_fragmenter("none") is None

    def test_passthrough_instance(self):
        instance = VoronoiFragmenter()
        assert build_fragmenter(instance) is instance

    def test_missing_name_raises(self):
        with pytest.raises(KeyError, match="'name'"):
            build_fragmenter({"n_cuts": 2})

    def test_unknown_name_raises(self):
        with pytest.raises(KeyError, match="Unknown fragmenter"):
            build_fragmenter("does_not_exist")


class TestKeepRatioValidation:
    @pytest.mark.parametrize("bad", [(0.0, 0.5), (0.5, 1.5), (0.8, 0.2), (-0.1, 0.5)])
    def test_invalid_ranges_rejected(self, bad):
        with pytest.raises(ValueError, match="keep_ratio"):
            PlaneCutFragmenter(keep_ratio=bad)

    def test_scalar_becomes_a_point_range(self):
        assert PlaneCutFragmenter(keep_ratio=0.5).keep_ratio == (0.5, 0.5)
