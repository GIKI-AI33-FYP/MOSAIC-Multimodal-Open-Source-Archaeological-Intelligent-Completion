"""Rendering, transforms, datasets, collation and loader construction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mosaic.data.build import build_dataloader, build_dataset, split_config
from mosaic.data.datasets import (
    ToyShapesDataset,
    collate_completion,
    deterministic_split,
)
from mosaic.data.datasets.toy import SHAPE_FAMILIES, generate_shape
from mosaic.data.render import (
    look_at_axes,
    render_multiview,
    render_point_cloud,
    to_uint8,
)
from mosaic.data.transforms import (
    Compose,
    Jitter,
    RandomMirror,
    RandomRotateZ,
    RandomScale,
    build_transforms,
)


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
class TestRender:
    def test_output_shape_and_range(self, sphere_points):
        image = render_point_cloud(sphere_points, image_size=64)
        assert image.shape == (64, 64, 3)
        assert image.dtype == np.float32
        assert 0.0 <= image.min() and image.max() <= 1.0

    def test_multiview_stacks_the_product_of_angles(self, sphere_points):
        views = render_multiview(
            sphere_points, elevations=[0.0, 30.0], azimuths=[0.0, 90.0, 180.0],
            image_size=32,
        )
        assert views.shape == (6, 32, 32, 3)

    def test_object_is_actually_drawn(self, sphere_points):
        image = render_point_cloud(sphere_points, image_size=64, background=0.0)
        assert (image > 0).any(), "render is empty"
        # A unit sphere at this framing should cover a decent chunk of the frame.
        assert 0.1 < (image[:, :, 0] > 0).mean() < 0.95

    def test_deterministic(self, sphere_points):
        a = render_point_cloud(sphere_points, image_size=32)
        b = render_point_cloud(sphere_points, image_size=32)
        assert np.array_equal(a, b)

    def test_different_azimuths_differ(self, cube_points):
        a = render_point_cloud(cube_points, image_size=48, azimuth=0.0)
        b = render_point_cloud(cube_points, image_size=48, azimuth=90.0)
        assert not np.allclose(a, b)

    def test_silhouette_mode_is_binary(self, sphere_points):
        image = render_point_cloud(sphere_points, image_size=32, mode="silhouette")
        assert set(np.unique(image)).issubset({0.0, 1.0})

    def test_depth_mode_has_gradations(self, sphere_points):
        image = render_point_cloud(sphere_points, image_size=64, mode="depth")
        assert len(np.unique(image)) > 10

    def test_nearer_points_are_brighter(self):
        """Painter's algorithm sanity: a near point must overwrite a far one at
        the same pixel, not the other way round."""
        # Two points on the camera axis at azimuth 0 (camera on +x).
        points = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
        image = render_point_cloud(
            points, image_size=33, elevation=0.0, azimuth=0.0, point_radius=1,
            mode="depth", scale=2.0,
        )
        centre = image[16, 16, 0]
        assert centre == pytest.approx(1.0, abs=1e-5), "far point overwrote the near one"

    def test_empty_cloud_returns_background(self):
        image = render_point_cloud(np.zeros((0, 3), dtype=np.float32), image_size=16)
        assert image.shape == (16, 16, 3) and (image == 0).all()

    def test_invalid_mode_raises(self, sphere_points):
        with pytest.raises(ValueError, match="mode must be"):
            render_point_cloud(sphere_points, mode="ray_traced")

    def test_camera_basis_is_orthonormal(self):
        for elev in (-89.0, 0.0, 20.0, 89.0):
            for azim in (0.0, 45.0, 270.0):
                right, up, forward = look_at_axes(elev, azim)
                for vec in (right, up, forward):
                    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-6)
                assert np.dot(right, up) == pytest.approx(0.0, abs=1e-6)
                assert np.dot(right, forward) == pytest.approx(0.0, abs=1e-6)

    def test_top_down_view_does_not_degenerate(self):
        """elevation=90 makes the world-up reference parallel to forward."""
        right, up, forward = look_at_axes(90.0, 0.0)
        assert np.isfinite(right).all() and np.isfinite(up).all()

    def test_to_uint8(self, sphere_points):
        image = to_uint8(render_point_cloud(sphere_points, image_size=16))
        assert image.dtype == np.uint8 and image.max() <= 255


# ----------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------
class TestTransforms:
    def _sample(self):
        rng = np.random.default_rng(0)
        complete = rng.normal(size=(64, 3)).astype(np.float32)
        return {"partial": complete[:32].copy(), "complete": complete}

    def test_rotation_is_identical_for_partial_and_complete(self):
        """The single most damaging silent bug this API prevents: if partial and
        complete were rotated independently, the supervision target would no
        longer correspond to the input at all."""
        sample = self._sample()
        original_partial = sample["partial"].copy()
        out = RandomRotateZ()(sample, np.random.default_rng(3))

        # The first 32 complete points ARE the partial points, so after a shared
        # rotation they must still coincide.
        assert np.allclose(out["partial"], out["complete"][:32], atol=1e-5)
        assert not np.allclose(out["partial"], original_partial)

    def test_rotate_z_preserves_z(self):
        sample = self._sample()
        z_before = sample["complete"][:, 2].copy()
        out = RandomRotateZ()(sample, np.random.default_rng(1))
        assert np.allclose(out["complete"][:, 2], z_before, atol=1e-5)

    def test_scale_applies_the_same_factor_to_both(self):
        sample = self._sample()
        partial_before = sample["partial"].copy()
        out = RandomScale(scale_range=(2.0, 2.0))(sample, np.random.default_rng(0))
        assert np.allclose(out["partial"], partial_before * 2.0, atol=1e-5)
        assert np.allclose(out["complete"][:32], out["partial"], atol=1e-5)

    def test_jitter_touches_only_the_partial(self):
        """The target is ground truth; noising it would teach the model to
        reproduce scanner noise."""
        sample = self._sample()
        complete_before = sample["complete"].copy()
        out = Jitter(sigma=0.1, clip=0.5)(sample, np.random.default_rng(0))
        assert np.array_equal(out["complete"], complete_before)
        assert not np.array_equal(out["partial"], complete_before[:32])

    def test_mirror_flips_both_streams(self):
        sample = self._sample()
        out = RandomMirror(probability=1.0, axes=(0,))(sample, np.random.default_rng(0))
        assert np.allclose(out["complete"][:32], out["partial"], atol=1e-5)

    def test_probability_zero_is_a_noop(self):
        sample = self._sample()
        before = sample["complete"].copy()
        out = RandomRotateZ(probability=0.0)(sample, np.random.default_rng(0))
        assert np.array_equal(out["complete"], before)

    def test_compose_chains(self):
        composed = build_transforms(
            [{"name": "random_rotate_z"}, {"name": "random_scale", "scale_range": [1.0, 1.0]}]
        )
        assert isinstance(composed, Compose) and len(composed) == 2

    def test_build_none_disables(self):
        assert build_transforms(None) is None
        assert build_transforms([]) is None

    def test_unknown_transform_raises(self):
        with pytest.raises(KeyError, match="Unknown transform"):
            build_transforms(["teleport"])


# ----------------------------------------------------------------------
# Toy dataset
# ----------------------------------------------------------------------
class TestToyShapes:
    @pytest.mark.parametrize("category", SHAPE_FAMILIES)
    def test_every_shape_generates(self, category, rng):
        points = generate_shape(category, 512, rng)
        assert points.shape == (512, 3)
        assert points.dtype == np.float32
        assert np.isfinite(points).all()
        # Non-degenerate: it must actually occupy 3D space.
        assert points.std(axis=0).min() > 1e-3

    def test_unknown_shape_raises(self, rng):
        with pytest.raises(ValueError, match="Unknown shape"):
            generate_shape("obelisk", 100, rng)

    def test_sample_structure(self):
        ds = ToyShapesDataset(n_samples=4, n_partial=64, n_complete=128)
        sample = ds[0]
        assert sample["partial"].shape == (64, 3)
        assert sample["complete"].shape == (128, 3)
        assert sample["partial"].dtype == torch.float32
        assert "images" not in sample
        assert sample["meta"]["category"] in SHAPE_FAMILIES

    def test_render_images_shape_is_channels_first(self):
        ds = ToyShapesDataset(
            n_samples=2, n_partial=64, n_complete=128, render_images=True,
            render={"image_size": 32, "azimuths": [0.0, 180.0], "elevations": [10.0]},
        )
        images = ds[0]["images"]
        assert images.shape == (2, 3, 32, 32)
        assert 0.0 <= float(images.min()) and float(images.max()) <= 1.0

    def test_val_split_is_deterministic(self):
        """Model selection must compare models, not fragment-sampling luck."""
        ds = ToyShapesDataset(n_samples=4, split="val", n_partial=64, n_complete=128)
        assert torch.equal(ds[0]["partial"], ds[0]["partial"])
        again = ToyShapesDataset(n_samples=4, split="val", n_partial=64, n_complete=128)
        assert torch.equal(ds[0]["partial"], again[0]["partial"])

    def test_train_split_varies_between_epochs(self):
        """Fresh damage each epoch is the augmentation that matters most."""
        ds = ToyShapesDataset(n_samples=4, split="train", n_partial=64, n_complete=128)
        assert not torch.equal(ds[0]["partial"], ds[0]["partial"])

    def test_partial_is_a_subset_of_the_complete_object(self):
        """Fragmentation must remove points, never invent them."""
        ds = ToyShapesDataset(
            n_samples=1, split="val", n_partial=128, n_complete=2048, transforms=None
        )
        sample = ds[0]
        distances = torch.cdist(sample["partial"], sample["complete"])
        # Every partial point should sit essentially on the complete surface.
        assert distances.min(dim=1).values.max().item() < 0.15

    def test_normalisation_puts_points_in_the_unit_sphere(self):
        ds = ToyShapesDataset(n_samples=2, split="val", n_partial=64, n_complete=128)
        norms = ds[0]["complete"].norm(dim=-1)
        assert norms.max().item() <= 1.01

    def test_meta_records_keep_ratio_and_source(self):
        ds = ToyShapesDataset(n_samples=2, split="val", n_partial=64, n_complete=128)
        meta = ds[0]["meta"]
        assert 0.0 < meta["keep_ratio"] <= 1.0
        assert meta["partial_source"] == "synthetic"
        assert meta["scale"] > 0

    def test_unknown_category_raises(self):
        with pytest.raises(ValueError, match="Unknown toy categories"):
            ToyShapesDataset(n_samples=2, categories=["spaceship"])

    def test_fragmenter_can_be_disabled(self):
        ds = ToyShapesDataset(
            n_samples=1, split="val", n_partial=64, n_complete=128, fragmenter=None
        )
        assert ds[0]["meta"]["keep_ratio"] == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Collation and loaders
# ----------------------------------------------------------------------
class TestCollate:
    def test_stacks_tensors_and_keeps_meta_as_list(self):
        batch = [
            {"partial": torch.zeros(4, 3), "complete": torch.ones(8, 3), "meta": {"id": "a"}},
            {"partial": torch.zeros(4, 3), "complete": torch.ones(8, 3), "meta": {"id": "b"}},
        ]
        out = collate_completion(batch)
        assert out["partial"].shape == (2, 4, 3)
        assert isinstance(out["meta"], list) and out["meta"][1]["id"] == "b"

    def test_inconsistent_shapes_give_an_actionable_error(self):
        batch = [
            {"partial": torch.zeros(4, 3), "meta": {}},
            {"partial": torch.zeros(5, 3), "meta": {}},
        ]
        with pytest.raises(ValueError, match="n_partial"):
            collate_completion(batch)

    def test_empty_batch_raises(self):
        with pytest.raises(ValueError, match="empty batch"):
            collate_completion([])


class TestBuilders:
    def test_split_config_merges_shared_and_per_split(self):
        cfg = {"name": "toy_shapes", "n_partial": 64, "train": {"n_samples": 8}}
        merged = split_config(cfg, "train")
        assert merged["n_partial"] == 64
        assert merged["n_samples"] == 8
        assert merged["split"] == "train"

    def test_per_split_overrides_shared(self):
        cfg = {"name": "toy_shapes", "n_partial": 64, "val": {"n_partial": 32}}
        assert split_config(cfg, "val")["n_partial"] == 32

    def test_build_dataset_requires_a_name(self):
        with pytest.raises(KeyError, match="'name'"):
            build_dataset({"n_partial": 64}, "train")

    def test_loader_keys_do_not_leak_into_the_dataset(self, tiny_data_cfg):
        """batch_size etc. are DataLoader arguments; passing them to the Dataset
        constructor would raise a TypeError."""
        dataset = build_dataset(tiny_data_cfg, "train")
        assert len(dataset) == 8

    def test_dataloader_yields_correct_shapes(self, tiny_data_cfg):
        loader = build_dataloader(tiny_data_cfg, "train")
        batch = next(iter(loader))
        assert batch["partial"].shape == (2, 128, 3)
        assert batch["complete"].shape == (2, 256, 3)
        assert len(batch["meta"]) == 2

    def test_drop_last_disabled_when_it_would_empty_the_loader(self, tiny_data_cfg):
        cfg = dict(tiny_data_cfg)
        cfg["batch_size"] = 64  # larger than the 8-sample dataset
        loader = build_dataloader(cfg, "train")
        assert len(list(loader)) == 1

    def test_val_loader_does_not_shuffle_by_default(self, tiny_data_cfg):
        loader = build_dataloader(tiny_data_cfg, "val")
        from torch.utils.data import SequentialSampler

        assert isinstance(loader.sampler, SequentialSampler)


class TestDeterministicSplit:
    def test_splits_are_disjoint_and_cover_everything(self):
        items = [f"item_{i}" for i in range(500)]
        train = set(deterministic_split(items, "train", seed=0))
        val = set(deterministic_split(items, "val", seed=0))
        test = set(deterministic_split(items, "test", seed=0))
        assert not (train & val) and not (train & test) and not (val & test)
        assert len(train | val | test) == len(items)

    def test_ratios_are_approximately_respected(self):
        items = [f"item_{i}" for i in range(2000)]
        train = deterministic_split(items, "train", ratios=(0.8, 0.1, 0.1), seed=0)
        assert 0.75 < len(train) / len(items) < 0.85

    def test_adding_items_does_not_move_existing_ones(self):
        """Hash bucketing, not shuffling: growing the dataset later must not
        leak yesterday's test items into today's training set."""
        before = set(deterministic_split([f"i{n}" for n in range(100)], "test", seed=0))
        after = set(deterministic_split([f"i{n}" for n in range(200)], "test", seed=0))
        assert before <= after

    def test_all_returns_everything(self):
        items = ["a", "b", "c"]
        assert deterministic_split(items, "all") == items

    def test_invalid_split_and_ratios_raise(self):
        with pytest.raises(ValueError, match="split must be"):
            deterministic_split(["a"], "holdout")
        with pytest.raises(ValueError, match="three values"):
            deterministic_split(["a"], "train", ratios=(0.5, 0.5))
