"""Benchmark dataset readers, exercised against synthetic mini-copies.

The real ShapeNet-55 / PCN / Breaking Bad downloads are tens of gigabytes and
are not in CI, but their *directory layouts* are fixed and public. Building a
three-file mock of each layout catches the errors that actually happen -
wrong path template, split file misread, category filter inverted - without
needing the data.

What these cannot catch is a mismatch between the documented layout and what
the archive really contains. Verify that once, by hand, when the data lands.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mosaic.data.datasets import (
    BreakingBadDataset,
    PCNDataset,
    PointCloudDirDataset,
    ShapeNet55Dataset,
)


# ----------------------------------------------------------------------
# ShapeNet-55 (PoinTr layout)
# ----------------------------------------------------------------------
@pytest.fixture
def shapenet_root(tmp_path):
    root = tmp_path / "shapenet"
    pc_dir = root / "shapenet_pc"
    list_dir = root / "ShapeNet-55"
    pc_dir.mkdir(parents=True)
    list_dir.mkdir(parents=True)

    entries = []
    rng = np.random.default_rng(0)
    for taxonomy in ("02691156", "03001627"):
        for i in range(10):
            name = f"{taxonomy}-model{i:02d}.npy"
            np.save(pc_dir / name, rng.normal(size=(512, 3)).astype(np.float32))
            entries.append(name)

    (list_dir / "train.txt").write_text("\n".join(entries[:16]), encoding="utf-8")
    (list_dir / "test.txt").write_text("\n".join(entries[16:]), encoding="utf-8")
    return root


class TestShapeNet55:
    def test_reads_the_split_file(self, shapenet_root):
        ds = ShapeNet55Dataset(root=shapenet_root, split="test", n_partial=64,
                               n_complete=128)
        assert len(ds) == 4

    def test_carves_a_val_split_out_of_train(self, shapenet_root):
        """The release ships no val split; model selection must never touch
        test, so we take a deterministic slice of train."""
        train = ShapeNet55Dataset(root=shapenet_root, split="train", n_partial=64,
                                  n_complete=128, val_fraction=0.25)
        val = ShapeNet55Dataset(root=shapenet_root, split="val", n_partial=64,
                                n_complete=128, val_fraction=0.25)
        assert len(train) + len(val) == 16
        assert set(train.entries).isdisjoint(set(val.entries))

    def test_sample_is_well_formed(self, shapenet_root):
        ds = ShapeNet55Dataset(root=shapenet_root, split="test", n_partial=64,
                               n_complete=128)
        sample = ds[0]
        assert sample["partial"].shape == (64, 3)
        assert sample["complete"].shape == (128, 3)
        assert sample["meta"]["category"] in ("02691156", "03001627")
        assert sample["meta"]["dataset"] == "shapenet55"

    def test_category_filter(self, shapenet_root):
        ds = ShapeNet55Dataset(root=shapenet_root, split="train", categories=["02691156"],
                               n_partial=64, n_complete=128)
        assert all(e.startswith("02691156") for e in ds.entries)

    def test_limit(self, shapenet_root):
        ds = ShapeNet55Dataset(root=shapenet_root, split="train", limit=3,
                               n_partial=64, n_complete=128)
        assert len(ds) == 3

    def test_missing_split_file_is_actionable(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="PoinTr data layout"):
            ShapeNet55Dataset(root=tmp_path / "nothing")

    def test_empty_category_filter_raises(self, shapenet_root):
        with pytest.raises(ValueError, match="is empty"):
            ShapeNet55Dataset(root=shapenet_root, split="train", categories=["99999999"])

    def test_fragmentation_is_applied(self, shapenet_root):
        """ShapeNet-55 ships complete clouds only; the partial must be
        synthesised, not copied."""
        ds = ShapeNet55Dataset(root=shapenet_root, split="test", n_partial=64,
                               n_complete=128)
        assert ds[0]["meta"]["partial_source"] == "synthetic"
        assert ds[0]["meta"]["keep_ratio"] < 1.0


# ----------------------------------------------------------------------
# PCN
# ----------------------------------------------------------------------
@pytest.fixture
def pcn_root(tmp_path):
    root = tmp_path / "pcn"
    root.mkdir()
    taxonomy = [
        {"taxonomy_id": "02691156", "train": ["m0", "m1"], "val": ["m2"], "test": ["m3"]},
        {"taxonomy_id": "03001627", "train": ["m4"], "val": [], "test": ["m5"]},
    ]
    (root / "PCN.json").write_text(json.dumps(taxonomy), encoding="utf-8")
    return root


class TestPCN:
    def test_reads_the_official_split(self, pcn_root):
        ds = PCNDataset(root=pcn_root, split="train", n_partial=64, n_complete=128)
        assert len(ds) == 3
        assert ("02691156", "m0") in ds.samples

    def test_category_filter(self, pcn_root):
        ds = PCNDataset(root=pcn_root, split="train", categories=["03001627"],
                        n_partial=64, n_complete=128)
        assert ds.samples == [("03001627", "m4")]

    def test_path_template_matches_the_release_layout(self, pcn_root):
        ds = PCNDataset(root=pcn_root, split="test", view=3, n_partial=64, n_complete=128)
        partial, complete = ds._paths(0)
        assert partial.as_posix().endswith("test/partial/02691156/m3/03.pcd")
        assert complete.as_posix().endswith("test/complete/02691156/m3.pcd")

    def test_random_view_stays_in_range(self, pcn_root):
        ds = PCNDataset(root=pcn_root, split="test", view="random", n_views=8,
                        n_partial=64, n_complete=128)
        views = {int(ds._paths(0)[0].stem) for _ in range(40)}
        assert views and max(views) < 8

    def test_fragmenter_is_forced_off(self, pcn_root):
        """PCN partials are real scans; synthesising extra damage on top would
        make the numbers incomparable with published PCN results."""
        ds = PCNDataset(root=pcn_root, split="train", fragmenter="composite",
                        n_partial=64, n_complete=128)
        assert ds.fragmenter is None

    def test_missing_split_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="PCN split file"):
            PCNDataset(root=tmp_path)

    def test_empty_split_raises(self, pcn_root):
        with pytest.raises(ValueError, match="is empty"):
            PCNDataset(root=pcn_root, split="val", categories=["03001627"])


# ----------------------------------------------------------------------
# Breaking Bad
# ----------------------------------------------------------------------
@pytest.fixture
def breaking_bad_root(tmp_path):
    root = tmp_path / "breaking_bad"
    for category in ("BeerBottle", "Bowl"):
        for obj in range(4):
            fracture = root / "artifact" / category / f"obj{obj}" / "fractured_0"
            fracture.mkdir(parents=True)
            for piece in range(3):
                (fracture / f"piece_{piece}.obj").write_text("", encoding="utf-8")
    return root


class TestBreakingBad:
    def test_discovers_fracture_instances(self, breaking_bad_root):
        ds = BreakingBadDataset(root=breaking_bad_root, subset="artifact", split="all",
                                n_partial=64, n_complete=128)
        assert len(ds) == 8

    def test_splits_are_disjoint(self, breaking_bad_root):
        splits = {}
        for split in ("train", "val", "test"):
            try:
                ds = BreakingBadDataset(root=breaking_bad_root, subset="artifact",
                                        split=split, n_partial=64, n_complete=128)
                splits[split] = {str(p) for p in ds.fractures}
            except ValueError:
                splits[split] = set()  # a tiny mock can starve a split
        all_items = [item for items in splits.values() for item in items]
        assert len(all_items) == len(set(all_items)), "splits overlap"

    def test_metadata_carries_the_category(self, breaking_bad_root):
        ds = BreakingBadDataset(root=breaking_bad_root, subset="artifact", split="all",
                                n_partial=64, n_complete=128)
        assert ds._meta(0)["category"] in ("BeerBottle", "Bowl")
        assert ds._meta(0)["dataset"] == "breaking_bad"

    def test_fragmenter_is_forced_off(self, breaking_bad_root):
        """Damage comes from the real fracture simulation, not from us."""
        ds = BreakingBadDataset(root=breaking_bad_root, subset="artifact", split="all",
                                fragmenter="voronoi", n_partial=64, n_complete=128)
        assert ds.fragmenter is None

    def test_missing_subset_is_actionable(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="fractured"):
            BreakingBadDataset(root=tmp_path, subset="artifact")


# ----------------------------------------------------------------------
# Baked point-cloud directories
# ----------------------------------------------------------------------
class TestPointCloudDir:
    @pytest.fixture
    def cloud_root(self, tmp_path, rng):
        root = tmp_path / "clouds"
        for category in ("amphora", "krater"):
            (root / category).mkdir(parents=True)
            for i in range(6):
                np.save(root / category / f"{i}.npy",
                        rng.normal(size=(256, 3)).astype(np.float32))
        return root

    def test_loads_and_fragments(self, cloud_root):
        ds = PointCloudDirDataset(root=cloud_root, split="all", n_partial=64,
                                  n_complete=128)
        assert len(ds) == 12
        sample = ds[0]
        assert sample["partial"].shape == (64, 3)
        assert sample["meta"]["category"] in ("amphora", "krater")

    def test_samples_per_cloud_multiplies_the_epoch(self, cloud_root):
        """The plan's '5-10 fragment pairs per artifact' without duplicating a
        single byte on disk."""
        ds = PointCloudDirDataset(root=cloud_root, split="all", samples_per_cloud=5,
                                  n_partial=64, n_complete=128)
        assert len(ds) == 60
        assert ds._file(0) == ds._file(4)
        assert ds._file(0) != ds._file(5)

    def test_explicit_file_list_overrides_hashing(self, cloud_root):
        listing = cloud_root / "my_split.txt"
        listing.write_text("amphora/0.npy\nkrater/1.npy\n", encoding="utf-8")
        ds = PointCloudDirDataset(root=cloud_root, file_list=listing, n_partial=64,
                                  n_complete=128)
        assert len(ds) == 2

    def test_bad_file_list_is_actionable(self, cloud_root):
        listing = cloud_root / "bad.txt"
        listing.write_text("does/not/exist.npy\n", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="do not exist"):
            PointCloudDirDataset(root=cloud_root, file_list=listing)

    def test_empty_root_raises(self, tmp_path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(FileNotFoundError, match="No point cloud files"):
            PointCloudDirDataset(root=tmp_path / "empty")
