"""Geometry IO: PLY round-trips, format dispatch, file discovery.

The PLY reader is hand-written (to avoid a hard trimesh dependency), so it gets
tested against both the ascii and binary layouts we emit.
"""

from __future__ import annotations

import numpy as np
import pytest

from mosaic.utils.io import (
    MESH_EXTENSIONS,
    find_geometry_files,
    load_point_cloud,
    read_ply,
    save_point_cloud,
    write_ply,
)


@pytest.fixture
def points(rng) -> np.ndarray:
    return rng.normal(size=(128, 3)).astype(np.float32)


class TestPLY:
    def test_binary_roundtrip(self, tmp_path, points):
        path = write_ply(points, tmp_path / "cloud.ply", binary=True)
        assert np.allclose(read_ply(path), points, atol=1e-6)

    def test_ascii_roundtrip(self, tmp_path, points):
        path = write_ply(points, tmp_path / "cloud.ply", binary=False)
        assert np.allclose(read_ply(path), points, atol=1e-5)

    def test_binary_is_smaller_than_ascii(self, tmp_path, points):
        binary = write_ply(points, tmp_path / "b.ply", binary=True)
        ascii_path = write_ply(points, tmp_path / "a.ply", binary=False)
        assert binary.stat().st_size < ascii_path.stat().st_size

    def test_header_declares_the_right_count(self, tmp_path, points):
        path = write_ply(points, tmp_path / "c.ply", binary=False)
        header = path.read_text(encoding="ascii")[:200]
        assert f"element vertex {len(points)}" in header

    def test_creates_parent_directories(self, tmp_path, points):
        path = write_ply(points, tmp_path / "deep" / "nested" / "c.ply")
        assert path.is_file()

    def test_single_point(self, tmp_path):
        single = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        path = write_ply(single, tmp_path / "one.ply", binary=False)
        assert np.allclose(read_ply(path), single, atol=1e-5)

    def test_truncated_header_raises(self, tmp_path):
        (tmp_path / "bad.ply").write_bytes(b"ply\nformat ascii 1.0\n")
        with pytest.raises(ValueError, match="end_header"):
            read_ply(tmp_path / "bad.ply")


class TestPointCloudIO:
    @pytest.mark.parametrize("suffix", [".npy", ".npz", ".xyz", ".ply"])
    def test_roundtrip_by_extension(self, tmp_path, points, suffix):
        path = save_point_cloud(points, tmp_path / f"cloud{suffix}")
        loaded = load_point_cloud(path)
        assert loaded.shape == points.shape
        assert loaded.dtype == np.float32
        assert np.allclose(loaded, points, atol=1e-5)

    def test_unsupported_write_format_raises(self, tmp_path, points):
        with pytest.raises(ValueError, match="Unsupported"):
            save_point_cloud(points, tmp_path / "cloud.obj")

    def test_unsupported_read_format_raises(self, tmp_path):
        (tmp_path / "cloud.wat").write_text("nope", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            load_point_cloud(tmp_path / "cloud.wat")

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_point_cloud(tmp_path / "absent.npy")

    def test_extra_columns_are_dropped(self, tmp_path, rng):
        """Some exports carry xyz + normals or xyz + rgb."""
        six_col = rng.normal(size=(32, 6)).astype(np.float32)
        np.save(tmp_path / "c.npy", six_col)
        loaded = load_point_cloud(tmp_path / "c.npy")
        assert loaded.shape == (32, 3)
        assert np.allclose(loaded, six_col[:, :3])

    def test_malformed_array_raises(self, tmp_path):
        np.save(tmp_path / "c.npy", np.zeros((10, 2), dtype=np.float32))
        with pytest.raises(ValueError, match=r"\(N, >=3\)"):
            load_point_cloud(tmp_path / "c.npy")

    def test_npz_falls_back_to_the_first_array(self, tmp_path, points):
        np.savez(tmp_path / "c.npz", some_other_key=points)
        assert load_point_cloud(tmp_path / "c.npz").shape == points.shape


class TestFileDiscovery:
    def _make_tree(self, root):
        (root / "vases").mkdir(parents=True)
        (root / "bowls").mkdir(parents=True)
        for path in [
            root / "vases" / "a.obj",
            root / "vases" / "b.ply",
            root / "bowls" / "c.obj",
            root / "notes.txt",
            root / "vases" / "d.OBJ",  # case variation
        ]:
            path.write_text("", encoding="utf-8")

    def test_finds_only_matching_extensions(self, tmp_path):
        self._make_tree(tmp_path)
        found = find_geometry_files(tmp_path, MESH_EXTENSIONS)
        names = {p.name for p in found}
        assert "notes.txt" not in names
        assert {"a.obj", "b.ply", "c.obj"} <= names

    def test_extension_matching_is_case_insensitive(self, tmp_path):
        self._make_tree(tmp_path)
        assert "d.OBJ" in {p.name for p in find_geometry_files(tmp_path, [".obj"])}

    def test_sorted_for_reproducible_splits(self, tmp_path):
        self._make_tree(tmp_path)
        found = find_geometry_files(tmp_path, MESH_EXTENSIONS)
        assert found == sorted(found)

    def test_limit(self, tmp_path):
        self._make_tree(tmp_path)
        assert len(find_geometry_files(tmp_path, MESH_EXTENSIONS, limit=2)) == 2

    def test_non_recursive(self, tmp_path):
        self._make_tree(tmp_path)
        assert find_geometry_files(tmp_path, MESH_EXTENSIONS, recursive=False) == []

    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does not exist"):
            find_geometry_files(tmp_path / "nope", MESH_EXTENSIONS)
