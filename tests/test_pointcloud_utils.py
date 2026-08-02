"""Point-cloud primitives: FPS, kNN, normalisation, resampling, augmentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mosaic.utils.pointcloud import (
    as_batched,
    bounding_box_diagonal,
    denormalize,
    farthest_point_sample,
    fps_subsample,
    index_points,
    jitter_points,
    knn,
    knn_group,
    normalize_unit_cube,
    normalize_unit_sphere,
    random_rotate_so3,
    random_rotate_z,
    resample_points,
    square_distance,
    to_tensor,
)


class TestShapeHelpers:
    def test_as_batched_promotes_and_flags(self):
        batched, was_unbatched = as_batched(torch.randn(10, 3))
        assert batched.shape == (1, 10, 3) and was_unbatched is True

    def test_as_batched_passes_through(self):
        batched, was_unbatched = as_batched(torch.randn(4, 10, 3))
        assert batched.shape == (4, 10, 3) and was_unbatched is False

    def test_bad_rank_raises(self):
        with pytest.raises(ValueError, match=r"\(N, 3\) or \(B, N, 3\)"):
            as_batched(torch.randn(2, 3, 4, 5))

    def test_to_tensor_from_numpy(self):
        tensor = to_tensor(np.zeros((5, 3), dtype=np.float64))
        assert tensor.dtype == torch.float32 and tensor.shape == (5, 3)


class TestDistances:
    def test_square_distance_values(self):
        a = torch.tensor([[[0.0, 0.0, 0.0]]])
        b = torch.tensor([[[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]])
        dist = square_distance(a, b)
        assert dist.shape == (1, 1, 2)
        assert dist[0, 0, 0].item() == pytest.approx(25.0, rel=1e-4)
        assert dist[0, 0, 1].item() == pytest.approx(0.0, abs=1e-4)

    def test_index_points_2d_index(self):
        points = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        idx = torch.tensor([[3, 0], [1, 2]])
        gathered = index_points(points, idx)
        assert gathered.shape == (2, 2, 3)
        assert torch.equal(gathered[0, 0], points[0, 3])
        assert torch.equal(gathered[1, 1], points[1, 2])

    def test_index_points_3d_index(self):
        points = torch.randn(2, 10, 3)
        idx = torch.randint(0, 10, (2, 5, 4))
        assert index_points(points, idx).shape == (2, 5, 4, 3)

    def test_knn_returns_self_first(self):
        points = torch.randn(1, 20, 3)
        idx = knn(points, points, k=3)
        assert idx.shape == (1, 20, 3)
        assert torch.equal(idx[0, :, 0], torch.arange(20))

    def test_knn_clamps_k_to_support_size(self):
        points = torch.randn(1, 5, 3)
        assert knn(points, points, k=50).shape[-1] == 5

    def test_knn_group_relative_centers_on_query(self):
        support = torch.randn(1, 30, 3)
        query = support[:, :5]
        grouped, _, _ = knn_group(query, support, k=4, relative=True)
        assert grouped.shape == (1, 5, 4, 3)
        # The nearest neighbour of a query point is itself -> offset 0.
        assert torch.allclose(grouped[0, :, 0], torch.zeros(5, 3), atol=1e-5)

    def test_knn_group_absolute(self):
        support = torch.randn(1, 30, 3)
        grouped, _, _ = knn_group(support[:, :5], support, k=4, relative=False)
        assert not torch.allclose(grouped[0, :, 0], torch.zeros(5, 3), atol=1e-5)

    def test_knn_group_gathers_features(self):
        support = torch.randn(1, 30, 3)
        features = torch.randn(1, 30, 8)
        _, grouped_feats, _ = knn_group(support[:, :5], support, k=4, features=features)
        assert grouped_feats.shape == (1, 5, 4, 8)


class TestFPS:
    def test_indices_are_unique(self):
        points = torch.randn(2, 100, 3)
        idx = farthest_point_sample(points, 32)
        assert idx.shape == (2, 32)
        for b in range(2):
            assert len(torch.unique(idx[b])) == 32

    def test_deterministic_flag_reproduces(self):
        points = torch.randn(1, 64, 3)
        a = farthest_point_sample(points, 16, deterministic=True)
        b = farthest_point_sample(points, 16, deterministic=True)
        assert torch.equal(a, b)

    def test_oversampling_cycles_indices(self):
        """Tiny clouds must not crash the tokenizer."""
        points = torch.randn(1, 5, 3)
        idx = farthest_point_sample(points, 12)
        assert idx.shape == (1, 12) and idx.max() < 5

    def test_covers_the_extremes(self):
        """FPS should pick spread-out points, not a cluster."""
        cluster = torch.randn(1, 100, 3) * 0.01
        outliers = torch.tensor([[[5.0, 0, 0], [-5.0, 0, 0], [0, 5.0, 0]]])
        points = torch.cat([cluster, outliers], dim=1)
        sampled = fps_subsample(points, 8, deterministic=True)
        # Every far outlier should be picked before a 9th cluster point.
        for outlier in outliers[0]:
            assert (sampled[0] - outlier).norm(dim=-1).min() < 1e-4

    def test_unbatched_input(self):
        assert fps_subsample(torch.randn(50, 3), 10).shape == (10, 3)


class TestResampling:
    def test_downsample_has_no_duplicates(self, rng):
        points = rng.normal(size=(100, 3)).astype(np.float32)
        out = resample_points(points, 40, rng)
        assert out.shape == (40, 3)
        assert len(np.unique(out, axis=0)) == 40

    def test_upsample_keeps_every_original_point(self, rng):
        points = rng.normal(size=(10, 3)).astype(np.float32)
        out = resample_points(points, 25, rng)
        assert out.shape == (25, 3)
        assert len(np.unique(out, axis=0)) == 10

    def test_exact_size_is_a_copy(self, rng):
        points = rng.normal(size=(10, 3)).astype(np.float32)
        out = resample_points(points, 10, rng)
        assert np.array_equal(out, points)
        assert out is not points

    def test_empty_input_raises(self, rng):
        with pytest.raises(ValueError, match="empty"):
            resample_points(np.zeros((0, 3), dtype=np.float32), 10, rng)

    def test_no_duplicates_flag(self, rng):
        with pytest.raises(ValueError, match="allow_duplicates"):
            resample_points(rng.normal(size=(5, 3)), 10, rng, allow_duplicates=False)


class TestNormalization:
    def test_unit_sphere_max_norm_is_one(self, rng):
        points = rng.normal(size=(200, 3)).astype(np.float32) * 17 + 42
        normalized, centroid, scale = normalize_unit_sphere(points)
        assert np.max(np.linalg.norm(normalized, axis=1)) == pytest.approx(1.0, abs=1e-5)
        assert normalized.dtype == np.float32

    def test_unit_sphere_is_invertible(self, rng):
        points = rng.normal(size=(50, 3)).astype(np.float32) * 3 + 1
        normalized, centroid, scale = normalize_unit_sphere(points)
        assert np.allclose(denormalize(normalized, centroid, scale), points, atol=1e-4)

    def test_unit_cube_bounds(self, rng):
        points = rng.normal(size=(200, 3)).astype(np.float32) * 5
        normalized, _, _ = normalize_unit_cube(points)
        assert normalized.min() >= -0.5001 and normalized.max() <= 0.5001

    def test_degenerate_cloud_does_not_divide_by_zero(self):
        points = np.zeros((10, 3), dtype=np.float32)
        normalized, _, scale = normalize_unit_sphere(points)
        assert scale == 1.0 and np.isfinite(normalized).all()

    def test_torch_input_returns_torch(self):
        normalized, centroid, scale = normalize_unit_sphere(torch.randn(50, 3))
        assert isinstance(normalized, torch.Tensor) and normalized.dtype == torch.float32

    def test_bbox_diagonal(self):
        points = torch.tensor([[[0.0, 0, 0], [1.0, 1.0, 1.0]]])
        assert bounding_box_diagonal(points).item() == pytest.approx(np.sqrt(3), rel=1e-5)


class TestAugmentation:
    def test_rotate_z_preserves_height_and_norm(self, sphere_points):
        rotated = random_rotate_z(sphere_points, np.random.default_rng(0))
        assert np.allclose(rotated[:, 2], sphere_points[:, 2], atol=1e-5)
        assert np.allclose(
            np.linalg.norm(rotated, axis=1), np.linalg.norm(sphere_points, axis=1), atol=1e-5
        )

    def test_so3_preserves_pairwise_distances(self, sphere_points):
        rotated = random_rotate_so3(sphere_points, np.random.default_rng(0))
        before = np.linalg.norm(sphere_points[:20, None] - sphere_points[None, :20], axis=-1)
        after = np.linalg.norm(rotated[:20, None] - rotated[None, :20], axis=-1)
        assert np.allclose(before, after, atol=1e-4)

    def test_so3_is_a_rotation_not_a_reflection(self):
        """A reflection would mirror an inscription. Determinant must be +1."""
        rng = np.random.default_rng(3)
        basis = np.eye(3, dtype=np.float32)
        for _ in range(20):
            rotated = random_rotate_so3(basis, rng)
            assert np.linalg.det(rotated) == pytest.approx(1.0, abs=1e-4)

    def test_jitter_respects_clip(self, sphere_points):
        jittered = jitter_points(sphere_points, sigma=1.0, clip=0.01, rng=np.random.default_rng(0))
        assert np.abs(jittered - sphere_points).max() <= 0.01 + 1e-6
