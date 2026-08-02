"""Model components: encoders, fusion, decoders, and the assembled pipeline."""

from __future__ import annotations

import itertools

import pytest
import torch

from mosaic.models import build_model
from mosaic.models.decoder import (
    FoldingDecoder,
    PointDiffusionDecoder,
    TransformerFoldingDecoder,
    make_beta_schedule,
)
from mosaic.models.fusion import (
    ConcatFusion,
    CrossAttentionFusion,
    GatedFusion,
    NoFusion,
)
from mosaic.models.geometry import PFNetEncoder, PoinTrEncoder, PointNetEncoder
from mosaic.models.image import NoImageEncoder, SimpleCNNImageEncoder
from mosaic.models.layers import (
    PointPatchTokenizer,
    PositionEmbedding,
    SelfAttentionBlock,
    build_mlp,
    knn_attention_mask,
)
from mosaic.registry import GEOMETRY_ENCODERS

BATCH, N_POINTS, EMBED = 2, 128, 32


# ----------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------
class TestLayers:
    def test_build_mlp_shapes(self):
        mlp = build_mlp([4, 8, 3])
        assert mlp(torch.randn(2, 5, 4)).shape == (2, 5, 3)

    def test_build_mlp_rejects_too_few_dims(self):
        with pytest.raises(ValueError, match="at least"):
            build_mlp([4])

    def test_tokenizer_output_contract(self):
        tokenizer = PointPatchTokenizer(num_groups=16, group_size=8, embed_dim=EMBED)
        tokens, centers = tokenizer(torch.randn(BATCH, N_POINTS, 3))
        assert tokens.shape == (BATCH, 16, EMBED)
        assert centers.shape == (BATCH, 16, 3)

    def test_tokenizer_centers_come_from_the_input(self):
        """Centers are FPS-selected input points, so they must match bitwise.

        Compared exactly rather than by distance on purpose: fp32 ``cdist``
        reports ~1e-3 between genuinely identical points (see
        tests/test_metrics.py), which would make a distance-based assertion
        either vacuous or flaky.
        """
        points = torch.randn(1, 64, 3)
        tokenizer = PointPatchTokenizer(num_groups=8, group_size=4, embed_dim=16,
                                        deterministic_fps=True)
        _, centers = tokenizer(points)
        matches = (centers.unsqueeze(2) == points.unsqueeze(1)).all(dim=-1).any(dim=-1)
        assert matches.all(), "every center must be an actual input point"

    def test_tokenizer_rejects_bad_shape(self):
        tokenizer = PointPatchTokenizer(num_groups=4, group_size=2, embed_dim=8)
        with pytest.raises(ValueError, match=r"\(B, N, 3\)"):
            tokenizer(torch.randn(2, 64))

    def test_tokenizer_handles_fewer_points_than_groups(self):
        tokenizer = PointPatchTokenizer(num_groups=32, group_size=8, embed_dim=16)
        tokens, _ = tokenizer(torch.randn(1, 10, 3))
        assert tokens.shape == (1, 32, 16)

    def test_self_attention_block_preserves_shape(self):
        block = SelfAttentionBlock(dim=EMBED, num_heads=4)
        x = torch.randn(BATCH, 16, EMBED)
        assert block(x, pos=torch.randn(BATCH, 16, EMBED)).shape == x.shape

    def test_attention_dim_must_divide_by_heads(self):
        with pytest.raises(ValueError, match="divisible"):
            SelfAttentionBlock(dim=30, num_heads=4)

    def test_knn_mask_keeps_exactly_k_positions(self):
        centers = torch.randn(2, 20, 3)
        mask = knn_attention_mask(centers, k=5, num_heads=1)
        assert mask.shape == (2, 20, 20)
        # False == allowed to attend.
        assert (~mask).sum(dim=-1).unique().tolist() == [5]

    def test_knn_mask_always_allows_self(self):
        centers = torch.randn(1, 12, 3)
        mask = knn_attention_mask(centers, k=3)
        assert not mask[0].diagonal().any()

    def test_knn_mask_none_when_k_covers_everything(self):
        assert knn_attention_mask(torch.randn(1, 8, 3), k=8) is None
        assert knn_attention_mask(torch.randn(1, 8, 3), k=0) is None

    def test_knn_mask_repeats_for_heads(self):
        mask = knn_attention_mask(torch.randn(2, 10, 3), k=3, num_heads=4)
        assert mask.shape == (8, 10, 10)

    def test_position_embedding(self):
        assert PositionEmbedding(EMBED)(torch.randn(2, 7, 3)).shape == (2, 7, EMBED)


# ----------------------------------------------------------------------
# Geometry encoders
# ----------------------------------------------------------------------
ENCODER_SPECS = [
    ("pointr", {"num_groups": 16, "group_size": 8, "embed_dim": EMBED, "depth": 2,
                "num_heads": 4, "local_k": 4}),
    ("pfnet", {"embed_dim": EMBED, "latent_dim": 64, "scales": [128, 64]}),
    ("pointnet", {"embed_dim": EMBED, "hidden_dims": [16, 32]}),
]


class TestGeometryEncoders:
    @pytest.mark.parametrize("name,kwargs", ENCODER_SPECS)
    def test_output_contract(self, name, kwargs):
        """Every encoder must return the same three keys, or nothing downstream
        can be swapped."""
        encoder = GEOMETRY_ENCODERS.get(name)(**kwargs)
        out = encoder(torch.randn(BATCH, N_POINTS, 3))
        assert set(out) == {"tokens", "centers", "global"}
        assert out["tokens"].dim() == 3 and out["tokens"].shape[0] == BATCH
        assert out["centers"].shape[:2] == out["tokens"].shape[:2]
        assert out["centers"].shape[-1] == 3
        assert out["global"].shape == (BATCH, EMBED)
        assert encoder.out_dim == EMBED

    @pytest.mark.parametrize("name,kwargs", ENCODER_SPECS)
    def test_outputs_are_finite(self, name, kwargs):
        out = GEOMETRY_ENCODERS.get(name)(**kwargs)(torch.randn(BATCH, N_POINTS, 3))
        for key, value in out.items():
            assert torch.isfinite(value).all(), key

    @pytest.mark.parametrize("name,kwargs", ENCODER_SPECS)
    def test_gradients_reach_every_parameter(self, name, kwargs):
        encoder = GEOMETRY_ENCODERS.get(name)(**kwargs)
        out = encoder(torch.randn(BATCH, N_POINTS, 3))
        (out["tokens"].sum() + out["global"].sum()).backward()
        dead = [
            param_name
            for param_name, param in encoder.named_parameters()
            if param.requires_grad and (param.grad is None or param.grad.abs().sum() == 0)
        ]
        assert not dead, f"{name}: parameters received no gradient: {dead}"

    @pytest.mark.parametrize("name,kwargs", ENCODER_SPECS)
    def test_responds_to_the_input(self, name, kwargs):
        """A constant output would make the whole encoder pointless."""
        encoder = GEOMETRY_ENCODERS.get(name)(**kwargs).eval()
        a = encoder(torch.randn(1, N_POINTS, 3))["global"]
        b = encoder(torch.randn(1, N_POINTS, 3))["global"]
        assert (a - b).abs().max().item() > 1e-5

    def test_pointr_local_attention_changes_the_result(self):
        """If local_k had no effect, the geometry-aware claim would be empty."""
        torch.manual_seed(0)
        points = torch.randn(1, N_POINTS, 3)
        kwargs = dict(num_groups=16, group_size=8, embed_dim=EMBED, depth=2,
                      num_heads=4, deterministic_fps=True, drop_path=0.0)
        torch.manual_seed(0)
        with_local = PoinTrEncoder(local_k=4, **kwargs).eval()(points)["global"]
        torch.manual_seed(0)
        without = PoinTrEncoder(local_k=0, **kwargs).eval()(points)["global"]
        assert (with_local - without).abs().max().item() > 1e-6

    def test_pfnet_emits_one_token_per_scale(self):
        encoder = PFNetEncoder(embed_dim=EMBED, latent_dim=64, scales=[128, 64, 32])
        out = encoder(torch.randn(BATCH, N_POINTS, 3))
        assert out["tokens"].shape == (BATCH, 3, EMBED)

    def test_pfnet_shared_weights_has_fewer_parameters(self):
        shared = PFNetEncoder(embed_dim=EMBED, latent_dim=64, scales=[128, 64],
                              share_weights=True)
        separate = PFNetEncoder(embed_dim=EMBED, latent_dim=64, scales=[128, 64],
                                share_weights=False)
        assert sum(p.numel() for p in shared.parameters()) < sum(
            p.numel() for p in separate.parameters()
        )


# ----------------------------------------------------------------------
# Image encoders
# ----------------------------------------------------------------------
class TestImageEncoders:
    def test_none_encoder_returns_none(self):
        encoder = NoImageEncoder()
        assert encoder(torch.rand(2, 3, 3, 32, 32)) is None
        assert encoder.out_dim == 0

    def test_simple_cnn_pooled_shape(self):
        encoder = SimpleCNNImageEncoder(out_dim=48, width=8, depth=2)
        assert encoder(torch.rand(BATCH, 3, 3, 32, 32)).shape == (BATCH, 3, 48)

    def test_simple_cnn_patch_shape(self):
        encoder = SimpleCNNImageEncoder(out_dim=48, width=8, depth=2, output="patch")
        tokens = encoder(torch.rand(BATCH, 2, 3, 32, 32))
        # depth=2 halves twice: 32 -> 8x8 = 64 patches per view.
        assert tokens.shape == (BATCH, 2 * 64, 48)

    def test_single_view_input_is_promoted(self):
        encoder = SimpleCNNImageEncoder(out_dim=16, width=8, depth=2)
        assert encoder(torch.rand(BATCH, 3, 32, 32)).shape == (BATCH, 1, 16)

    def test_bad_rank_raises(self):
        with pytest.raises(ValueError, match=r"\(B, V, 3, H, W\)"):
            SimpleCNNImageEncoder(out_dim=16)(torch.rand(3, 32))

    def test_resizes_to_the_expected_input_size(self):
        encoder = SimpleCNNImageEncoder(out_dim=16, width=8, depth=2, image_size=32)
        assert encoder(torch.rand(1, 1, 3, 96, 96)).shape == (1, 1, 16)

    def test_invalid_output_mode_raises(self):
        with pytest.raises(ValueError, match="output must be"):
            SimpleCNNImageEncoder(output="hologram")

    def test_clip_reports_dims_without_downloading(self):
        """out_dim must be known at construction time: the fusion module needs
        it before any weights exist."""
        from mosaic.models.image import CLIPImageEncoder

        assert CLIPImageEncoder(output="pooled").out_dim == 512
        assert CLIPImageEncoder(output="patch").out_dim == 768
        assert CLIPImageEncoder(model_name="openai/clip-vit-large-patch14").out_dim == 768


# ----------------------------------------------------------------------
# Fusion
# ----------------------------------------------------------------------
FUSION_SPECS = [
    ("none", NoFusion, {}),
    ("concat", ConcatFusion, {}),
    ("cross_attention", CrossAttentionFusion, {"num_heads": 4}),
    ("gate", GatedFusion, {}),
]


class TestFusion:
    @pytest.mark.parametrize("name,cls,kwargs", FUSION_SPECS)
    def test_preserves_geometry_token_shape(self, name, cls, kwargs):
        fusion = cls(geo_dim=EMBED, vis_dim=24, **kwargs)
        geo = torch.randn(BATCH, 10, EMBED)
        vis = torch.randn(BATCH, 4, 24)
        assert fusion(geo, vis).shape == geo.shape

    @pytest.mark.parametrize("name,cls,kwargs", FUSION_SPECS)
    def test_passes_geometry_through_when_no_images(self, name, cls, kwargs):
        """The demo will receive .ply uploads with no photograph; a fusion
        checkpoint must still run."""
        fusion = cls(geo_dim=EMBED, vis_dim=24, **kwargs)
        geo = torch.randn(BATCH, 10, EMBED)
        assert torch.equal(fusion(geo, None), geo)

    @pytest.mark.parametrize("name,cls,kwargs", FUSION_SPECS[1:])
    def test_visual_input_actually_changes_the_output(self, name, cls, kwargs):
        fusion = cls(geo_dim=EMBED, vis_dim=24, **kwargs)
        if name == "cross_attention":
            # Open the zero-init gate first, or the module is the identity by
            # construction (which the next test asserts on purpose).
            with torch.no_grad():
                fusion.gamma_attn.fill_(1.0)
                fusion.gamma_mlp.fill_(1.0)
        geo = torch.randn(BATCH, 10, EMBED)
        a = fusion(geo, torch.randn(BATCH, 4, 24))
        b = fusion(geo, torch.randn(BATCH, 4, 24))
        assert (a - b).abs().max().item() > 1e-6

    def test_cross_attention_starts_as_the_identity(self):
        """Zero-init gating: at step 0 the fusion model must be numerically
        identical to the geometry-only baseline. Without this, a randomly
        initialised cross-attention injects noise and the fusion run trains
        *worse* than the baseline for reasons that have nothing to do with
        whether images help."""
        fusion = CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, num_heads=4, gated=True)
        geo = torch.randn(BATCH, 10, EMBED)
        out = fusion(geo, torch.randn(BATCH, 4, 24))
        assert torch.allclose(out, geo, atol=1e-6)

    def test_ungated_cross_attention_is_not_the_identity(self):
        fusion = CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, num_heads=4, gated=False)
        geo = torch.randn(BATCH, 10, EMBED)
        assert not torch.allclose(fusion(geo, torch.randn(BATCH, 4, 24)), geo, atol=1e-6)

    def test_gate_values_are_reportable(self):
        fusion = CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, num_heads=4)
        gates = fusion.gate_values()
        assert gates is not None and torch.allclose(gates, torch.zeros_like(gates))
        assert CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, gated=False).gate_values() is None

    def test_cross_attention_can_return_weights(self):
        fusion = CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, num_heads=4)
        _, weights = fusion(
            torch.randn(BATCH, 10, EMBED), torch.randn(BATCH, 4, 24), return_attention=True
        )
        assert weights.shape == (BATCH, 10, 4)

    def test_cross_attention_validates_head_divisibility(self):
        with pytest.raises(ValueError, match="divisible"):
            CrossAttentionFusion(geo_dim=30, vis_dim=24, num_heads=4)

    def test_concat_pool_modes(self):
        for pool in ("mean", "max"):
            fusion = ConcatFusion(geo_dim=EMBED, vis_dim=24, pool=pool)
            assert fusion(torch.randn(1, 5, EMBED), torch.randn(1, 3, 24)).shape == (1, 5, EMBED)
        with pytest.raises(ValueError, match="pool must be"):
            ConcatFusion(geo_dim=EMBED, vis_dim=24, pool="median")

    def test_gradients_flow_into_the_visual_stream(self):
        fusion = CrossAttentionFusion(geo_dim=EMBED, vis_dim=24, num_heads=4)
        with torch.no_grad():
            fusion.gamma_attn.fill_(0.5)
        vis = torch.randn(BATCH, 4, 24, requires_grad=True)
        fusion(torch.randn(BATCH, 10, EMBED), vis).sum().backward()
        assert vis.grad is not None and vis.grad.abs().sum() > 0


# ----------------------------------------------------------------------
# Decoders
# ----------------------------------------------------------------------
class TestTransformerDecoder:
    def _inputs(self):
        return (
            torch.randn(BATCH, 12, EMBED),   # tokens
            torch.randn(BATCH, 12, 3),       # centers
            torch.randn(BATCH, EMBED),       # global
        )

    def test_point_counts_follow_the_config(self):
        decoder = TransformerFoldingDecoder(
            in_dim=EMBED, num_coarse=8, grid_size=3, depth=1, num_heads=4
        )
        out = decoder(*self._inputs())
        assert out["coarse"].shape == (BATCH, 8, 3)
        assert out["fine"].shape == (BATCH, 8 * 9, 3)
        assert decoder.num_points == 72

    def test_fine_points_stay_near_their_seed(self):
        """Offset prediction with a small fold_scale is what keeps each folded
        patch attached to its parent seed."""
        decoder = TransformerFoldingDecoder(
            in_dim=EMBED, num_coarse=8, grid_size=2, depth=1, num_heads=4,
            fold_scale=0.05, predict_offsets=True,
        ).eval()
        out = decoder(*self._inputs())
        fine = out["fine"].reshape(BATCH, 8, 4, 3)
        offsets = (fine - out["coarse"].unsqueeze(2)).norm(dim=-1)
        assert offsets.max().item() < 1.0

    def test_absolute_mode_is_not_anchored(self):
        decoder = TransformerFoldingDecoder(
            in_dim=EMBED, num_coarse=4, grid_size=2, depth=1, num_heads=4,
            predict_offsets=False,
        )
        assert decoder(*self._inputs())["fine"].shape == (BATCH, 16, 3)

    def test_gradients_reach_every_parameter(self):
        decoder = TransformerFoldingDecoder(
            in_dim=EMBED, num_coarse=8, grid_size=2, depth=2, num_heads=4
        )
        out = decoder(*self._inputs())
        (out["fine"].sum() + out["coarse"].sum()).backward()
        dead = [
            name
            for name, param in decoder.named_parameters()
            if param.grad is None or param.grad.abs().sum() == 0
        ]
        assert not dead, f"no gradient into: {dead}"

    def test_projects_mismatched_input_dim(self):
        decoder = TransformerFoldingDecoder(
            in_dim=EMBED, embed_dim=64, num_coarse=4, grid_size=2, depth=1, num_heads=4
        )
        assert decoder(*self._inputs())["fine"].shape == (BATCH, 16, 3)


class TestFoldingDecoder:
    def test_shapes(self):
        decoder = FoldingDecoder(in_dim=EMBED, num_coarse=8, grid_size=2, hidden_dim=32)
        out = decoder(torch.randn(BATCH, 5, EMBED), torch.randn(BATCH, 5, 3),
                      torch.randn(BATCH, EMBED))
        assert out["coarse"].shape == (BATCH, 8, 3)
        assert out["fine"].shape == (BATCH, 32, 3)

    def test_ignores_memory_by_design(self):
        """FoldingDecoder is the 'no spatial memory' control; if it responded to
        the tokens it would not isolate what the transformer decoder adds."""
        decoder = FoldingDecoder(in_dim=EMBED, num_coarse=4, grid_size=2, hidden_dim=32).eval()
        global_feat = torch.randn(BATCH, EMBED)
        a = decoder(torch.randn(BATCH, 5, EMBED), torch.randn(BATCH, 5, 3), global_feat)
        b = decoder(torch.randn(BATCH, 9, EMBED), torch.randn(BATCH, 9, 3), global_feat)
        assert torch.allclose(a["fine"], b["fine"], atol=1e-6)


class TestDiffusionDecoder:
    def _decoder(self, **kwargs):
        defaults = dict(in_dim=EMBED, num_points=32, dim=32, depth=2, num_heads=4,
                        num_steps=8)
        defaults.update(kwargs)
        return PointDiffusionDecoder(**defaults)

    def _inputs(self):
        return torch.randn(BATCH, 12, EMBED), torch.randn(BATCH, 12, 3), torch.randn(BATCH, EMBED)

    @pytest.mark.parametrize("schedule", ["linear", "cosine", "quadratic"])
    @pytest.mark.parametrize("num_steps", [50, 100, 1000])
    def test_schedule_destroys_the_signal_by_step_T(self, schedule, num_steps):
        """The terminal alpha_cumprod must be ~0, at every T we might use.

        If it is not, training never sees pure noise while sampling always
        starts from it, and inference runs permanently out of distribution -
        silently, with no error anywhere.
        """
        betas = make_beta_schedule(schedule, num_steps)
        assert betas.shape == (num_steps,)
        assert (betas > 0).all() and (betas < 1).all()
        terminal = torch.cumprod(1 - betas, dim=0)[-1]
        assert terminal < 0.02, (
            f"{schedule}@T={num_steps} leaves {terminal:.3f} of the signal at x_T"
        )

    def test_unscaled_linear_schedule_is_broken_at_small_T(self):
        """Documents the trap that rescale_for_steps exists to fix."""
        betas = make_beta_schedule("linear", 100, rescale_for_steps=False)
        assert torch.cumprod(1 - betas, dim=0)[-1] > 0.3

    def test_cosine_ignores_the_rescale_flag(self):
        """Cosine is parameterised in t/T and needs no correction."""
        a = make_beta_schedule("cosine", 100, rescale_for_steps=True)
        b = make_beta_schedule("cosine", 100, rescale_for_steps=False)
        assert torch.allclose(a, b)

    def test_unknown_schedule_raises(self):
        with pytest.raises(ValueError, match="Unknown beta schedule"):
            make_beta_schedule("magic", 10)

    def test_training_returns_a_noise_loss(self):
        decoder = self._decoder().train()
        out = decoder(*self._inputs(), target=torch.randn(BATCH, 32, 3))
        assert "noise_loss" in out
        assert out["noise_loss"].requires_grad
        assert out["fine"].shape == (BATCH, 32, 3)

    def test_training_subsamples_a_mismatched_target(self):
        decoder = self._decoder(num_points=16).train()
        out = decoder(*self._inputs(), target=torch.randn(BATCH, 100, 3))
        assert out["fine"].shape == (BATCH, 16, 3)

    def test_eval_samples_without_a_target(self):
        decoder = self._decoder().eval()
        with torch.no_grad():
            out = decoder(*self._inputs())
        assert out["fine"].shape == (BATCH, 32, 3)
        assert torch.isfinite(out["fine"]).all()

    def test_ddim_sampling_is_finite_and_cheaper(self):
        decoder = self._decoder(sampling="ddim", ddim_steps=3).eval()
        with torch.no_grad():
            out = decoder(*self._inputs())
        assert torch.isfinite(out["fine"]).all()

    def test_ddim_with_eta_zero_is_deterministic(self):
        """Deterministic sampling makes qualitative thesis figures
        reproducible."""
        decoder = self._decoder(sampling="ddim", ddim_steps=3, ddim_eta=0.0).eval()
        tokens, centers, global_feat = self._inputs()
        torch.manual_seed(0)
        a = decoder.sample(tokens, global_feat)
        torch.manual_seed(0)
        b = decoder.sample(tokens, global_feat)
        assert torch.allclose(a, b, atol=1e-6)

    def test_output_is_clipped_to_a_plausible_range(self):
        decoder = self._decoder(clip_denoised=True, clip_range=1.5).eval()
        with torch.no_grad():
            out = decoder(*self._inputs())
        assert out["fine"].abs().max().item() < 20.0

    def test_denoiser_head_is_zero_initialised(self):
        """Predicting zero noise at init is far more stable than predicting
        random noise, and it shortens the unstable early phase."""
        decoder = self._decoder()
        assert torch.allclose(decoder.denoiser.head.weight, torch.zeros_like(
            decoder.denoiser.head.weight))

    def test_self_attention_variant_runs(self):
        decoder = self._decoder(self_attention=True).train()
        out = decoder(*self._inputs(), target=torch.randn(BATCH, 32, 3))
        assert torch.isfinite(out["noise_loss"])

    def test_buffers_move_with_the_module(self):
        decoder = self._decoder()
        assert decoder.betas.device == torch.device("cpu")
        assert decoder.alphas_cumprod.shape == (8,)


# ----------------------------------------------------------------------
# Assembled model
# ----------------------------------------------------------------------
class TestMosaicCompletionModel:
    def test_geometry_only_forward(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        out = model(torch.randn(BATCH, N_POINTS, 3))
        assert out["fine"].shape == (BATCH, 8 * 4, 3)
        assert out["coarse"].shape == (BATCH, 8, 3)

    def test_images_are_ignored_when_encoder_is_none(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg).eval()
        points = torch.randn(BATCH, N_POINTS, 3)
        with torch.no_grad():
            a = model(points)["fine"]
            b = model(points, images=torch.rand(BATCH, 2, 3, 32, 32))["fine"]
        assert torch.allclose(a, b)

    @pytest.mark.parametrize(
        "geometry,fusion",
        list(itertools.product(["pointr", "pfnet", "pointnet"],
                               ["none", "concat", "cross_attention", "gate"])),
    )
    def test_full_ablation_grid_runs_and_backprops(self, geometry, fusion, tiny_model_cfg):
        """Every cell of the FYP ablation table must at least execute."""
        cfg = dict(tiny_model_cfg)
        cfg["geometry_encoder"] = (
            {"name": "pointr", "num_groups": 16, "group_size": 8, "embed_dim": EMBED,
             "depth": 2, "num_heads": 4}
            if geometry == "pointr"
            else {"name": geometry, "embed_dim": EMBED}
        )
        cfg["image_encoder"] = {"name": "simple_cnn", "out_dim": 24, "width": 8, "depth": 2}
        cfg["fusion"] = {"name": fusion, "num_heads": 4} if fusion == "cross_attention" else fusion

        model = build_model(cfg)
        out = model(torch.randn(BATCH, N_POINTS, 3), images=torch.rand(BATCH, 2, 3, 32, 32))
        assert torch.isfinite(out["fine"]).all()
        out["fine"].sum().backward()

    def test_returns_features_on_request(self, tiny_model_cfg):
        cfg = dict(tiny_model_cfg)
        cfg["image_encoder"] = {"name": "simple_cnn", "out_dim": 24, "width": 8, "depth": 2}
        cfg["fusion"] = {"name": "cross_attention", "num_heads": 4}
        model = build_model(cfg)
        out = model(torch.randn(BATCH, N_POINTS, 3),
                    images=torch.rand(BATCH, 2, 3, 32, 32), return_features=True)
        assert {"geo_tokens", "fused_tokens", "centers", "global", "vis_tokens"} <= set(out)

    def test_complete_helper_restores_training_mode(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        model.train()
        model.complete(torch.randn(1, N_POINTS, 3))
        assert model.training is True

    def test_rejects_wrong_input_shape(self, tiny_model_cfg):
        model = build_model(tiny_model_cfg)
        with pytest.raises(ValueError, match=r"partial must be \(B, N, 3\)"):
            model(torch.randn(BATCH, N_POINTS))

    def test_parameter_summary_adds_up(self, tiny_model_cfg):
        cfg = dict(tiny_model_cfg)
        cfg["image_encoder"] = {"name": "simple_cnn", "out_dim": 24, "width": 8, "depth": 2}
        cfg["fusion"] = {"name": "concat"}
        summary = build_model(cfg).parameter_summary()
        parts = sum(summary[k] for k in
                    ("geometry_encoder", "image_encoder", "fusion", "decoder"))
        assert parts == summary["total"]

    def test_warns_when_fusion_has_no_image_encoder(self, tiny_model_cfg, caplog):
        cfg = dict(tiny_model_cfg)
        cfg["fusion"] = {"name": "concat"}
        cfg["image_encoder"] = "none"
        import logging

        with caplog.at_level(logging.WARNING, logger="mosaic.models.completion"):
            build_model(cfg)
        assert any("is this the ablation you meant" in r.message for r in caplog.records)

    def test_diffusion_decoder_integrates(self, tiny_model_cfg):
        cfg = dict(tiny_model_cfg)
        cfg["decoder"] = {"name": "diffusion", "num_points": 32, "dim": 32,
                          "depth": 2, "num_heads": 4, "num_steps": 5}
        model = build_model(cfg).train()
        out = model(torch.randn(BATCH, N_POINTS, 3), target=torch.randn(BATCH, 64, 3))
        assert "noise_loss" in out
        out["noise_loss"].backward()

    def test_unknown_component_name_is_actionable(self, tiny_model_cfg):
        cfg = dict(tiny_model_cfg)
        cfg["fusion"] = "telepathy"
        with pytest.raises(KeyError, match="Unknown fusion"):
            build_model(cfg)
