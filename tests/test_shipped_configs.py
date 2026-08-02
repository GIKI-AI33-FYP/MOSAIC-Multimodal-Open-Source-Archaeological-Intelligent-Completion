"""Every config in configs/ must load and build.

A broken ablation config that only fails after the queue reaches it - possibly
hours in - is exactly the failure this suite exists to prevent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mosaic.config import load_config
from mosaic.data.build import split_config
from mosaic.losses import build_loss
from mosaic.models import build_model
from mosaic.registry import DATASETS, DECODERS, FUSIONS, GEOMETRY_ENCODERS, IMAGE_ENCODERS

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
ALL_CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))
# base.yaml is not runnable on its own by design, and inscription.yaml has no
# model block; both are validated separately below.
RUNNABLE = [p for p in ALL_CONFIGS if p.name not in ("base.yaml", "inscription.yaml")]


def test_config_directory_is_not_empty():
    assert ALL_CONFIGS, f"no configs found under {CONFIG_DIR}"


@pytest.mark.parametrize("path", ALL_CONFIGS, ids=lambda p: p.name)
def test_config_loads(path):
    cfg = load_config(path)
    assert cfg.get_path("experiment.name", None), f"{path.name} has no experiment.name"


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_component_names_resolve(path):
    """Catch a typo'd component name at load time, not mid-sweep."""
    cfg = load_config(path)
    registries = {
        "geometry_encoder": GEOMETRY_ENCODERS,
        "image_encoder": IMAGE_ENCODERS,
        "fusion": FUSIONS,
        "decoder": DECODERS,
    }
    for key, registry in registries.items():
        spec = cfg.get_path(f"model.{key}")
        name = spec if isinstance(spec, str) else spec.get("name")
        assert name in registry, f"{path.name}: unknown {key} '{name}'"

    dataset_name = cfg.get_path("data.name")
    assert dataset_name in DATASETS, f"{path.name}: unknown dataset '{dataset_name}'"


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_model_builds_and_runs_a_forward_pass(path):
    """Constructor kwargs must actually be accepted by the components.

    Shrunk to a tiny size so this stays fast; the *structure* is what is being
    validated, not the capacity.
    """
    cfg = load_config(path)

    # Shrink every expensive axis while leaving the component *choices* intact.
    # Only keys the config already declares are touched: injecting a key a
    # component does not accept would make this test fail for a reason that has
    # nothing to do with the config being valid.
    shrink = {
        "embed_dim": 32, "num_groups": 8, "group_size": 4, "depth": 1,
        "num_heads": 4, "latent_dim": 32, "scales": [64, 32],
        "num_coarse": 8, "grid_size": 2, "hidden_dim": 32, "num_points": 32,
        "dim": 32, "num_steps": 4, "ddim_steps": 2, "out_dim": 24, "width": 8,
    }
    for block in ("model.geometry_encoder", "model.decoder"):
        for key, value in shrink.items():
            if cfg.has_path(f"{block}.{key}"):
                cfg.set_path(f"{block}.{key}", value)

    # Swap CLIP for the offline CNN: this test must not hit the network.
    image_name = cfg.get_path("model.image_encoder.name", "none")
    uses_images = image_name != "none"
    if uses_images:
        vis_dim = 24
        cfg.set_path("model.image_encoder", {"name": "simple_cnn", "out_dim": vis_dim,
                                             "width": 8, "depth": 2})
        if cfg.has_path("model.fusion.vis_dim"):
            cfg.set_path("model.fusion.vis_dim", vis_dim)
        if cfg.get_path("model.fusion.name", "none") == "cross_attention":
            cfg.set_path("model.fusion.num_heads", 4)

    model = build_model(cfg.get_path("model"))
    partial = torch.randn(2, 64, 3)
    images = torch.rand(2, 2, 3, 32, 32) if uses_images else None
    target = torch.randn(2, 64, 3)

    model.train()
    outputs = model(partial, images=images, target=target)
    assert torch.isfinite(outputs["fine"]).all()

    loss, logs = build_loss(cfg.get_path("loss", {}))(outputs, target)
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_data_config_is_well_formed(path):
    cfg = load_config(path)
    for split in ("train", "val", "test"):
        merged = split_config(cfg.get_path("data"), split)
        assert merged["split"] == split
        assert "name" in merged


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_render_flag_matches_the_image_encoder(path):
    """A config that asks for CLIP but never renders views would train the
    image branch on nothing - silently, since fusion tolerates None."""
    cfg = load_config(path)
    image_name = cfg.get_path("model.image_encoder.name", "none")
    renders = bool(cfg.get_path("data.render_images", False))
    if image_name != "none":
        assert renders, f"{path.name}: image encoder '{image_name}' but render_images is false"


@pytest.mark.parametrize("path", RUNNABLE, ids=lambda p: p.name)
def test_fusion_vis_dim_matches_the_clip_output_mode(path):
    """CLIP pooled embeddings are 512-d, patch tokens 768-d. A mismatch here
    surfaces as a shape error deep inside attention."""
    cfg = load_config(path)
    if cfg.get_path("model.image_encoder.name", "none") != "clip":
        return
    output_mode = cfg.get_path("model.image_encoder.output", "pooled")
    expected = 512 if output_mode == "pooled" else 768
    declared = cfg.get_path("model.fusion.vis_dim", None)
    if declared is not None:
        assert declared == expected, (
            f"{path.name}: image_encoder.output='{output_mode}' implies vis_dim "
            f"{expected}, but fusion.vis_dim is {declared}"
        )


def test_ablation_configs_differ_from_the_baseline_on_one_axis():
    """Each ablation must isolate a single variable, or its result cannot be
    attributed to anything."""
    ablation_dir = CONFIG_DIR / "ablation"
    baseline = load_config(ablation_dir / "a_geometry_only.yaml")
    axes = ["geometry_encoder", "image_encoder", "fusion", "decoder"]

    def signature(cfg):
        out = {}
        for axis in axes:
            spec = cfg.get_path(f"model.{axis}")
            out[axis] = spec if isinstance(spec, str) else spec.get("name")
        return out

    base_sig = signature(baseline)
    for path in sorted(ablation_dir.glob("*.yaml")):
        if path.name == "a_geometry_only.yaml":
            continue
        differences = {
            axis for axis, value in signature(load_config(path)).items()
            if value != base_sig[axis]
        }
        # Fusion configs necessarily change both image_encoder and fusion:
        # you cannot fuse what you did not encode.
        assert differences, f"{path.name} is identical to the baseline"
        assert differences <= {"image_encoder", "fusion"} or len(differences) == 1, (
            f"{path.name} changes {sorted(differences)} at once, so a result "
            "difference cannot be attributed to one component"
        )


def test_smoke_config_is_cpu_and_offline():
    """configs/smoke.yaml is the pre-flight check; it must never need a GPU or
    a HuggingFace download."""
    cfg = load_config(CONFIG_DIR / "smoke.yaml")
    assert cfg.get_path("device") == "cpu"
    assert cfg.get_path("model.image_encoder.name") == "simple_cnn"
    assert cfg.get_path("trainer.epochs") <= 5


def test_inscription_config_builds_its_pipeline():
    from mosaic.inscription import build_inscription_pipeline

    cfg = load_config(CONFIG_DIR / "inscription.yaml")
    inscription_cfg = dict(cfg.get_path("inscription"))
    # Swap TrOCR for the offline stub - this test must not download weights.
    inscription_cfg["recognizer"] = {"name": "echo", "text": ""}
    pipeline = build_inscription_pipeline(inscription_cfg)
    assert pipeline.detector is not None and pipeline.recognizer is not None
