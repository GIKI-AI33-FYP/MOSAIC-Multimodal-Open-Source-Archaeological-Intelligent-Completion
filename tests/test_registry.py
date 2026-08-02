"""Registry behaviour - the mechanism the whole config-driven design rests on."""

from __future__ import annotations

import pytest

from mosaic.registry import (
    DATASETS,
    DECODERS,
    FRAGMENTERS,
    FUSIONS,
    GEOMETRY_ENCODERS,
    IMAGE_ENCODERS,
    Registry,
)


class Dummy:
    def __init__(self, a=1, b=2):
        self.a, self.b = a, b


class TestRegistry:
    def test_decorator_with_explicit_name(self):
        reg = Registry("thing")

        @reg.register("foo")
        class Foo:
            pass

        assert reg.get("foo") is Foo
        assert "foo" in reg

    def test_bare_decorator_uses_class_name(self):
        reg = Registry("thing")

        @reg.register
        class Bar:
            pass

        assert reg.get("Bar") is Bar

    def test_aliases(self):
        reg = Registry("thing")
        reg.register("primary", Dummy, aliases=("alias1", "alias2"))
        assert reg.get("alias1") is reg.get("primary")
        assert reg.get("alias2") is Dummy

    def test_duplicate_name_raises(self):
        reg = Registry("thing")
        reg.register("x", Dummy)
        with pytest.raises(KeyError, match="already registered"):
            reg.register("x", type("Other", (), {}))

    def test_reregistering_same_object_is_allowed(self):
        """Module re-import must not explode."""
        reg = Registry("thing")
        reg.register("x", Dummy)
        reg.register("x", Dummy)
        assert reg.get("x") is Dummy

    def test_unknown_name_lists_available(self):
        reg = Registry("fusion")
        reg.register("a", Dummy)
        reg.register("b", Dummy)
        with pytest.raises(KeyError) as excinfo:
            reg.get("nope")
        assert "'a'" in str(excinfo.value) and "'b'" in str(excinfo.value)


class TestBuild:
    def test_build_from_mapping(self):
        reg = Registry("thing")
        reg.register("dummy", Dummy)
        obj = reg.build({"name": "dummy", "a": 10})
        assert obj.a == 10 and obj.b == 2

    def test_build_from_string(self):
        reg = Registry("thing")
        reg.register("dummy", Dummy)
        assert reg.build("dummy").a == 1

    def test_type_key_is_accepted(self):
        reg = Registry("thing")
        reg.register("dummy", Dummy)
        assert reg.build({"type": "dummy", "a": 5}).a == 5

    def test_overrides_beat_config(self):
        """The model builder injects geo_dim/vis_dim this way; it must win."""
        reg = Registry("thing")
        reg.register("dummy", Dummy)
        assert reg.build({"name": "dummy", "a": 1}, a=99).a == 99

    def test_missing_name_raises(self):
        reg = Registry("thing")
        with pytest.raises(KeyError, match="missing a 'name'"):
            reg.build({"a": 1})

    def test_non_mapping_raises(self):
        reg = Registry("thing")
        with pytest.raises(TypeError, match="mapping or a string"):
            reg.build(42)

    def test_foreign_kwargs_are_dropped_with_a_warning(self, caplog):
        """A component swapped by a dot-path override leaves the previous
        component's kwargs behind (`--set model.fusion.name=concat` keeps
        `num_heads`). Dropping them keeps a sweep alive; the warning keeps a
        typo from silently invalidating an experiment."""
        import logging

        reg = Registry("fusion")
        reg.register("dummy", Dummy)
        with caplog.at_level(logging.WARNING, logger="mosaic.registry"):
            obj = reg.build({"name": "dummy", "a": 5, "num_heads": 8})
        assert obj.a == 5
        assert any("num_heads" in record.message for record in caplog.records)

    def test_components_accepting_kwargs_are_left_alone(self):
        class Flexible:
            def __init__(self, a=1, **kwargs):
                self.a, self.extra = a, kwargs

        reg = Registry("thing")
        reg.register("flexible", Flexible)
        assert reg.build({"name": "flexible", "whatever": 3}).extra == {"whatever": 3}

    def test_genuine_constructor_error_names_the_component(self):
        class Strict:
            def __init__(self, required):
                self.required = required

        reg = Registry("fusion")
        reg.register("strict", Strict)
        with pytest.raises(TypeError) as excinfo:
            reg.build({"name": "strict"})  # missing a required argument
        assert "fusion 'strict'" in str(excinfo.value)


class TestPopulatedRegistries:
    """The names configs reference must actually resolve."""

    def test_importing_models_registers_components(self):
        import mosaic.models  # noqa: F401

        for name in ("pointr", "pfnet", "pointnet"):
            assert name in GEOMETRY_ENCODERS, f"{name} missing"
        for name in ("none", "clip", "simple_cnn", "resnet50"):
            assert name in IMAGE_ENCODERS, f"{name} missing"
        for name in ("none", "concat", "cross_attention", "gate"):
            assert name in FUSIONS, f"{name} missing"
        for name in ("transformer", "folding", "diffusion"):
            assert name in DECODERS, f"{name} missing"

    def test_importing_data_registers_datasets_and_fragmenters(self):
        import mosaic.data  # noqa: F401

        for name in ("toy_shapes", "shapenet55", "pcn", "breaking_bad",
                     "artifact_mesh", "point_cloud_dir"):
            assert name in DATASETS, f"{name} missing"
        for name in ("plane_cut", "voronoi", "crop_sphere", "viewpoint",
                     "random_drop", "composite"):
            assert name in FRAGMENTERS, f"{name} missing"

    def test_aliases_resolve(self):
        import mosaic.models  # noqa: F401

        assert GEOMETRY_ENCODERS.get("pointr_lite") is GEOMETRY_ENCODERS.get("pointr")
        assert FUSIONS.get("cross_attn") is FUSIONS.get("cross_attention")
        assert DECODERS.get("ddpm") is DECODERS.get("diffusion")
