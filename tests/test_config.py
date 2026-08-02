"""Config loading, inheritance, and override semantics."""

from __future__ import annotations

import pytest
import yaml

from mosaic.config import (
    Config,
    apply_overrides,
    load_config,
    merge_dicts,
    parse_overrides,
    save_config,
)


class TestConfigObject:
    def test_attribute_access_is_recursive(self):
        cfg = Config({"model": {"decoder": {"name": "transformer"}}})
        assert cfg.model.decoder.name == "transformer"
        assert isinstance(cfg.model, Config)

    def test_missing_key_raises_attribute_error_with_hint(self):
        cfg = Config({"a": 1, "b": 2})
        with pytest.raises(AttributeError, match="no key 'c'"):
            _ = cfg.c

    def test_setattr_writes_through(self):
        cfg = Config({"a": 1})
        cfg.b = {"c": 2}
        assert cfg["b"]["c"] == 2
        assert isinstance(cfg.b, Config)  # nested dicts get wrapped on assignment

    def test_get_path_and_default(self):
        cfg = Config({"model": {"fusion": {"name": "concat"}}})
        assert cfg.get_path("model.fusion.name") == "concat"
        assert cfg.get_path("model.missing.deep", "fallback") == "fallback"
        with pytest.raises(KeyError):
            cfg.get_path("model.missing.deep")

    def test_has_path_returns_false_instead_of_raising(self):
        cfg = Config({"model": {"fusion": {"name": "concat"}}})
        assert cfg.has_path("model.fusion.name") is True
        assert cfg.has_path("model.fusion.vis_dim") is False
        assert cfg.has_path("nothing.here.at.all") is False

    def test_set_path_creates_intermediates(self):
        cfg = Config()
        cfg.set_path("trainer.optimizer.lr", 0.001)
        assert cfg.trainer.optimizer.lr == 0.001

    def test_set_path_overwrites_non_mapping_intermediate(self):
        cfg = Config({"a": 5})
        cfg.set_path("a.b", 1)
        assert cfg.a.b == 1

    def test_copy_is_deep(self):
        cfg = Config({"a": {"b": [1, 2]}})
        clone = cfg.copy()
        clone.a.b.append(3)
        assert cfg.a.b == [1, 2]

    def test_to_dict_returns_plain_types(self):
        cfg = Config({"a": {"b": 1}})
        plain = cfg.to_dict()
        assert type(plain) is dict
        assert type(plain["a"]) is dict

    def test_flatten(self):
        cfg = Config({"model": {"fusion": {"name": "gate"}}, "seed": 1})
        assert cfg.flatten() == {"model.fusion.name": "gate", "seed": 1}


class TestMergeDicts:
    def test_nested_merge_keeps_untouched_keys(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        result = merge_dicts(base, {"a": {"y": 20}})
        assert result == {"a": {"x": 1, "y": 20}, "b": 3}

    def test_lists_are_replaced_not_concatenated(self):
        result = merge_dicts({"a": [1, 2, 3]}, {"a": [9]})
        assert result["a"] == [9]

    def test_does_not_mutate_inputs(self):
        base = {"a": {"x": 1}}
        merge_dicts(base, {"a": {"x": 2}})
        assert base["a"]["x"] == 1

    def test_swapping_a_component_discards_the_old_kwargs(self):
        """The trap this rule exists for: base.yaml configures a transformer
        decoder, an ablation swaps in a diffusion decoder, and a naive deep
        merge hands num_coarse/grid_size to a constructor that rejects them."""
        base = {"decoder": {"name": "transformer", "num_coarse": 128, "grid_size": 4}}
        override = {"decoder": {"name": "diffusion", "num_steps": 100}}
        result = merge_dicts(base, override)
        assert result["decoder"] == {"name": "diffusion", "num_steps": 100}

    def test_same_component_still_deep_merges(self):
        """Tuning one field of the same component must not wipe the rest."""
        base = {"decoder": {"name": "transformer", "num_coarse": 128, "grid_size": 4}}
        result = merge_dicts(base, {"decoder": {"depth": 8}})
        assert result["decoder"] == {
            "name": "transformer", "num_coarse": 128, "grid_size": 4, "depth": 8,
        }

    def test_explicitly_repeating_the_same_name_deep_merges(self):
        base = {"fusion": {"name": "concat", "pool": "mean", "dropout": 0.1}}
        result = merge_dicts(base, {"fusion": {"name": "concat", "pool": "max"}})
        assert result["fusion"] == {"name": "concat", "pool": "max", "dropout": 0.1}

    def test_type_key_is_treated_as_a_component_name(self):
        base = {"c": {"type": "a", "x": 1}}
        assert merge_dicts(base, {"c": {"type": "b"}}) == {"c": {"type": "b"}}

    def test_blocks_without_names_are_unaffected(self):
        base = {"render": {"image_size": 224, "point_radius": 2}}
        result = merge_dicts(base, {"render": {"image_size": 64}})
        assert result["render"] == {"image_size": 64, "point_radius": 2}


class TestOverrides:
    def test_parse_types(self):
        parsed = parse_overrides(
            ["a=1", "b=2.5", "c=true", "d=null", "e=[1,2]", "f=hello", "g={x: 1}"]
        )
        assert parsed == {
            "a": 1,
            "b": 2.5,
            "c": True,
            "d": None,
            "e": [1, 2],
            "f": "hello",
            "g": {"x": 1},
        }

    def test_malformed_override_raises(self):
        with pytest.raises(ValueError, match="malformed"):
            parse_overrides(["no_equals_sign"])

    def test_empty_key_raises(self):
        with pytest.raises(ValueError, match="empty key"):
            parse_overrides(["=5"])

    def test_apply_overrides_does_not_mutate_source(self):
        cfg = Config({"model": {"fusion": {"name": "none"}}})
        updated = apply_overrides(cfg, ["model.fusion.name=concat"])
        assert updated.model.fusion.name == "concat"
        assert cfg.model.fusion.name == "none"


class TestLoadConfig:
    def test_base_inheritance(self, tmp_path):
        (tmp_path / "base.yaml").write_text(
            yaml.safe_dump({"seed": 42, "model": {"a": 1, "b": 2}}), encoding="utf-8"
        )
        (tmp_path / "child.yaml").write_text(
            yaml.safe_dump({"_base_": "base.yaml", "model": {"b": 20}}), encoding="utf-8"
        )
        cfg = load_config(tmp_path / "child.yaml")
        assert cfg.seed == 42
        assert cfg.model.a == 1  # inherited
        assert cfg.model.b == 20  # overridden

    def test_base_paths_resolve_relative_to_declaring_file(self, tmp_path):
        (tmp_path / "base.yaml").write_text(yaml.safe_dump({"x": 1}), encoding="utf-8")
        nested = tmp_path / "sub"
        nested.mkdir()
        (nested / "child.yaml").write_text(
            yaml.safe_dump({"_base_": "../base.yaml", "y": 2}), encoding="utf-8"
        )
        cfg = load_config(nested / "child.yaml")
        assert cfg.x == 1 and cfg.y == 2

    def test_multiple_bases_later_wins(self, tmp_path):
        (tmp_path / "a.yaml").write_text(yaml.safe_dump({"v": 1, "a": 1}), encoding="utf-8")
        (tmp_path / "b.yaml").write_text(yaml.safe_dump({"v": 2, "b": 2}), encoding="utf-8")
        (tmp_path / "c.yaml").write_text(
            yaml.safe_dump({"_base_": ["a.yaml", "b.yaml"]}), encoding="utf-8"
        )
        cfg = load_config(tmp_path / "c.yaml")
        assert cfg.v == 2 and cfg.a == 1 and cfg.b == 2

    def test_circular_base_is_detected(self, tmp_path):
        (tmp_path / "a.yaml").write_text(yaml.safe_dump({"_base_": "b.yaml"}), encoding="utf-8")
        (tmp_path / "b.yaml").write_text(yaml.safe_dump({"_base_": "a.yaml"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Circular"):
            load_config(tmp_path / "a.yaml")

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")

    def test_non_mapping_root_raises(self, tmp_path):
        (tmp_path / "bad.yaml").write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(TypeError, match="mapping"):
            load_config(tmp_path / "bad.yaml")

    def test_empty_file_yields_empty_config(self, tmp_path):
        (tmp_path / "empty.yaml").write_text("", encoding="utf-8")
        cfg = load_config(tmp_path / "empty.yaml")
        assert cfg.get_path("anything", None) is None

    def test_cli_overrides_beat_file(self, tmp_path):
        (tmp_path / "c.yaml").write_text(
            yaml.safe_dump({"trainer": {"epochs": 10}}), encoding="utf-8"
        )
        cfg = load_config(tmp_path / "c.yaml", overrides=["trainer.epochs=99"])
        assert cfg.trainer.epochs == 99

    def test_records_source_path(self, tmp_path):
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump({"a": 1}), encoding="utf-8")
        cfg = load_config(path)
        assert Path_str(cfg.get_path("_config_path")) == str(path.resolve())


class TestSaveConfig:
    def test_roundtrip(self, tmp_path):
        cfg = Config({"model": {"name": "x"}, "seed": 7})
        out = save_config(cfg, tmp_path / "nested" / "out.yaml")
        assert out.is_file()
        assert load_config(out).model.name == "x"

    def test_saved_yaml_has_no_python_object_tags(self, tmp_path):
        """Config subclasses dict; a naive dump would emit !!python tags that
        yaml.safe_load then refuses to read back."""
        out = save_config(Config({"a": {"b": 1}}), tmp_path / "out.yaml")
        assert "!!python" not in out.read_text(encoding="utf-8")


def Path_str(value):
    return str(value)
