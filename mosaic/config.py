"""YAML configuration handling.

Design goals:

* Nested dict with attribute access, so ``cfg.model.decoder.name`` reads well.
* ``_base_`` inheritance so ablation configs are three-line diffs of a shared
  base rather than copy-pasted 80-line files.
* Dot-path CLI overrides (``--set model.fusion.name=cross_attention``) so an
  ablation sweep needs no new files at all.

Nothing here depends on torch, which keeps config tests fast.
"""

from __future__ import annotations

import copy
import io
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import yaml

__all__ = [
    "Config",
    "load_config",
    "save_config",
    "parse_overrides",
    "apply_overrides",
    "merge_dicts",
]

_MISSING = object()

# Key used inside a YAML file to declare parent config(s).
BASE_KEY = "_base_"


class Config(dict):
    """A ``dict`` with attribute access that recursively wraps nested dicts."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            super().__setitem__(key, _wrap(value))

    # -- attribute access ------------------------------------------------
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"Config has no key '{key}'. Available keys: {sorted(self.keys())}"
            ) from None

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, _wrap(value))

    # -- dot paths -------------------------------------------------------
    def get_path(self, path: str, default: Any = _MISSING) -> Any:
        """Return the value at a dotted ``path`` (``"model.decoder.name"``)."""
        node: Any = self
        for part in path.split("."):
            if isinstance(node, Mapping) and part in node:
                node = node[part]
            elif isinstance(node, (list, tuple)) and part.lstrip("-").isdigit():
                idx = int(part)
                if -len(node) <= idx < len(node):
                    node = node[idx]
                else:
                    if default is _MISSING:
                        raise KeyError(path)
                    return default
            else:
                if default is _MISSING:
                    raise KeyError(path)
                return default
        return node

    def set_path(self, path: str, value: Any) -> None:
        """Set the value at a dotted ``path``, creating intermediate dicts."""
        parts = path.split(".")
        node: Any = self
        for part in parts[:-1]:
            nxt = node.get(part) if isinstance(node, Mapping) else None
            if not isinstance(nxt, Mapping):
                nxt = Config()
                node[part] = nxt
            node = node[part]
        node[parts[-1]] = value

    def has_path(self, path: str) -> bool:
        # Uses its own sentinel: passing _MISSING as the default would select
        # get_path's "raise KeyError" branch, which is the opposite of what a
        # has_* predicate should do.
        sentinel = object()
        return self.get_path(path, sentinel) is not sentinel

    # -- copying / merging ----------------------------------------------
    def copy(self) -> "Config":  # type: ignore[override]
        return Config(copy.deepcopy(self.to_dict()))

    def merge(self, other: Mapping) -> "Config":
        """Return a new Config with ``other`` deep-merged on top of ``self``."""
        return Config(merge_dicts(self.to_dict(), _unwrap(other)))

    def to_dict(self) -> Dict[str, Any]:
        return _unwrap(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config({self.to_yaml()})"

    # -- flattening ------------------------------------------------------
    def flatten(self, prefix: str = "") -> Dict[str, Any]:
        """Flatten to ``{"model.decoder.name": "transformer", ...}``.

        Handy for logging a run's full configuration to wandb / a CSV column.
        """
        out: Dict[str, Any] = {}
        for key, value in self.items():
            full = f"{prefix}{key}"
            if isinstance(value, Mapping):
                out.update(Config(value).flatten(prefix=f"{full}."))
            else:
                out[full] = value
        return out


def _wrap(value: Any) -> Any:
    if isinstance(value, Config):
        return value
    if isinstance(value, Mapping):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_wrap(v) for v in value)
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    if isinstance(value, tuple):
        return [_unwrap(v) for v in value]
    return value


# Keys that mark a config block as "a named, swappable component".
_COMPONENT_NAME_KEYS = ("name", "type")


def _component_name(block: Any) -> Optional[str]:
    if not isinstance(block, Mapping):
        return None
    for key in _COMPONENT_NAME_KEYS:
        if key in block:
            return str(block[key])
    return None


def merge_dicts(base: Mapping, override: Mapping) -> Dict[str, Any]:
    """Deep-merge ``override`` into ``base``; returns a new plain dict.

    Two deliberate departures from a naive deep merge:

    * **Lists are replaced, not concatenated.** Concatenation surprises people
      more often than it helps.
    * **Swapping a component replaces its whole block.** If the base declares
      ``decoder: {name: transformer, num_coarse: 128, grid_size: 4}`` and a
      child declares ``decoder: {name: diffusion, num_steps: 100}``, a deep
      merge would hand ``num_coarse`` and ``grid_size`` to the diffusion
      decoder, which does not accept them - a ``TypeError`` at build time, and
      worse, a silently wrong config wherever the leftover key *is* accepted.
      Those kwargs belong to the component that was replaced, so when the
      ``name`` changes the block is taken wholesale from the child. Blocks that
      keep the same name (or declare none) still deep-merge, which is what
      makes ``decoder: {depth: 8}`` work as a tweak.
    """
    out: Dict[str, Any] = {k: _unwrap(v) for k, v in base.items()}
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            base_name = _component_name(out[key])
            override_name = _component_name(value)
            if base_name is not None and override_name is not None and base_name != override_name:
                out[key] = _unwrap(value)  # component swapped -> clean slate
            else:
                out[key] = merge_dicts(out[key], value)
        else:
            out[key] = _unwrap(value)
    return out


def load_config(
    path: Union[str, Path, None] = None,
    overrides: Optional[Sequence[str]] = None,
    _seen: Optional[List[Path]] = None,
) -> Config:
    """Load a YAML config, resolving ``_base_`` inheritance and CLI overrides.

    ``_base_`` may be a single path or a list of paths, each resolved relative
    to the file that declares them. Later bases win over earlier ones, and the
    declaring file wins over all of its bases.
    """
    cfg = Config()
    if path is not None:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")

        _seen = list(_seen or [])
        if p in _seen:
            chain = " -> ".join(str(s) for s in _seen + [p])
            raise ValueError(f"Circular _base_ reference in configs: {chain}")
        _seen.append(p)

        with open(p, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, Mapping):
            raise TypeError(f"Config {p} must contain a YAML mapping at the top level.")
        raw = dict(raw)

        bases = raw.pop(BASE_KEY, None)
        merged: Dict[str, Any] = {}
        if bases:
            if isinstance(bases, (str, Path)):
                bases = [bases]
            for base in bases:
                base_path = (p.parent / str(base)).resolve()
                base_cfg = load_config(base_path, _seen=_seen)
                merged = merge_dicts(merged, base_cfg.to_dict())
        merged = merge_dicts(merged, raw)
        cfg = Config(merged)
        cfg.set_path("_config_path", str(p))

    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def save_config(cfg: Mapping, path: Union[str, Path]) -> Path:
    """Write ``cfg`` to ``path`` as YAML (creating parent dirs)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_unwrap(cfg), fh, sort_keys=False, allow_unicode=True)
    return p


def parse_overrides(overrides: Iterable[str]) -> Dict[str, Any]:
    """Parse ``["a.b=1", "c=[1,2]"]`` into ``{"a.b": 1, "c": [1, 2]}``.

    Values go through ``yaml.safe_load`` so ints, floats, bools, ``null``,
    lists and inline dicts all work; anything unparseable stays a string.
    """
    parsed: Dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Override '{item}' is malformed; expected 'dotted.key=value'."
            )
        key, _, raw_value = item.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"Override '{item}' has an empty key.")
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError:
            value = raw_value
        parsed[key] = value
    return parsed


def apply_overrides(cfg: Config, overrides: Union[Sequence[str], Mapping]) -> Config:
    """Return a copy of ``cfg`` with dot-path overrides applied."""
    out = Config(cfg).copy()
    mapping = (
        overrides if isinstance(overrides, Mapping) else parse_overrides(overrides)
    )
    for key, value in mapping.items():
        out.set_path(key, value)
    return out
