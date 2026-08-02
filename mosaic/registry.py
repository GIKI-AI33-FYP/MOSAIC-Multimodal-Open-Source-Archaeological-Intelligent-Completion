"""Lightweight component registry.

Every swappable component registers itself under a short string name. Configs
reference components by that name, which is what turns the FYP ablation matrix
(geometry-only / concat / cross-attention / diffusion ...) into a pure config
change rather than a code change.

Example
-------
>>> from mosaic.registry import FUSIONS
>>> @FUSIONS.register("concat")
... class ConcatFusion:
...     def __init__(self, geo_dim, vis_dim):
...         ...
>>> module = FUSIONS.build({"name": "concat"}, geo_dim=384, vis_dim=512)
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, Iterator, Mapping, Optional

from mosaic.utils.logging import get_logger

logger = get_logger("registry")

__all__ = [
    "Registry",
    "GEOMETRY_ENCODERS",
    "IMAGE_ENCODERS",
    "FUSIONS",
    "DECODERS",
    "MODELS",
    "DATASETS",
    "FRAGMENTERS",
    "TEXT_DETECTORS",
    "TEXT_RECOGNIZERS",
]

# Keys that identify the component name inside a config block. Both are
# accepted so configs can read naturally (``name:``) while still supporting the
# ``type:`` convention common in other research codebases.
_NAME_KEYS = ("name", "type")


class Registry:
    """A name -> constructor mapping with a decorator-based registration API."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._entries: Dict[str, Callable[..., Any]] = {}

    # ------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------
    def register(
        self,
        name: Optional[str] = None,
        obj: Optional[Callable[..., Any]] = None,
        aliases: tuple = (),
    ):
        """Register ``obj`` under ``name``.

        Usable as a decorator (``@REG.register("foo")``), as a bare decorator
        (``@REG.register`` -> uses ``obj.__name__``), or called directly
        (``REG.register("foo", SomeClass)``).
        """
        # Bare decorator usage: @REG.register
        if callable(name) and obj is None:
            fn = name
            self._add(fn.__name__, fn)
            return fn

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            key = name or fn.__name__
            self._add(key, fn)
            for alias in aliases:
                self._add(alias, fn)
            return fn

        if obj is not None:
            return _decorator(obj)
        return _decorator

    def _add(self, name: str, obj: Callable[..., Any]) -> None:
        if name in self._entries and self._entries[name] is not obj:
            raise KeyError(
                f"{self.kind} '{name}' is already registered by "
                f"{self._entries[name]!r}; pick a different name."
            )
        self._entries[name] = obj

    # ------------------------------------------------------------------
    # lookup / construction
    # ------------------------------------------------------------------
    def get(self, name: str) -> Callable[..., Any]:
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(
                f"Unknown {self.kind} '{name}'. Available: {sorted(self._entries)}"
            ) from None

    def build(self, cfg: Any = None, **overrides: Any) -> Any:
        """Instantiate a component from a config block.

        ``cfg`` may be a mapping containing a ``name`` (or ``type``) key plus
        constructor kwargs, or a plain string naming the component. Extra
        ``overrides`` are merged in and win over the config, which is how the
        model builder injects runtime-derived values such as ``geo_dim``.
        """
        if cfg is None:
            cfg = {}
        if isinstance(cfg, str):
            cfg = {"name": cfg}
        if not isinstance(cfg, Mapping):
            raise TypeError(
                f"{self.kind} config must be a mapping or a string, got {type(cfg)!r}"
            )

        kwargs = {k: v for k, v in cfg.items() if k not in _NAME_KEYS}
        name = None
        for key in _NAME_KEYS:
            if key in cfg:
                name = cfg[key]
                break
        if name is None:
            raise KeyError(
                f"{self.kind} config is missing a 'name' key: {dict(cfg)!r}"
            )

        kwargs.update(overrides)
        ctor = self.get(name)
        kwargs = self._drop_foreign_kwargs(name, ctor, kwargs)

        try:
            return ctor(**kwargs)
        except TypeError as exc:  # surface the offending component clearly
            raise TypeError(
                f"Failed to build {self.kind} '{name}' with kwargs "
                f"{sorted(kwargs)}: {exc}"
            ) from exc

    def _drop_foreign_kwargs(
        self, name: str, ctor: Callable[..., Any], kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Drop kwargs the constructor cannot accept, loudly.

        This exists for one specific, very common situation: swapping a
        component via a dot-path override. ``--set model.fusion.name=concat``
        changes only the ``name``, so a ``num_heads`` left over from the
        previously configured ``cross_attention`` reaches ``ConcatFusion``,
        which rejects it - and the sweep dies partway through. (Config
        ``_base_`` inheritance handles the same case up front; see
        ``mosaic.config.merge_dicts``. Overrides are applied after merging, so
        they need their own guard.)

        Dropping is deliberately *not* silent: a warning names every discarded
        key, because the other way to reach this code is a plain typo, and a
        silently ignored hyperparameter would invalidate an experiment. Configs
        checked into ``configs/`` are additionally validated by
        ``tests/test_shipped_configs.py``, which builds every one of them.
        """
        try:
            signature = inspect.signature(ctor)
        except (TypeError, ValueError):  # builtins / C extensions
            return kwargs

        parameters = signature.parameters
        # A component taking **kwargs accepts anything; leave it alone.
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return kwargs

        accepted = {
            key
            for key, param in parameters.items()
            if param.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        foreign = sorted(set(kwargs) - accepted)
        if not foreign:
            return kwargs

        logger.warning(
            "%s '%s' does not accept %s; dropping. This normally means a "
            "component was swapped by an override (e.g. --set %s.name=%s) and "
            "these keys belong to the previous one. If you meant to set them, "
            "check the spelling against %s's signature.",
            self.kind,
            name,
            foreign,
            self.kind,
            name,
            ctor.__name__ if hasattr(ctor, "__name__") else name,
        )
        return {k: v for k, v in kwargs.items() if k in accepted}

    # ------------------------------------------------------------------
    # dunder helpers
    # ------------------------------------------------------------------
    def keys(self):
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._entries))

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        return f"Registry(kind={self.kind!r}, entries={self.keys()})"


# ----------------------------------------------------------------------
# Global registries - one per swappable axis in the MOSAIC pipeline.
# ----------------------------------------------------------------------
GEOMETRY_ENCODERS = Registry("geometry_encoder")
IMAGE_ENCODERS = Registry("image_encoder")
FUSIONS = Registry("fusion")
DECODERS = Registry("decoder")
MODELS = Registry("model")
DATASETS = Registry("dataset")
FRAGMENTERS = Registry("fragmenter")
TEXT_DETECTORS = Registry("text_detector")
TEXT_RECOGNIZERS = Registry("text_recognizer")
