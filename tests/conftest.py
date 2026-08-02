"""Shared pytest fixtures.

Everything here runs on CPU with no network access and no optional
dependencies, so `pytest` works on a fresh clone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Make the repo importable without installing it.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mosaic.utils.seed import seed_everything  # noqa: E402


@pytest.fixture(autouse=True)
def _deterministic():
    """Seed every test. Flaky tests waste more time than they ever save."""
    seed_everything(1234)
    yield


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def sphere_points(rng) -> np.ndarray:
    """1024 points uniformly on the unit sphere."""
    vec = rng.normal(size=(1024, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return vec.astype(np.float32)


@pytest.fixture
def cube_points(rng) -> np.ndarray:
    """512 points filling the unit cube - a volume, not a surface."""
    return rng.uniform(-1, 1, size=(512, 3)).astype(np.float32)


@pytest.fixture
def batch_points() -> torch.Tensor:
    """(2, 256, 3) batched cloud."""
    return torch.randn(2, 256, 3)


@pytest.fixture
def tiny_model_cfg() -> dict:
    """A model small enough that a full forward/backward is milliseconds."""
    return {
        "geometry_encoder": {
            "name": "pointr",
            "num_groups": 16,
            "group_size": 8,
            "embed_dim": 32,
            "depth": 2,
            "num_heads": 4,
            "local_k": 4,
        },
        "image_encoder": "none",
        "fusion": "none",
        "decoder": {
            "name": "transformer",
            "num_coarse": 8,
            "grid_size": 2,
            "depth": 1,
            "num_heads": 4,
        },
    }


@pytest.fixture
def tiny_data_cfg() -> dict:
    """Toy-shape data config matching ``tiny_model_cfg``'s point budget."""
    return {
        "name": "toy_shapes",
        "n_partial": 128,
        "n_complete": 256,
        "batch_size": 2,
        "num_workers": 0,
        "render_images": False,
        "train": {"n_samples": 8},
        "val": {"n_samples": 4},
        "test": {"n_samples": 4},
    }


@pytest.fixture
def text_image() -> np.ndarray:
    """A synthetic 'carved inscription' - six glyph-like marks on stone.

    Deliberately *not* a clean binary image. Real epigraphic photos have a
    lighting gradient, surface noise, and soft shadow edges rather than hard
    ones, and preprocessing that helps on real stone (CLAHE) behaves
    degenerately on a two-valued synthetic image. Testing against a clean
    binary would therefore validate the pipeline on input it will never see.
    """
    height, width = 96, 320
    rng = np.random.default_rng(0)

    # Stone: mid-tone base + a raking-light gradient + fine surface grain.
    gradient = np.linspace(0.85, 1.15, width)[None, :]
    stone = 175.0 * gradient + rng.normal(0, 4.0, size=(height, width))

    # Glyphs: darker recesses (shadow inside the carved stroke).
    for i in range(6):
        x = 20 + i * 48
        stone[36:60, x : x + 26] -= 70.0

    image = np.clip(stone, 0, 255).astype(np.uint8)
    # Soft edges: carving has bevelled walls, not step discontinuities.
    try:
        import cv2

        image = cv2.GaussianBlur(image, (3, 3), 0)
    except ImportError:  # pragma: no cover - cv2 is a listed dep
        pass
    return np.repeat(image[:, :, None], 3, axis=2)
