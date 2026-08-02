"""Demo callback tests.

Gradio itself is not exercised (it needs a browser); the callback logic behind
it is, because that is where the real failure modes live - bad uploads, missing
checkpoints, and the normalisation round-trip.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "demo"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import app as demo_app  # noqa: E402

from mosaic.utils.io import save_point_cloud  # noqa: E402


@pytest.fixture
def tiny_demo_state(tmp_path, tiny_model_cfg):
    """Load a small model into the demo's global state."""
    import yaml

    cfg = {
        "experiment": {"name": "demo_test"},
        "model": {"name": "mosaic_completion", **tiny_model_cfg},
        "data": {"render": {"image_size": 32, "azimuths": [0.0], "elevations": [20.0]}},
        "inscription": {
            "detector": {"name": "mser", "min_area": 50},
            "recognizer": {"name": "echo", "text": "IMPERATOR"},
        },
    }
    path = tmp_path / "demo.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    demo_app.load_pipeline(checkpoint=None, config=str(path), device="cpu")
    yield
    demo_app.STATE.update({"model": None, "config": None, "device": None,
                           "inscription": None, "trained": False})


@pytest.fixture
def cloud_file(tmp_path, sphere_points):
    return str(save_point_cloud(sphere_points, tmp_path / "fragment.ply"))


class TestLoadPipeline:
    def test_loads_without_a_checkpoint(self, tiny_demo_state):
        assert demo_app.STATE["model"] is not None
        assert demo_app.STATE["trained"] is False

    def test_missing_checkpoint_falls_back_to_random_weights(self, tmp_path, tiny_demo_state):
        demo_app.load_pipeline(checkpoint=str(tmp_path / "absent.pt"), device="cpu")
        assert demo_app.STATE["model"] is not None
        assert demo_app.STATE["trained"] is False

    def test_loads_a_real_checkpoint(self, tmp_path, tiny_model_cfg):
        from mosaic.engine import save_checkpoint
        from mosaic.models import build_model

        checkpoint = tmp_path / "best.pt"
        save_checkpoint(checkpoint, build_model(tiny_model_cfg))
        # No config: the demo falls back to configs/base.yaml, whose model does
        # not match, so loading must be attempted against the right config.
        import yaml

        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            yaml.safe_dump({"experiment": {"name": "t"},
                            "model": {"name": "mosaic_completion", **tiny_model_cfg}}),
            encoding="utf-8",
        )
        demo_app.load_pipeline(checkpoint=str(checkpoint), config=str(cfg_path),
                               device="cpu")
        assert demo_app.STATE["trained"] is True


class TestReconstructCallback:
    def test_no_upload_returns_a_prompt(self, tiny_demo_state):
        figure, text, status, download = demo_app.reconstruct(None, None)
        assert figure is None and download is None
        assert "Upload" in status

    def test_unreadable_file_reports_the_reason(self, tmp_path, tiny_demo_state):
        bad = tmp_path / "not_a_cloud.npy"
        bad.write_text("garbage", encoding="utf-8")
        _, _, status, _ = demo_app.reconstruct(str(bad), None)
        assert "Could not read" in status

    def test_too_few_points_is_rejected(self, tmp_path, tiny_demo_state):
        path = save_point_cloud(np.zeros((4, 3), dtype=np.float32), tmp_path / "tiny.ply")
        _, _, status, _ = demo_app.reconstruct(str(path), None)
        assert "too few" in status

    def test_happy_path_produces_a_completion(self, cloud_file, tiny_demo_state):
        figure, text, status, download = demo_app.reconstruct(
            cloud_file, None, n_input_points=128
        )
        assert "completed" in status
        assert download is not None and Path(download).is_file()

    def test_untrained_output_is_labelled_as_such(self, cloud_file, tiny_demo_state):
        """A random-weights reconstruction must never be mistaken for a result."""
        _, _, status, _ = demo_app.reconstruct(cloud_file, None, n_input_points=128)
        assert "not a result" in status

    def test_downloaded_cloud_is_in_original_coordinates(self, tmp_path, tiny_demo_state):
        """The model works in unit-sphere space; the download must be mapped
        back, or a museum's measurements would be meaningless."""
        from mosaic.utils.io import load_point_cloud

        offset = np.array([100.0, 50.0, -20.0], dtype=np.float32)
        rng = np.random.default_rng(0)
        points = (rng.normal(size=(512, 3)) * 8.0 + offset).astype(np.float32)
        path = save_point_cloud(points, tmp_path / "offset.ply")

        _, _, _, download = demo_app.reconstruct(str(path), None, n_input_points=128)
        completed = load_point_cloud(download)
        # Should land near the input's centroid, not near the origin.
        assert np.linalg.norm(completed.mean(axis=0) - offset) < 40.0

    def test_inscription_runs_when_an_image_is_supplied(self, cloud_file, text_image,
                                                        tiny_demo_state):
        _, text, _, _ = demo_app.reconstruct(
            cloud_file, text_image, n_input_points=128, run_inscription=True
        )
        assert "IMPERATOR" in text

    def test_inscription_can_be_switched_off(self, cloud_file, text_image, tiny_demo_state):
        _, text, _, _ = demo_app.reconstruct(
            cloud_file, text_image, n_input_points=128, run_inscription=False
        )
        assert text == ""

    def test_works_with_no_photograph(self, cloud_file, tiny_demo_state):
        _, text, status, _ = demo_app.reconstruct(cloud_file, None, n_input_points=128)
        assert text == "" and "completed" in status
