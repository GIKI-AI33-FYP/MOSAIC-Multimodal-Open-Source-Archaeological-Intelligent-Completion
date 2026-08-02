"""Gradio demo: upload a fragment, get a completion and a transliteration.

    python demo/app.py --checkpoint runs/<run>/checkpoints/best.pt \
        --config runs/<run>/config.resolved.yaml

Runs with no checkpoint too (random weights), which is useful for building and
styling the interface before any model is trained - the output is labelled as
untrained so nobody mistakes it for a result.

Deployment to HuggingFace Spaces: set ``MOSAIC_CHECKPOINT`` and
``MOSAIC_CONFIG`` as Space variables pointing at files in the repo, then this
module runs unchanged as ``app.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mosaic.config import load_config  # noqa: E402
from mosaic.data.render import render_multiview  # noqa: E402
from mosaic.engine.trainer import resolve_device  # noqa: E402
from mosaic.inscription import build_inscription_pipeline  # noqa: E402
from mosaic.models import build_model  # noqa: E402
from mosaic.utils.io import load_point_cloud, save_point_cloud  # noqa: E402
from mosaic.utils.logging import get_logger, setup_logging  # noqa: E402
from mosaic.utils.pointcloud import normalize_unit_sphere, resample_points  # noqa: E402

logger = get_logger("demo")

DESCRIPTION = """
# MOSAIC - Archaeological Artifact Reconstruction

Upload a **partial 3D scan** (`.ply`, `.npy`, `.xyz`, `.pcd`) of a fragmented
artifact and, optionally, a **photograph** of its surface.

* The geometry branch completes the missing structure.
* The inscription branch detects and transliterates any visible text.

Built for GIKI FYP AI-33 - Bushrah Zulfiqar, Ammar Riaz, Hamza Elahi, Taaha Shabbir.
"""

STATE = {"model": None, "config": None, "device": None, "inscription": None,
         "trained": False}


# ----------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------
def load_pipeline(
    checkpoint: Optional[str] = None,
    config: Optional[str] = None,
    device: str = "auto",
) -> None:
    """Populate ``STATE`` with a model and an inscription pipeline."""
    resolved_device = resolve_device(device)

    if config:
        cfg = load_config(config)
    else:
        # A small default so the interface is usable before anything is trained.
        cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "base.yaml")

    model = build_model(cfg.get_path("model"))
    trained = False
    if checkpoint and Path(checkpoint).is_file():
        from mosaic.engine import load_model_weights

        load_model_weights(model, checkpoint, map_location=resolved_device)
        trained = True
    elif checkpoint:
        logger.warning("Checkpoint %s not found; using random weights.", checkpoint)

    model.to(resolved_device).eval()

    STATE.update(
        {
            "model": model,
            "config": cfg,
            "device": resolved_device,
            "trained": trained,
            # The echo recogniser keeps the demo importable with no TrOCR
            # download; swap to trocr in the config for the real thing.
            "inscription": build_inscription_pipeline(
                cfg.get_path("inscription", {"detector": {"name": "mser"},
                                             "recognizer": {"name": "echo"}})
            ),
        }
    )
    logger.info("Demo ready on %s (trained weights: %s)", resolved_device, trained)


# ----------------------------------------------------------------------
# inference
# ----------------------------------------------------------------------
def reconstruct(
    point_cloud_file,
    image,
    n_input_points: int = 2048,
    run_inscription: bool = True,
):
    """Gradio callback. Returns ``(plot, transliteration, status, download)``."""
    if STATE["model"] is None:
        load_pipeline()

    if point_cloud_file is None:
        return None, "", "Upload a partial point cloud to begin.", None

    try:
        path = point_cloud_file if isinstance(point_cloud_file, str) else point_cloud_file.name
        raw = load_point_cloud(path)
    except Exception as exc:  # noqa: BLE001 - surface the reason to the user
        return None, "", f"Could not read the point cloud: {exc}", None

    if len(raw) < 16:
        return None, "", f"Only {len(raw)} points found - too few to complete.", None

    # Normalise exactly as training did, and remember the transform so the
    # output can be returned in the artifact's original coordinates.
    normalized, centroid, scale = normalize_unit_sphere(raw)
    resampled = resample_points(normalized, int(n_input_points),
                                np.random.default_rng(0))
    partial = torch.from_numpy(resampled).float().unsqueeze(0).to(STATE["device"])

    images_tensor = None
    if STATE["model"].uses_images:
        # The model was trained on renders of the partial cloud, so that is
        # what it must see here - not the uploaded photograph, which has
        # completely different statistics.
        render_cfg = STATE["config"].get_path("data.render", {})
        views = render_multiview(
            resampled,
            elevations=render_cfg.get("elevations", (20.0,)),
            azimuths=render_cfg.get("azimuths", (0.0, 90.0, 180.0, 270.0)),
            image_size=int(render_cfg.get("image_size", 224)),
        )
        images_tensor = (
            torch.from_numpy(np.ascontiguousarray(views.transpose(0, 3, 1, 2)))
            .float()
            .unsqueeze(0)
            .to(STATE["device"])
        )

    with torch.no_grad():
        completed = STATE["model"](partial, images=images_tensor)["fine"]
    completed_np = completed.squeeze(0).cpu().numpy()

    figure = _plot(resampled, completed_np)

    download_path = None
    try:
        import tempfile

        tmp = Path(tempfile.gettempdir()) / "mosaic_completion.ply"
        save_point_cloud(completed_np * scale + centroid, tmp)
        download_path = str(tmp)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not write the download file: %s", exc)

    transliteration = ""
    if run_inscription and image is not None:
        try:
            result = STATE["inscription"].run(np.asarray(image))
            transliteration = result.text or "(no text detected)"
        except Exception as exc:  # noqa: BLE001
            transliteration = f"Inscription pipeline failed: {exc}"

    status = (
        f"Input {len(raw)} pts -> resampled {len(resampled)} -> "
        f"completed {len(completed_np)} pts."
    )
    if not STATE["trained"]:
        status += (
            "  **Warning: no trained checkpoint loaded - this output is random "
            "and is not a result.**"
        )
    return figure, transliteration, status, download_path


def _plot(partial: np.ndarray, completed: np.ndarray):
    """Interactive 3D scatter of the input against the completion."""
    try:
        import plotly.graph_objects as go
    except ImportError:  # pragma: no cover - optional dep
        return None

    figure = go.Figure()
    figure.add_trace(
        go.Scatter3d(
            x=completed[:, 0], y=completed[:, 1], z=completed[:, 2],
            mode="markers", name="completed",
            marker=dict(size=1.6, color="#4c9be8", opacity=0.55),
        )
    )
    # Input drawn second and larger, so it reads on top of the completion.
    figure.add_trace(
        go.Scatter3d(
            x=partial[:, 0], y=partial[:, 1], z=partial[:, 2],
            mode="markers", name="input fragment",
            marker=dict(size=2.4, color="#e8734c"),
        )
    )
    figure.update_layout(
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=0, r=0, t=28, b=0),
        legend=dict(orientation="h", y=1.05),
        height=560,
    )
    return figure


# ----------------------------------------------------------------------
# interface
# ----------------------------------------------------------------------
def build_interface():
    import gradio as gr

    with gr.Blocks(title="MOSAIC - Artifact Reconstruction") as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=1):
                pcd_input = gr.File(
                    label="Partial point cloud (.ply / .npy / .xyz / .pcd)",
                    file_types=[".ply", ".npy", ".npz", ".xyz", ".pcd", ".pts"],
                )
                image_input = gr.Image(label="Surface photograph (optional)", type="numpy")
                n_points = gr.Slider(
                    512, 8192, value=2048, step=512, label="Input points (resampled)"
                )
                do_inscription = gr.Checkbox(value=True, label="Run inscription pipeline")
                run_button = gr.Button("Reconstruct", variant="primary")

            with gr.Column(scale=2):
                plot_output = gr.Plot(label="Reconstruction")
                text_output = gr.Textbox(label="Inscription transliteration", lines=3)
                status_output = gr.Markdown()
                file_output = gr.File(label="Download completed cloud (.ply)")

        run_button.click(
            fn=reconstruct,
            inputs=[pcd_input, image_input, n_points, do_inscription],
            outputs=[plot_output, text_output, status_output, file_output],
        )

        gr.Markdown(
            "Reconstructions are **hypotheses**, not evidence. Every output "
            "should be reviewed by a domain expert before it informs any "
            "interpretation of an artifact."
        )
    return demo


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the MOSAIC demo.")
    parser.add_argument("--checkpoint", default=os.environ.get("MOSAIC_CHECKPOINT"))
    parser.add_argument("--config", default=os.environ.get("MOSAIC_CONFIG"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--share", action="store_true", help="Create a public link.")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging("INFO", force=True)
    load_pipeline(args.checkpoint, args.config, args.device)
    build_interface().launch(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
