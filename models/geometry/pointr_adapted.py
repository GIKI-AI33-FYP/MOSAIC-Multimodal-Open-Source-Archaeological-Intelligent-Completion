"""Clean, importable wrapper around the vendored PoinTr model.

Upstream: https://github.com/yuxumin/PoinTr (MIT License, vendored under
``models/geometry/PoinTr/`` -- see that folder's ``NOTICE.md`` for exactly
what was kept, what was trimmed, and why).

Why this file exists instead of importing PoinTr's own ``tools/builder.py``
and ``tools/inference.py`` directly:
  - Those pull in training-only dependencies (a full dataset zoo, timm LR
    schedulers, tensorboardX, distributed-training helpers) that have
    nothing to do with "build a model, load weights, run it".
  - This module exposes exactly that minimal surface, with our own
    config schema (see ``configs/pointr_baseline.yaml``) instead of
    upstream's nested train/val/test dataset config format.

HARD REQUIREMENT -- READ THIS BEFORE FILING A BUG:
PoinTr's encoder (``_pointr_core/Transformer_utils.py``,
``_pointr_core/dgcnn_group.py``) calls into ``pointnet2_ops``, a package of
custom CUDA kernels (furthest-point-sampling, ball-query grouping, three-NN
interpolation) with **no CPU fallback**. Its training loss
(``_pointr_extensions/chamfer_dist``) is also a compiled CUDA extension.
Both must be built with nvcc against a matching CUDA toolkit before this
module can construct a model at all. There is no way to "run PoinTr on
CPU" short of rewriting those kernels in pure PyTorch, which is out of
scope here. See ``models/geometry/colab_bootstrap.sh`` to provision this on
a Colab GPU runtime.

This module is safe to *import* on any machine (CPU included) -- all the
CUDA-only pieces are imported lazily inside the functions that need them,
so you can call :func:`describe_environment` to get a diagnostic report
without a GPU present.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

POINTR_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PoinTr")


class PoinTrEnvironmentError(RuntimeError):
    """Raised when the CUDA-only PoinTr stack isn't available on this machine."""


def _ensure_vendored_on_path() -> None:
    """Put the vendored PoinTr package roots on sys.path (idempotent).

    Only ``models/geometry/PoinTr`` is added -- not the MOSAIC project
    root -- and the inner packages were renamed to ``_pointr_core`` /
    ``_pointr_utils`` / ``_pointr_extensions`` specifically so this never
    shadows MOSAIC's own top-level ``models`` package.
    """
    if POINTR_VENDOR_DIR not in sys.path:
        sys.path.insert(0, POINTR_VENDOR_DIR)


def describe_environment() -> dict:
    """Diagnostic report of what's available on this machine. Never raises.

    Safe to call anywhere (CPU-only laptop, CI, Colab) -- used by
    ``experiments/sanity_check.py`` to explain *why* a step is being
    skipped instead of failing silently.
    """
    _ensure_vendored_on_path()

    report = {
        "torch_importable": False,
        "torch_import_error": None,
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_name": None,
        "pointnet2_ops_importable": False,
        "chamfer_ext_importable": False,
        "timm_importable": False,
        "easydict_importable": False,
    }

    try:
        # Observed on a real machine: a broken/mismatched Microsoft Visual
        # C++ Redistributable makes even a plain CPU torch import raise
        # OSError (WinError 1114) deep inside torch's DLL loader, before
        # any of our code runs. That's a machine-level problem unrelated
        # to PoinTr/CUDA, so it gets its own diagnostic field instead of
        # crashing this function.
        import torch
    except Exception as exc:  # noqa: BLE001 - genuinely want to catch anything here
        report["torch_import_error"] = f"{type(exc).__name__}: {exc}"
        return report

    report["torch_importable"] = True
    report["torch_version"] = torch.__version__
    report["cuda_available"] = torch.cuda.is_available()
    report["cuda_device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    try:
        import pointnet2_ops  # noqa: F401

        report["pointnet2_ops_importable"] = True
    except ImportError:
        pass

    try:
        import _pointr_extensions.chamfer_dist as cd  # noqa: F401

        report["chamfer_ext_importable"] = True
    except ImportError:
        pass

    try:
        import timm  # noqa: F401

        report["timm_importable"] = True
    except ImportError:
        pass

    try:
        import easydict  # noqa: F401

        report["easydict_importable"] = True
    except ImportError:
        pass

    return report


def _require_cuda_stack() -> None:
    """Fail fast with an actionable message instead of a confusing ImportError."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise PoinTrEnvironmentError(
            f"torch itself failed to import ({type(exc).__name__}: {exc}). "
            "This is a local Python/torch installation problem (e.g. a "
            "missing Microsoft Visual C++ Redistributable on Windows), not "
            "a PoinTr issue. Fix the local torch install, or skip straight "
            "to running this on Colab via models/geometry/colab_bootstrap.sh."
        ) from exc

    if not torch.cuda.is_available():
        raise PoinTrEnvironmentError(
            "PoinTr requires a CUDA GPU (pointnet2_ops has no CPU kernels). "
            "torch.cuda.is_available() is False on this machine. "
            "Run models/geometry/colab_bootstrap.sh on a Colab GPU runtime "
            "(or any CUDA machine) and run this step there instead. "
            "Call pointr_adapted.describe_environment() for a full diagnostic."
        )

    _ensure_vendored_on_path()
    try:
        import pointnet2_ops  # noqa: F401
    except ImportError as exc:
        raise PoinTrEnvironmentError(
            "pointnet2_ops is not installed/built. On the GPU machine run:\n"
            "  pip install \"git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib\"\n"
            "(see models/geometry/colab_bootstrap.sh for the full sequence)."
        ) from exc

    try:
        import _pointr_extensions.chamfer_dist  # noqa: F401
    except ImportError as exc:
        raise PoinTrEnvironmentError(
            "The chamfer_dist CUDA extension is not built. On the GPU machine run:\n"
            f"  cd {POINTR_VENDOR_DIR}/_pointr_extensions/chamfer_dist && python setup.py install\n"
            "(see models/geometry/colab_bootstrap.sh for the full sequence)."
        ) from exc


@dataclass
class PoinTrModelConfig:
    """Mirrors the `model:` block PoinTr's own ShapeNet-55 cfg uses.

    Defaults match cfgs/ShapeNet55_models/PoinTr.yaml upstream (the config
    tied to the CD=1.09e-3 pretrained checkpoint), vendored for reference
    at models/geometry/PoinTr/PoinTr_ShapeNet55_original.yaml.
    """

    name: str = "PoinTr"
    num_pred: int = 6144
    num_query: int = 96
    knn_layer: int = 1
    trans_dim: int = 384
    num_input_points: int = 2048


def build_model(cfg: Optional[PoinTrModelConfig] = None, device: Optional[str] = None):
    """Construct a fresh (randomly initialized) PoinTr model. Requires CUDA.

    Returns the model already moved to `device` (default "cuda").
    """
    cfg = cfg or PoinTrModelConfig()
    _require_cuda_stack()
    device = device or "cuda"

    import torch
    from easydict import EasyDict

    import _pointr_core  # noqa: F401  (registers "PoinTr" in the MODELS registry)
    from _pointr_core.build import build_model_from_cfg

    model_cfg = EasyDict(
        {
            "NAME": cfg.name,
            "num_pred": cfg.num_pred,
            "num_query": cfg.num_query,
            "knn_layer": cfg.knn_layer,
            "trans_dim": cfg.trans_dim,
        }
    )
    model = build_model_from_cfg(model_cfg)
    return model.to(device)


def load_checkpoint(model, ckpt_path: str) -> dict:
    """Load an upstream PoinTr .pth checkpoint into `model` in place.

    Re-implements the ~15 lines of tools/builder.py:load_model rather than
    importing that module, since it also imports timm's LR-scheduler stack
    that has nothing to do with checkpoint loading.

    Returns whatever metadata (epoch/metrics) was stored alongside the
    weights, for logging.
    """
    import torch

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu")
    if state_dict.get("model") is not None:
        base_ckpt = {k.replace("module.", ""): v for k, v in state_dict["model"].items()}
    elif state_dict.get("base_model") is not None:
        base_ckpt = {k.replace("module.", ""): v for k, v in state_dict["base_model"].items()}
    else:
        raise RuntimeError(f"Unrecognized checkpoint format at {ckpt_path} (no 'model'/'base_model' key)")

    model.load_state_dict(base_ckpt)
    return {
        "epoch": state_dict.get("epoch", -1),
        "metrics": state_dict.get("metrics", None),
    }


def _resample_to_n_points(pc: np.ndarray, n_points: int) -> np.ndarray:
    """Match upstream's UpSamplePoints transform exactly (random tile + subsample)."""
    curr = pc.shape[0]
    need = n_points - curr

    if need < 0:
        return pc[np.random.permutation(n_points)]

    while curr <= need:
        pc = np.tile(pc, (2, 1))
        need -= curr
        curr *= 2

    choice = np.random.permutation(need)
    return np.concatenate((pc, pc[choice]))


def preprocess_point_cloud(xyz: np.ndarray, n_points: int = 2048):
    """Center + unit-sphere-normalize + resample to n_points, matching how
    the ShapeNet-55 pretrained checkpoint expects its input (see upstream
    tools/inference.py). Returns (resampled_xyz, centroid, scale) so the
    caller can denormalize the prediction with `postprocess_point_cloud`.
    """
    centroid = np.mean(xyz, axis=0)
    centered = xyz - centroid
    scale = np.max(np.sqrt(np.sum(centered**2, axis=1)))
    normalized = centered / scale
    resampled = _resample_to_n_points(normalized.astype(np.float32), n_points)
    return resampled, centroid, scale


def postprocess_point_cloud(pred_xyz: np.ndarray, centroid: np.ndarray, scale: float) -> np.ndarray:
    return pred_xyz * scale + centroid


def run_inference(model, partial_xyz: np.ndarray, device: Optional[str] = None, n_points: int = 2048) -> dict:
    """Run a single partial point cloud through PoinTr. Requires CUDA.

    Args:
        model: a model returned by build_model() with weights loaded.
        partial_xyz: (N, 3) float array, arbitrary scale/N.
        n_points: input size the model was trained on (2048 for the
            ShapeNet-55 checkpoint).

    Returns:
        dict with 'coarse' (M,3) and 'fine' (num_pred,3) arrays, both
        denormalized back into the input point cloud's original frame.
    """
    _require_cuda_stack()
    import torch

    device = device or "cuda"
    resampled, centroid, scale = preprocess_point_cloud(partial_xyz, n_points)

    model.eval()
    with torch.no_grad():
        inp = torch.from_numpy(resampled).unsqueeze(0).to(device)
        coarse, fine = model(inp)

    coarse_np = postprocess_point_cloud(coarse.squeeze(0).detach().cpu().numpy(), centroid, scale)
    fine_np = postprocess_point_cloud(fine.squeeze(0).detach().cpu().numpy(), centroid, scale)
    return {"coarse": coarse_np, "fine": fine_np}
