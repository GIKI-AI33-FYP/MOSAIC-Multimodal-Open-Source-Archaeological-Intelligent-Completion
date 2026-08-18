# Vendored from PoinTr

Source: https://github.com/yuxumin/PoinTr (commit `4603257`, MIT License, see `LICENSE` in this folder).

## What was kept

Only the files needed to build the `PoinTr` model, load an upstream `.pth`
checkpoint, and run inference -- not the full repo (no dataset zoo, no
training-loop utilities, no other baseline models like GRNet/PCN/TopNet).

| Vendored path | From upstream | Why |
|---|---|---|
| `_pointr_core/PoinTr.py` | `models/PoinTr.py` | the model itself |
| `_pointr_core/Transformer.py`, `Transformer_utils.py` | `models/Transformer*.py` | PCTransformer encoder/decoder backbone |
| `_pointr_core/dgcnn_group.py` | `models/dgcnn_group.py` | DGCNN grouping used by the encoder |
| `_pointr_core/build.py`, `__init__.py` | `models/build.py`, `__init__.py` | registry-based model construction (trimmed to register only `PoinTr`, not GRNet/PCN/TopNet/FoldingNet/SnowFlakeNet/AdaPoinTr) |
| `_pointr_utils/config.py` | `utils/config.py` | YAML cfg parsing |
| `_pointr_utils/registry.py` | `utils/registry.py` | the `MODELS` registry `build.py` uses |
| `_pointr_utils/logger.py` | `utils/logger.py` | imported (`from utils.logger import *`) by Transformer*.py |
| `_pointr_extensions/chamfer_dist/` | `extensions/chamfer_dist/` | CUDA Chamfer Distance extension -- required just to `import` `PoinTr.py` (it imports `ChamferDistanceL1` at module level for the training loss), not only for training |
| `PoinTr_ShapeNet55_original.yaml` | `cfgs/ShapeNet55_models/PoinTr.yaml` | reference only -- the config tied to the CD=1.09e-3 pretrained checkpoint. `configs/pointr_baseline.yaml` (MOSAIC's own config, one level up) is what code actually reads. |

Not vendored: `extensions/{cubic_feature_sampling,gridding,gridding_loss,emd}`
(GRNet-only, unused by PoinTr), `datasets/` (we write our own Dataset class
against our own fragment data, per Step 2), `tools/` (its `builder.py`
imports `timm.scheduler` and a full dataset zoo just to expose two ~15-line
functions -- reimplemented directly in `../pointr_adapted.py` instead).

## What was changed, and why

1. **Package rename**: `models/` -> `_pointr_core/`, `utils/` -> `_pointr_utils/`,
   `extensions/` -> `_pointr_extensions/`. Upstream's top-level package names
   (`models`, `utils`) collide with MOSAIC's own top-level `models/` package
   -- importing both in the same process would be ambiguous/order-dependent.
   All internal `from utils...`/`from extensions...`/`import models...`
   references were updated to match (verified with a repo-wide grep for
   stale references after the rename).
2. **`_pointr_core/PoinTr.py`, `Fold.__init__`**: removed a hardcoded
   `.folding_seed = ....cuda()`. `forward()` already re-projects this tensor
   to `x.device` on every call, so the eager `.cuda()` was both redundant
   and non-portable (crashed model construction outright on any machine
   without a CUDA device present, even before running anything). Replaced
   with `register_buffer(...)`, which moves correctly with `.to(device)`.
3. **`_pointr_core/Transformer.py`, `pos_encoding_sin_wave`**: same fix,
   `torch.arange(D, ...).cuda()` -> `torch.arange(D, ..., device=coor.device)`.
4. **`_pointr_core/__init__.py`**: trimmed to only import/register `PoinTr`
   (upstream's `__init__.py` imports all six baseline models unconditionally,
   which would otherwise force vendoring GRNet/PCN/TopNet/FoldingNet/
   SnowFlakeNet/AdaPoinTr and their extra CUDA extensions too).

Neither fix changes model numerics on GPU -- both only affect where a
tensor is initially placed, and both were dead ends anyway without the
compiled CUDA ops described below.

## Still fundamentally CUDA-only

`_pointr_core/Transformer_utils.py` and `_pointr_core/dgcnn_group.py` call
`pointnet2_ops.pointnet2_utils` (furthest-point-sampling, ball-query
grouping, three-NN interpolation) directly inside the encoder's forward
pass. `pointnet2_ops` is an external package of compiled CUDA kernels with
**no CPU implementation** -- this is not something the rename/fixes above
touch. `import _pointr_core.PoinTr` will raise `ModuleNotFoundError` for
`pointnet2_ops` on any machine that hasn't built it, and building it
requires nvcc + a CUDA-capable GPU. See `../colab_bootstrap.sh`.
