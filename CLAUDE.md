# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

MOSAIC (Multimodal Open-Source Archaeological Intelligent Completion) is a GIKI
final-year project (Batch AI-33). It reconstructs fragmented archaeological
artifacts from a partial 3D scan plus optional RGB imagery, and transliterates
surface inscriptions to Latin script.

The project is framed as **empirical comparison, not fixed-architecture
research**. Every design choice is meant to be justified by an experiment. That
framing drives the whole codebase: components are swappable by name from a
config, so an ablation row is a config edit rather than a code change.

Team ownership:

| Member  | Stream                                    | Main code                       |
| ------- | ----------------------------------------- | ------------------------------- |
| Ammar   | 3D geometry / PoinTr                      | `mosaic/models/geometry/`       |
| Hamza   | Synthetic fragmentation, generative decoder | `mosaic/data/fragmentation.py`, `mosaic/models/decoder/` |
| Bushrah | CLIP integration, cross-attention fusion  | `mosaic/models/image/`, `mosaic/models/fusion/` |
| Taaha   | Inscription pipeline, Gradio demo         | `mosaic/inscription/`, `demo/`  |

`docs/FYP Master Execution Plan.md` is the project plan. It is a plan, not a
spec — where the code departs from it, the departure is documented in the
relevant module docstring (see "Deliberate departures" below).

## Commands

```bash
# Pre-flight: full pipeline on toy shapes, CPU, ~30 s. Run after any real change.
python experiments/train.py --config configs/smoke.yaml

# Shapes and parameter counts only, no training
python experiments/train.py --config configs/<cfg>.yaml --dry-run

# Train
python experiments/train.py --config configs/ablation/d_fusion_cross_attention.yaml

# Override anything without editing a file
python experiments/train.py --config configs/base.yaml \
    --set model.fusion.name=concat trainer.epochs=50 output_dir=runs/quick

# Evaluate a checkpoint (use the *resolved* config from the run directory)
python experiments/evaluate.py --config runs/<run>/config.resolved.yaml \
    --checkpoint runs/<run>/checkpoints/best.pt --split test

# Ablation sweep -> results.md / results.csv / results.json
python experiments/ablation_runner.py --configs configs/ablation/*.yaml
python experiments/ablation_runner.py --config configs/base.yaml \
    --sweep model.fusion.name=none,concat,cross_attention,gate

# Bake meshes into point clouds (needs trimesh; no GPU)
python experiments/prepare_data.py --input data/raw/smithsonian \
    --output data/processed/smithsonian --n-points 16384

# Inscription branch
python experiments/run_inscription.py --config configs/inscription.yaml \
    --images data/inscriptions/images --labels data/inscriptions/labels.csv

# Demo
python demo/app.py --checkpoint runs/<run>/checkpoints/best.pt \
    --config runs/<run>/config.resolved.yaml

# Tests
python -m pytest tests/ -q
python -m pytest tests/test_models.py -q -k fusion
```

## Architecture

Four swappable stages, wired in `mosaic/models/completion.py`:

```
partial cloud --> geometry encoder --.
                                      >-- fusion --> decoder --> completed cloud
rendered views --> image encoder ----'
```

Each stage is looked up from a registry in `mosaic/registry.py`.
`MosaicCompletionModel` knows only the contracts, never the concrete classes.

**Contracts — do not break these without updating every implementation:**

- Geometry encoder: `forward(xyz: (B,N,3)) -> {"tokens": (B,G,C), "centers": (B,G,3), "global": (B,C)}`, plus an `out_dim` property.
- Image encoder: `forward(images: (B,V,3,H,W)) -> (B,T,D) | None`, plus `out_dim` (0 means "no visual branch").
- Fusion: `forward(geo_tokens, vis_tokens | None) -> geo_tokens`. **Must return geometry unchanged when `vis_tokens is None`** — the demo receives `.ply` uploads with no photograph.
- Decoder: `forward(tokens, centers, global_feat, target=None, partial=None) -> {"coarse": (B,Mc,3), "fine": (B,Mf,3)}`, optionally `"noise_loss"` for diffusion.

Dimensions (`geo_dim`, `vis_dim`, `in_dim`) are **injected by the builder**, not
read from config, so a config cannot declare a fusion whose `vis_dim` disagrees
with its image encoder.

Registered component names:

- geometry: `pointr`, `pfnet`, `pointnet`
- image: `none`, `clip`, `simple_cnn`, `resnet50`
- fusion: `none`, `concat`, `cross_attention`, `gate`
- decoder: `transformer`, `folding`, `diffusion`
- dataset: `toy_shapes`, `shapenet55`, `pcn`, `breaking_bad`, `artifact_mesh`, `point_cloud_dir`
- fragmenter: `plane_cut`, `voronoi`, `crop_sphere`, `viewpoint`, `random_drop`, `composite`
- detector / recognizer: `mser`, `craft`, `sam` / `trocr`, `tesseract`, `echo`

## Conventions

- **Import policy.** Core (`config`, `data`, `models`, `metrics`, `engine`)
  depends only on **torch + numpy + pyyaml + scipy**. Everything else —
  trimesh, open3d, transformers, cv2, gradio, wandb — is imported *lazily,
  inside the function that needs it*, with an error message naming the `pip
  install`. Do not add a top-level import of an optional dependency; it breaks
  the offline test suite.
- **Shapes.** Point clouds are `(B, N, 3)`, channels-last throughout. Images are
  `(B, V, 3, H, W)` with `V` = number of views.
- **No custom CUDA kernels.** Everything is pure PyTorch and runs on CPU. See
  the departures section.
- **Tests must run offline.** No downloads, no GPU, no network. Use
  `simple_cnn` in place of CLIP and `echo` in place of TrOCR.
- **Config inheritance.** Child configs use `_base_:` and override only what the
  experiment changes. Changing a component's `name` **replaces the whole block**
  rather than deep-merging (`mosaic/config.py::merge_dicts`) — otherwise the old
  component's kwargs leak into the new one.
- Every entry point writes `config.resolved.yaml`. **That** file is the record
  of what ran, not the one passed on the command line.

## Traps that have already been hit

These are load-bearing. Each has a test that fails if it regresses.

1. **`torch.cdist` has an fp32 noise floor.** Above ~25 points it uses a matmul
   expansion that cancels catastrophically on coincident points: two *identical*
   unit-sphere clouds give CD-L1 ≈ 8e-5, about 1% of a published ShapeNet CD-L1
   (~8e-3) and the same order as the ablation differences we need to resolve.
   Evaluation therefore runs in fp64 (`Evaluator(double_precision=True)`);
   training stays fp32, where the noise is irrelevant beside gradient noise.
   Never compare point clouds by fp32 distance at a tight threshold.

2. **Linear beta schedules are calibrated for T=1000.** At our T=100 the
   unscaled schedule leaves ~37% of the signal at `x_T`, so training never sees
   pure noise while sampling always starts from it — permanently out of
   distribution, with nothing raising an error.
   `make_beta_schedule(..., rescale_for_steps=True)` fixes it; `cosine` is the
   default because it has no such problem.

3. **Cross-attention fusion is zero-initialised (`gamma = 0`).** At step 0 the
   fusion model is *numerically identical* to the geometry-only baseline, then
   opens the visual path as it becomes useful. Without this, a randomly
   initialised cross-attention injects noise and the fusion run trains *worse*
   than the baseline — which reads as "fusion doesn't help" but is really
   "fusion was initialised badly". Log `fusion.gate_values()` during training:
   gates near zero mean the model learned to ignore images, which is itself a
   reportable finding.

4. **Augmentation operates on the whole sample dict, not per-cloud.** `partial`
   and `complete` must receive the *same* rotation and scale. A per-cloud
   transform API makes the opposite easy to write and impossible to notice.

5. **Real partials are normalised with the complete cloud's centroid/scale.**
   Using the partial's own statistics leaks where the missing mass is.

6. **Renders come from the *partial* cloud, never the complete one.** Rendering
   the ground truth would be train/test leakage. The demo does the same.

7. **CD conventions differ by orders of magnitude.** CD-L1 (mean euclidean,
   averaged over directions; PCN/PoinTr) vs CD-L2 (mean squared, summed;
   PF-Net). Both are reported, and every metric key carries its convention
   (`cd_l1_x1000`). "CD = 8.4" alone is meaningless.

8. **`Evaluator` returns per-sample means; `n_samples` guards against silently
   evaluating an empty loader** (which `drop_last=True` on a small split will
   otherwise produce).

## Deliberate departures from the FYP plan

Each is documented in the module that implements it. Do not "fix" these back
without reading the rationale.

- **PoinTr is reimplemented, not ported** (`mosaic/models/geometry/pointr.py`).
  The official release needs three custom CUDA extensions that do not build on
  Windows and break on Colab image updates. Consequence: **the official
  pretrained checkpoint cannot be loaded into our module.** Reproducing their
  ShapeNet-55 number means training from scratch, and any gap is a
  *reproduction* gap, not evidence about our method. For a like-for-like
  comparison, run the official repo separately on Linux and report it as an
  external baseline.
- **No PyTorch3D** (`mosaic/data/render.py`). Replaced by a dependency-free
  orthographic point splatter. Revisit only if Phase 2 needs a differentiable
  rendering loss.
- **The diffusion decoder is a simplified conditional DDPM, not LION**
  (`mosaic/models/decoder/diffusion.py`). LION's hierarchical latent VAE needs
  far more data and compute than this project has. Say "our simplified
  conditional DDPM" in the thesis; do not claim a LION comparison.
- **Five fragmentation strategies, not just Voronoi**
  (`mosaic/data/fragmentation.py`). How an object is damaged is a confound worth
  measuring rather than assuming. `viewpoint` (Katz hidden-point removal) is what
  PCN-style benchmarks actually do and is *not* breakage; `random_drop` is a
  deliberately weak control.

## Writing style for this project

- Thesis/report text: IEEE conference style, precise, no overclaiming. Frame
  design choices as empirically motivated.
- Architecture questions: present options with tradeoffs, not a single answer.
- Negative results are results. "Diffusion trained less stably than the
  transformer decoder on our data" is a contribution; write it up rather than
  burying it.
- Never report a number without saying which metric convention, which split,
  and which checkpoint produced it.

## Adding a component

1. Write the class implementing the relevant contract above.
2. Decorate it: `@FUSIONS.register("my_fusion")`.
3. Export it from the sub-package `__init__.py` (registration happens on import).
4. Add a config under `configs/ablation/` that differs from the baseline on
   exactly one axis.
5. Add tests. `tests/test_shipped_configs.py` will pick the new config up
   automatically and assert it builds and back-propagates.
