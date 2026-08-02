# MOSAIC — Multimodal Open-Source Archaeological Intelligent Completion

Multimodal deep learning pipeline for the digital reconstruction of fragmented
archaeological artifacts. Fuses 3D point clouds with RGB imagery to complete
missing geometry, and transcribes surface inscriptions to Latin script.
PyTorch · PoinTr · CLIP · TrOCR · Gradio demo.

GIKI Final Year Project, Batch AI-33 — Bushrah Zulfiqar · Ammar Riaz · Hamza Elahi · Taaha Shabbir

> **Status: Phase 1 (FYP-I).** The full pipeline, ablation harness and test
> suite are implemented and runnable. No trained checkpoints or benchmark
> results yet — the results tables below are intentionally empty until real
> runs produce them.

---

## What it does

```text
INPUT                          MOSAIC                         OUTPUT
─────                          ──────                         ──────
partial point cloud ──▶ geometry encoder ──┐
                                            ├─▶ fusion ─▶ decoder ─▶ completed cloud
rendered / RGB views ──▶ image encoder ────┘

surface photograph  ──▶ text detector ─▶ recognizer ─────────▶ transliteration
```

Every stage is selected by name from a config, so each row of the ablation
table is a one-line config change rather than a code change.

| Axis | Options |
| --- | --- |
| Geometry encoder | `pointr` · `pfnet` · `pointnet` |
| Image encoder | `none` · `clip` · `resnet50` · `simple_cnn` |
| Fusion | `none` · `concat` · `cross_attention` · `gate` |
| Decoder | `transformer` · `folding` · `diffusion` |
| Fragmentation | `plane_cut` · `voronoi` · `crop_sphere` · `viewpoint` · `random_drop` · `composite` |
| Text detection | `mser` · `craft` · `sam` |
| Recognition | `trocr` · `tesseract` |

---

## Quick start

```bash
git clone https://github.com/GIKI-AI33-FYP/MOSAIC-Multimodal-Open-Source-Archaeological-Intelligent-Completion
cd MOSAIC-Multimodal-Open-Source-Archaeological-Intelligent-Completion

# Core only (enough to train, evaluate and run every ablation)
pip install torch numpy pyyaml scipy tqdm

# Or everything, including CLIP, TrOCR, mesh IO and the demo
pip install -r requirements.txt

# 30-second end-to-end check on procedurally generated shapes — no data needed
python experiments/train.py --config configs/smoke.yaml

# Tests (offline, CPU, no downloads)
python -m pytest tests/ -q
```

The core deliberately depends on very little. `trimesh`, `open3d`,
`transformers`, `opencv`, `gradio` and `wandb` are optional and imported lazily,
so a fresh clone always imports and the test suite always runs.

---

## Training

```bash
# Geometry-only baseline
python experiments/train.py --config configs/ablation/a_geometry_only.yaml

# Proposed method: CLIP patch tokens + gated cross-attention fusion
python experiments/train.py --config configs/ablation/d_fusion_cross_attention.yaml

# Override anything without touching a file
python experiments/train.py --config configs/base.yaml \
    --set model.fusion.name=concat trainer.epochs=50 output_dir=runs/quick

# Check shapes and parameter counts before booking GPU time
python experiments/train.py --config configs/base.yaml --dry-run
```

Each run writes to its output directory:

```text
runs/<name>/
├── config.resolved.yaml    ← what actually ran (inheritance + CLI overrides applied)
├── history.csv             ← per-epoch metrics, survives a crashed notebook
├── summary.json
├── train.log
└── checkpoints/{best,last}.pt
```

## Ablations

```bash
python experiments/ablation_runner.py --configs configs/ablation/*.yaml
python experiments/ablation_runner.py --config configs/base.yaml \
    --sweep model.fusion.name=none,concat,cross_attention,gate
```

Produces `results.md` (paste-ready), `results.csv` (plotting) and `results.json`
(everything, including per-category breakdowns). Reports are rewritten after
every run, so a sweep that dies at hour five keeps the results it already has.

## Data

| Dataset              | Config name       | Notes                                       |
| -------------------- | ----------------- | ------------------------------------------- |
| Toy shapes           | `toy_shapes`      | Procedural; for tests and smoke runs only   |
| ShapeNet-55          | `shapenet55`      | PoinTr layout; complete clouds, we fragment |
| PCN                  | `pcn`             | Real paired partial scans                   |
| Breaking Bad         | `breaking_bad`    | Real fracture geometry, archaeology subset  |
| Smithsonian / meshes | `artifact_mesh`   | Any directory of meshes                     |
| Baked clouds         | `point_cloud_dir` | Output of `prepare_data.py`                 |

Paired fragment/complete artifact data does not exist at training scale, so
MOSAIC synthesises its own supervision: take a complete artifact, damage it
under a controlled process, learn to undo the damage. Five damage processes are
implemented rather than one, because *how* an object breaks is a confound worth
measuring — see `mosaic/data/fragmentation.py`.

```bash
# Bake meshes into sampled point clouds (CPU only, one-off)
python experiments/prepare_data.py --input data/raw/smithsonian \
    --output data/processed/smithsonian --n-points 16384
```

## Inscriptions

```bash
python experiments/run_inscription.py --config configs/inscription.yaml \
    --images data/inscriptions/images --labels data/inscriptions/labels.csv
```

`labels.csv` needs `filename` and `text` columns. Scoring normalises EDH
editorial markup (`IMP(erator)` → `imperator`, `CAES[AR]` → `caesar`) so the
model is measured against the reading a human epigrapher would produce; this
moves CER by 10–20 points and must be stated alongside any reported number.

## Demo

```bash
python demo/app.py --checkpoint runs/<run>/checkpoints/best.pt \
    --config runs/<run>/config.resolved.yaml
```

Upload a partial scan and an optional photograph; get an interactive 3D
reconstruction, a transliteration, and a downloadable `.ply` mapped back to the
artifact's original coordinates.

---

## Results

Empty until real runs exist. Filling these in with numbers from
`configs/smoke.yaml` or an untrained model would be worse than leaving them
blank.

### Table 1 — Reconstruction ablation (dataset: TBD, split: test)

| Config | Geometry | Image | Fusion     | Decoder     | CD-L1 ×1000 ↓ | CD-L2 ×1000 ↓ | F@1% ↑ | Params (M) |
| ------ | -------- | ----- | ---------- | ----------- | ------------- | ------------- | ------ | ---------- |
| A      | PoinTr   | —     | —          | Transformer | —             | —             | —      | —          |
| B      | PF-Net   | —     | —          | Transformer | —             | —             | —      | —          |
| C      | PoinTr   | CLIP  | Concat     | Transformer | —             | —             | —      | —          |
| D      | PoinTr   | CLIP  | Cross-attn | Transformer | —             | —             | —      | —          |
| E      | PoinTr   | CLIP  | Gate       | Transformer | —             | —             | —      | —          |
| F      | PoinTr   | —     | —          | Folding     | —             | —             | —      | —          |
| G      | PoinTr   | —     | —          | Diffusion   | —             | —             | —      | —          |

### Table 2 — Inscription

| Method                   | CER ↓ | WER ↓ | Notes     |
| ------------------------ | ----- | ----- | --------- |
| Tesseract                | —     | —     | zero-shot |
| MSER + TrOCR             | —     | —     | zero-shot |
| CRAFT + TrOCR            | —     | —     | zero-shot |
| CRAFT + TrOCR fine-tuned | —     | —     |           |

CD-L1 is the mean euclidean nearest-neighbour distance averaged over both
directions (PCN/PoinTr convention); CD-L2 is the mean squared distance summed
over directions (PF-Net convention). They differ by orders of magnitude, so
every metric key carries its convention. Evaluation runs in fp64 — see
`CLAUDE.md` for why that is not cosmetic.

---

## Repository layout

```text
mosaic/
├── config.py            YAML + inheritance + dot-path overrides
├── registry.py          name → component, the basis of the ablation design
├── data/
│   ├── fragmentation.py five synthetic damage processes
│   ├── render.py        dependency-free multi-view point splatter
│   ├── transforms.py    sample-level augmentation (partial + complete together)
│   └── datasets/        toy, ShapeNet-55, PCN, Breaking Bad, mesh dirs
├── models/
│   ├── geometry/        PoinTr-style, PF-Net, PointNet encoders
│   ├── image/           CLIP, ResNet, small CNN
│   ├── fusion/          none, concat, cross-attention, gate
│   ├── decoder/         transformer+folding, folding, conditional DDPM
│   └── completion.py    assembles the four stages
├── inscription/         detectors, recognizers, end-to-end pipeline
├── metrics/             Chamfer, EMD (Sinkhorn + exact), F-Score, CER/WER
├── losses/              multi-term completion objective
└── engine/              trainer, evaluator, checkpointing
configs/                 base + smoke + one file per ablation
experiments/             train, evaluate, ablation_runner, prepare_data, run_inscription
demo/app.py              Gradio interface
tests/                   offline, CPU, no downloads
```

## Notes on scope

Reconstructions produced by this system are **hypotheses, not evidence**. The
intended workflow is expert-in-the-loop: a domain specialist reviews every
output before it informs any interpretation of an artifact.

Known limits of the current phase, stated so they are not mistaken for
oversights: our PoinTr is a reimplementation and cannot load the official
checkpoint; the diffusion decoder is a simplified conditional DDPM rather than
LION; and Breaking Bad fragments are supplied in their assembled poses, so
completion is measured given correctly-registered fragments — unregistered
sherd pose estimation is out of scope. See `CLAUDE.md` for the rationale behind
each.
