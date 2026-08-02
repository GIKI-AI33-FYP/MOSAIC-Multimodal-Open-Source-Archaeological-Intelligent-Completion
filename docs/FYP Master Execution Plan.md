# FYP Master Execution Plan
## Intelligent Systems for Digital Reconstruction of Fragmented Archaeological Artifacts
### GIKI — Batch AI-33 | Bushrah · Ammar · Hamza · Taaha

---

## PART 1: STRATEGIC OVERVIEW

### What "A Grade + Resume Gem" Actually Looks Like

Your examiners want: rigorous empirical comparison, measurable results on standard metrics, clear contribution statement, and a polished thesis. Your resume wants: a live demo, a public GitHub, and a one-line result you can quote. These goals are not in conflict — the same work serves both.

**The Core Strategic Move:** Your SDP already frames the work as *empirical comparison rather than fixed-architecture research*. This is academically correct and gives you a natural ablation structure. Every experiment becomes a data point. Even a negative result ("diffusion decoder trained less stably than the transformer decoder on our dataset") is a contribution.

**Three non-negotiables for an A:**
1. Every design choice is justified by an experiment, not just by citation
2. All results are reproducible (code + checkpoints on GitHub)
3. Thesis tells a coherent story: gap → system → experiments → findings → implications

**Three non-negotiables for resume impact:**
1. A live Gradio demo on HuggingFace Spaces that anyone can try in a browser
2. A README with a before/after reconstruction GIF and a metric table
3. At least one arXiv preprint (even a 4-page workshop-style write-up)

---

## PART 2: RECOMMENDED SYSTEM ARCHITECTURE

### The Two-Branch Pipeline (Your North Star Design)

```
INPUTS
├── Partial Point Cloud (.ply / .pcd)
└── RGB Image(s) of Artifact Surface

BRANCH A — 3D Reconstruction
├── Geometry Encoder: PoinTr backbone (fine-tuned)
├── Image Encoder: CLIP ViT-B/32 (frozen → later fine-tuned)
├── Fusion Module: Cross-Attention (geometry queries ← visual keys/values)
└── Generative Decoder: Transformer (Phase 1) → Diffusion (Phase 2, compare)
    └── OUTPUT: Completed Point Cloud → Mesh

BRANCH B — Inscription Pipeline
├── Region Detector: CRAFT (baseline) vs SAM (compare)
├── Recognizer: TrOCR fine-tuned on epigraphic data
└── OUTPUT: Latin-script transliteration

INTEGRATION
└── Gradio App: Upload partial scan + image → get 3D completion + text
```

### Why These Specific Choices

| Component | Choice | Justification |
|-----------|--------|--------------|
| Geometry backbone | PoinTr (ICCV 2021) | SOTA on ShapeNet-55; public code; transformer-based so fusion is natural |
| Baseline geometry | PF-Net (CVPR 2020) | Lighter, faster; gives you a strong but weaker baseline to beat |
| Image encoder | CLIP ViT-B/32 | Pre-trained on 400M image-text pairs; strong zero-shot semantic features; HuggingFace API |
| Fusion | Cross-attention | Geometry queries attend to visual context; directly implements with `nn.MultiheadAttention` |
| Decoder Phase 1 | PoinTr's transformer decoder | Fast convergence; gives results quickly for FYP-I demo |
| Decoder Phase 2 | Simplified LION / Point-E style diffusion | Empirical comparison; diffusion quality vs training stability tradeoff |
| Text detection | CRAFT | Battle-tested; handles curved and irregular surfaces reasonably |
| Text recognition | TrOCR | Transformer-based; HuggingFace `microsoft/trocr-base-printed` starting checkpoint |

### Modular Design Principle (Critical)

Keep all components interchangeable via a config file:
```python
# config.yaml example
geometry_encoder: "pointr"      # options: pointr, pfnet, pointnet++
image_encoder: "clip_vit_b32"   # options: clip_vit_b32, resnet50, none
fusion: "cross_attention"        # options: cross_attention, concat, gate, none
decoder: "transformer"           # options: transformer, gan, diffusion
text_detector: "craft"           # options: craft, sam
text_recognizer: "trocr"         # options: trocr, tesseract
```

This gives you automatic ablation capability. Each row in your results table is one config switch.

---

## PART 3: DATASET STRATEGY

### Primary Datasets — Download Priority Order

**For 3D Reconstruction Training/Evaluation:**

| Dataset | What It Is | Where to Get | Priority |
|---------|-----------|-------------|----------|
| **PCN / ShapeNet-55** | Standard point cloud completion benchmark | [Kaggle: shapenet55-dataset] | ★★★★★ Get first |
| **Breaking Bad (NeurIPS 2022)** | Fragment reassembly of everyday + archaeological objects | breaking-bad-dataset.github.io | ★★★★★ Most relevant |
| **Smithsonian Open Access** | 3D scans of real museum artifacts | si.edu/openaccess | ★★★★☆ Real-world test |
| **Sketchfab Cultural Heritage** | Community 3D scans (free tier) | sketchfab.com/tags/archaeology | ★★★★☆ |
| **Stanford 3D Scanning Repository** | High-quality reference meshes | graphics.stanford.edu/data/3Dscanrep | ★★★☆☆ |

**For Inscription Transliteration:**

| Dataset | What It Is | Where to Get |
|---------|-----------|-------------|
| **Epigraphic Database Heidelberg (EDH)** | 80,000+ Latin inscriptions with images | edh.ub.uni-heidelberg.de |
| **Ancient Inscriptions (Roboflow)** | Annotated inscription images | roboflow.com/search |
| **EFES project exports** | Epigraphic Font Encoding data | Available via their API |
| **Wikimedia Commons** | Freely licensed artifact photos | commons.wikimedia.org |

### The Synthetic Fragmentation Strategy (Your Data Generation Pipeline)

Since paired partial/complete artifact data is scarce, you generate it:

```python
# High-level pipeline — implement in Week 5
def generate_fragment_pairs(complete_mesh):
    """
    Input: Complete 3D mesh (from Smithsonian/Sketchfab)
    Output: [(partial_fragment, complete_original), ...]
    """
    # Step 1: Voronoi-based fracture (use Blender Python API or trimesh)
    fracture_planes = generate_voronoi_cuts(complete_mesh, n_cuts=random.randint(2,6))
    
    # Step 2: Select random subset of fragments (keep 40–70%)
    partial = keep_random_fragments(fracture_planes, keep_ratio=(0.4, 0.7))
    
    # Step 3: Convert to point cloud + render 2D views
    partial_pcd = mesh_to_pointcloud(partial, n_points=2048)
    images = render_multiview(partial, elevations=[0,30,60], azimuths=[0,90,180,270])
    
    return partial_pcd, images, complete_mesh
```

This is called *self-supervised learning* — you are generating your own supervision signal. This is academically solid and should be described as such in your thesis. Mention it in your methodology as "synthetic fragmentation for self-supervised training."

### Dataset Size Targets

| Split | Artifact Count | Fragment Pairs per Artifact |
|-------|---------------|----------------------------|
| Train | 2,000–5,000 meshes | 5–10 pairs each |
| Validation | 500 meshes | 3 pairs each |
| Test | 200 meshes | 3 pairs each (fixed, never augmented) |

---

## PART 4: FYP-I EXECUTION PLAN (Semester 1)

### Weeks 1–3: Foundation

**Setup (All Members, Week 1)**
- [ ] Create GitHub organisation: `GIKI-AI33-FYP` with repo `artifact-reconstruction`
- [ ] Set up environment (conda env, requirements.txt — commit from day one)
- [ ] Set up compute: Kaggle (30 GPU hrs/week free), Google Colab Pro (paid shared account), request university GPU access
- [ ] Set up shared experiment log (Google Sheets: columns = date, experiment, config, CD, EMD, notes)
- [ ] Set up shared writing doc (Overleaf LaTeX — thesis template ready from day one)

**Literature Divide (Weeks 1–3)**

| Member | Papers to Deep-Read & Summarize |
|--------|-------------------------------|
| Ammar | PoinTr, PF-Net, PointNet++ |
| Hamza | LION, DiT-3D, DDPM (Ho et al.) |
| Bushrah | CLIP, Attention Is All You Need, cross-modal fusion survey |
| Taaha | CRAFT, TrOCR, SAM, Tesseract |

Output: Each person writes a 1-page summary per paper in the shared Overleaf doc. This directly becomes your Related Work chapter.

### Weeks 4–6: Dataset Pipeline

**Deliverables:**
- [ ] Download and explore ShapeNet-55 and Breaking Bad datasets (Ammar)
- [ ] Collect 500–1000 artifact meshes from Smithsonian + Sketchfab (Taaha)
- [ ] Implement and test synthetic fragmentation script (Hamza)
- [ ] Implement PyTorch Dataset classes for both 2D and 3D inputs (Bushrah)
- [ ] Write data visualization notebook — show examples of partial/complete pairs

**Key milestone:** By end of Week 6, you should be able to load a batch of (partial_point_cloud, rgb_image, complete_point_cloud) in one line of code.

### Weeks 7–10: Baseline Models

**Goal:** Reproduce PoinTr on ShapeNet-55, then run it on your data.

**Week 7–8 (Ammar):**
```bash
# Clone PoinTr and run their pretrained checkpoint on ShapeNet-55
git clone https://github.com/yuxumin/PoinTr
# Run inference — verify you get ~CD 1.09 on ShapeNet-55 (matches their paper)
```

**Week 8–9 (Ammar + Hamza):**
- Fine-tune PoinTr on your archaeological data (Breaking Bad + Smithsonian fragments)
- Run PF-Net as comparison baseline
- Record: CD and EMD for each config

**Week 9–10 (all):**
- Your first results table should look like this:

| Model | Dataset | CD ↓ | EMD ↓ | Notes |
|-------|---------|------|-------|-------|
| PF-Net | ShapeNet-55 | X | X | Baseline |
| PoinTr | ShapeNet-55 | X | X | Primary backbone |
| PoinTr | Archaeological (zero-shot) | X | X | Domain gap measurement |
| PoinTr-FT | Archaeological (fine-tuned) | X | X | After fine-tuning |

Even if fine-tuning only improves CD by 5%, that's a real finding. Document it.

### Weeks 11–13: Image Branch Proof of Concept

**Bushrah leads:**
- [ ] Extract CLIP ViT-B/32 features from rendered 2D views of partial artifacts
- [ ] Concatenate (naively) to PoinTr's encoder output
- [ ] Train and record metrics vs geometry-only

**Key question to answer:** Does adding image features improve CD/EMD on your dataset? Yes or no — both are valid results.

### Weeks 14–16: Inscription Baseline + Mid-Review

**Taaha leads inscription:**
- [ ] Run CRAFT on 50 artifact images with visible text (collect from EDH/Wikimedia)
- [ ] Run TrOCR zero-shot on detected regions
- [ ] Report CER/WER — even 60–70% CER on a hard domain is a starting point

**Mid-Review Prep (All, Week 15–16):**
- Prepare 15-slide presentation
- Show: problem, approach, data pipeline working, baseline numbers
- Demo: loading a partial point cloud and showing the PoinTr completion
- Do NOT promise more than you have — show real results

**FYP-I Report (Week 17–18):**
Sections to write in Overleaf:
1. Abstract (half page)
2. Introduction (1.5 pages)
3. Related Work (2 pages — drawn from your literature summaries)
4. System Architecture Overview (1 page)
5. Datasets and Preprocessing (1.5 pages)
6. Preliminary Results (1 page — your baseline tables)
7. Plan for FYP-II (half page)

---

## PART 5: FYP-II EXECUTION PLAN (Semester 2)

### Weeks 1–4: Full Cross-Attention Fusion

**Bushrah leads implementation:**

```python
# Cross-attention fusion module — implement this
class CrossModalFusion(nn.Module):
    def __init__(self, geo_dim=384, vis_dim=512, num_heads=8):
        super().__init__()
        # Project visual features to geometry dimension space
        self.vis_proj = nn.Linear(vis_dim, geo_dim)
        # Cross-attention: geometry queries attend to visual context
        self.cross_attn = nn.MultiheadAttention(geo_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(geo_dim)
    
    def forward(self, geo_features, vis_features):
        vis_projected = self.vis_proj(vis_features).unsqueeze(1)
        attended, _ = self.cross_attn(geo_features, vis_projected, vis_projected)
        return self.norm(geo_features + attended)  # residual connection
```

**Ablation experiment set (run all four, report all four):**

| Config | Geo Encoder | Image Encoder | Fusion | Expected Role |
|--------|-------------|---------------|--------|---------------|
| A | PoinTr | None | None | Geometry-only baseline |
| B | None | CLIP | None | Image-only baseline |
| C | PoinTr | CLIP | Concat | Simple fusion |
| D | PoinTr | CLIP | Cross-attn | Your proposed method |

### Weeks 5–8: Generative Decoder Comparison

**Hamza leads:**

Start with the simplest possible diffusion setup:
- Use `Point-E` (OpenAI, HuggingFace) as your diffusion baseline — it has a usable API
- Or adapt LION's publicly released code for conditioning on your fused embeddings
- Compare training stability, convergence speed, and output quality vs transformer decoder

**What to report:**
- Training curves (loss vs epoch for each decoder type)
- Final CD/EMD metrics
- Qualitative comparison images (5–10 example reconstructions per decoder)
- Your conclusion: "We found [X] decoder performed better on this domain because..."

This decoder comparison IS a contribution, regardless of which wins.

### Weeks 9–11: Inscription Pipeline Completion

**Taaha leads, with full focus this stretch:**

- [ ] Collect 500+ labeled inscription crops (image → Latin text pairs) from EDH and manually if needed
- [ ] Fine-tune TrOCR on this dataset (3–5 epochs; HuggingFace Trainer API)
- [ ] Evaluate CER/WER on held-out 20% test split
- [ ] Build end-to-end pipeline: image → CRAFT detection → crop → TrOCR → output text
- [ ] Compare CRAFT vs SAM for detection quality

**If labeled inscription data is genuinely too scarce:** pivot to demonstrating the pipeline as a *proof of concept* on clean printed ancient-looking text, clearly label it as such in the thesis, and state dataset collection as future work. Examiners appreciate honesty over overclaiming.

### Weeks 12–14: Integration + Demo Build

**Taaha leads demo; Bushrah leads integration:**

```python
# Gradio app structure (app.py)
import gradio as gr

def reconstruct_artifact(partial_pcd_file, rgb_image):
    # Load inputs
    pcd = load_point_cloud(partial_pcd_file)
    image = load_image(rgb_image)
    
    # Run reconstruction
    complete_pcd = reconstruction_model(pcd, image)
    
    # Run inscription if image provided
    inscription_text = ""
    if rgb_image is not None:
        inscription_text = inscription_pipeline(rgb_image)
    
    # Visualize
    fig = visualize_point_cloud(complete_pcd)
    
    return fig, inscription_text

demo = gr.Interface(
    fn=reconstruct_artifact,
    inputs=[
        gr.File(label="Partial Point Cloud (.ply)"),
        gr.Image(label="Artifact Image (optional)", optional=True)
    ],
    outputs=[
        gr.Plot(label="3D Reconstruction"),
        gr.Textbox(label="Inscription Transliteration")
    ],
    examples=[...],  # Provide 3–5 examples
    title="Archaeological Artifact Reconstruction"
)
demo.launch()
```

Deploy to HuggingFace Spaces — this is one command after you have the app working.

### Weeks 15–16: Thesis Writing Sprint

**Thesis Chapter Assignments:**

| Chapter | Lead Author | Target Length |
|---------|------------|--------------|
| Abstract | Bushrah | 250 words |
| 1. Introduction | Bushrah | 4–5 pages |
| 2. Related Work | All (compiled from FYP-I summaries) | 6–8 pages |
| 3. Methodology | Ammar (3D), Bushrah (fusion), Hamza (decoder), Taaha (inscription) | 10–12 pages |
| 4. Experiments & Results | All | 8–10 pages |
| 5. Discussion & Limitations | Bushrah | 3–4 pages |
| 6. Conclusion & Future Work | All | 2–3 pages |
| References | Taaha | Auto-generated via BibTeX |
| Appendices | Hamza | Code excerpts, extra figures |

**Figures to create (assign early):**
- System architecture diagram (full pipeline — make it publication-quality)
- Ablation results table and bar chart
- Qualitative comparison grid (input partial → your model → ground truth, side by side)
- Training curves for decoder comparison
- Inscription pipeline figure (image → detected regions → recognized text)

### Weeks 17–18: Defense Preparation

**Final Presentation Structure (25–30 slides):**
1. Problem hook (why this matters — show a real fragmented artifact photo)
2. Gap in existing work (cite 2–3 specific papers and what they miss)
3. Your system overview (architecture diagram)
4. Key contribution 1: multimodal fusion (before/after, metric improvement)
5. Key contribution 2: empirical decoder comparison (which won and why)
6. Key contribution 3: inscription pipeline (demo)
7. Results table (vs all baselines)
8. Live demo (or recorded video backup)
9. Limitations and future work
10. Conclusion

**Prepare for these evaluator questions:**
- "Why cross-attention instead of just concatenation?" → You tested both (have metrics ready)
- "What is your train/test split? Any data leakage risk?" → Answer specifically
- "How does your dataset compare to real excavation conditions?" → Acknowledge domain gap honestly
- "Why not use [some other model]?" → Your empirical comparison is the answer
- "What would it take to deploy this in a real museum?" → Thoughtful future-work answer

---

## PART 6: TEAM STRUCTURE AND RESPONSIBILITIES

| Member | Primary Role | FYP-I Focus | FYP-II Focus |
|--------|-------------|-------------|-------------|
| **Bushrah Zulfiqar** | System Architect / Fusion Lead | Image branch + CLIP integration | Cross-attention fusion, integration, thesis writing lead |
| **Ammar Riaz** | 3D Geometry Lead | PoinTr baseline, dataset pipeline | Fine-tuned geometry encoder, 3D evaluation |
| **Hamza Elahi** | Generative Decoder Lead | Synthetic fragmentation, preliminary decoder | GAN vs diffusion comparison, training infrastructure |
| **Taaha Shabbir** | Inscription + Demo Lead | CRAFT + TrOCR baseline | Fine-tuned inscription pipeline, Gradio demo, deployment |

**Shared responsibilities (rotate):** Weekly meeting notes, experiment log updates, GitHub commits, supervisor correspondence.

---

## PART 7: EVALUATION STRATEGY

### Quantitative Metrics to Report

**For 3D Reconstruction:**

| Metric | Formula Intuition | Library |
|--------|------------------|---------|
| Chamfer Distance (CD) | Average nearest-neighbor distance between predicted and GT point clouds | PyTorch3D: `chamfer_distance()` |
| Earth Mover's Distance (EMD) | Cost to transform predicted distribution into GT distribution | `pot` library or custom implementation |
| F-Score@1% | Precision-recall at 1% threshold — balances completeness and accuracy | Custom implementation |

**For Inscription:**

| Metric | What It Measures |
|--------|-----------------|
| Character Error Rate (CER) | % of characters incorrectly predicted |
| Word Error Rate (WER) | % of words incorrectly predicted |

### Your Results Tables (Target Structure)

**Table 1: Ablation on Reconstruction (Main Result)**

| Config | Fusion | Decoder | CD ↓ | EMD ↓ | F-Score ↑ |
|--------|--------|---------|------|-------|----------|
| Geometry-only (PoinTr) | None | Transformer | — | — | — |
| Geometry-only (PF-Net) | None | Transformer | — | — | — |
| Geometry + CLIP (concat) | Concat | Transformer | — | — | — |
| **Geometry + CLIP (cross-attn)** | **Cross-attn** | **Transformer** | **—** | **—** | **—** |
| Geometry + CLIP (cross-attn) | Cross-attn | Diffusion | — | — | — |

**Table 2: Inscription Results**

| Method | CER ↓ | WER ↓ | Notes |
|--------|-------|-------|-------|
| Tesseract (baseline) | — | — | Zero-shot |
| CRAFT + TrOCR (zero-shot) | — | — | Zero-shot |
| CRAFT + TrOCR (fine-tuned) | — | — | Your result |
| SAM + TrOCR (fine-tuned) | — | — | Alternative detector |

### Qualitative Expert Evaluation
Reach through your supervisor's network to get even one archaeologist or historian to evaluate 10–15 reconstructions. Prepare a simple form:
> "For each pair, which reconstruction appears more historically plausible — A (ground truth) or B (our system)?"
Even 60–70% preference for your system over a naive baseline is publishable and very impressive to examiners.

---

## PART 8: RESUME AND PORTFOLIO MAXIMIZATION

### GitHub Repository Structure
```
artifact-reconstruction/
├── README.md                    ← One GIF + metric table + demo link
├── requirements.txt
├── environment.yml
├── configs/
│   ├── pointr_baseline.yaml
│   ├── multimodal_fusion.yaml
│   └── inscription_pipeline.yaml
├── data/
│   ├── preprocessing/
│   │   ├── fragment_generator.py
│   │   └── multiview_renderer.py
│   └── datasets/
│       ├── shapenet_dataset.py
│       └── artifact_dataset.py
├── models/
│   ├── geometry/
│   │   └── pointr_adapted.py
│   ├── image/
│   │   └── clip_encoder.py
│   ├── fusion/
│   │   └── cross_attention.py
│   ├── decoder/
│   │   ├── transformer_decoder.py
│   │   └── diffusion_decoder.py
│   └── inscription/
│       ├── craft_detector.py
│       └── trocr_recognizer.py
├── experiments/
│   ├── train.py
│   ├── evaluate.py
│   └── ablation_runner.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_results.ipynb
│   └── 03_ablation_analysis.ipynb
├── demo/
│   └── app.py                   ← Gradio app
├── checkpoints/                 ← (Git LFS or HuggingFace Hub)
└── docs/
    └── architecture.png
```

**README must have:**
- Before/after GIF (partial point cloud → completed artifact, rotating)
- Metric table (your model vs baselines)
- One-command install + inference
- Live demo badge linking to HuggingFace Spaces
- Citation block (BibTeX)

### HuggingFace Deployment
```bash
# Deploy in one command after your app.py is ready
pip install huggingface_hub
huggingface-cli login
# Create a Space at huggingface.co/spaces/[your-org]/artifact-reconstruction
```
Your model weights go on HuggingFace Hub (free, unlimited for public models). Your Gradio app loads them at startup. Anyone in the world can now run your demo.

### ArXiv Preprint (Target: End of FYP-II)
Minimum viable paper: 6 pages, two-column IEEE format.
- Abstract (250 words)
- Introduction (1 page)
- Method (1.5 pages)
- Experiments (2 pages — your two results tables + qualitative figures)
- Conclusion (0.5 page)
- References

Target venues for future submission: **CVPR Cultural Heritage Workshop**, **IEEE Access**, **Heritage Science Journal** (interdisciplinary), or **ICCV Workshops**.

### LinkedIn / Resume One-Liner
> "Built a multimodal deep learning pipeline (PoinTr + CLIP cross-attention) for 3D digital reconstruction of fragmented archaeological artifacts, achieving [X]% CD improvement over geometry-only baseline. Developed an end-to-end inscription transliteration module (CRAFT + TrOCR). Open-source demo deployed on HuggingFace Spaces. [github link]"

Replace X once you have numbers — even a 3–5% improvement over a strong baseline is worth stating.

---

## PART 9: RISK REGISTER

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| Real artifact data is too scarce | High | High | Synthetic fragmentation pipeline — this is your primary training strategy anyway |
| Diffusion training unstable / doesn't converge | Medium | Medium | Fall back to transformer decoder; report instability as a finding; diffusion comparison becomes "preliminary investigation" |
| GPU compute insufficient for full training | Medium | High | Use Kaggle (free 30 hrs/week) + Google Colab + HuggingFace free GPUs; train PoinTr-small variants; reduce point cloud density to 1024 pts |
| Inscription dataset too small for fine-tuning | High | Medium | Use standard printed text datasets as pre-fine-tuning step; test on limited inscription data as "pilot evaluation"; be honest in limitations |
| One team member falls behind | Medium | Medium | Modular design: each component can be developed independently; redistribution via weekly syncs |
| Results don't clearly improve over baselines | Medium | Medium | Your contribution is the empirical comparison + domain adaptation study, not just the final metric. Frame it correctly in the thesis. |
| Supervisor requests architectural changes mid-project | Low | Medium | Your SDP already says "architecture decided empirically during development" — use this to justify any pivot |

---

## PART 10: KEY RESOURCES AND LINKS

### Code Repositories to Clone Immediately
- PoinTr: `github.com/yuxumin/PoinTr`
- PF-Net: `github.com/zztianzz/PF-Net-Point-Fractal-Network`
- CRAFT: `github.com/clovaai/CRAFT-pytorch`
- TrOCR: `huggingface.co/microsoft/trocr-base-printed`
- CLIP: `pip install openai-clip` or `huggingface.co/openai/clip-vit-base-patch32`
- Point-E (OpenAI diffusion): `github.com/openai/point-e`

### Datasets to Download (Priority Order)
- Breaking Bad: `breaking-bad-dataset.github.io`
- Smithsonian 3D: `3d.si.edu` (free, Creative Commons)
- ShapeNet-55: Search Kaggle for "shapenet55"
- EDH inscriptions: `edh.ub.uni-heidelberg.de`

### Compute Options
- **Kaggle Notebooks**: 30 GPU hrs/week, free, T4/P100
- **Google Colab Pro**: ~$10/month, A100 access, recommended for long training runs
- **HuggingFace Zero-GPU Spaces**: Free inference for demo
- **University GPU Lab**: Request formal GPU allocation from FYP supervisor — document this in your SDP as "compute resource confirmed"

### Writing Tools
- **Overleaf**: LaTeX online editor, share with all team members
- **IEEE Conference Template**: `overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn`
- **draw.io / Excalidraw**: Architecture diagram creation
- **matplotlib / plotly / Open3D**: Visualization for thesis figures
- **Weights & Biases (wandb)**: Free experiment tracking — log all your runs from day one

---

## PART 11: WEEKLY OPERATING RHYTHM

### Every Week
- **Monday (30 min)**: Each member plans their 3 key tasks for the week
- **Wednesday (15 min async)**: Slack/WhatsApp update — what's in progress, what's blocked
- **Friday (1 hour)**: Team sync — demo what you built, discuss blockers, update experiment log
- **Weekend**: Write up results in Overleaf (even failed experiments — note what you tried and why it didn't work; this goes into thesis as ablations or limitations)

### Every 2 Weeks
- Push all code to GitHub (no "I'll clean it up first" — push it)
- Email supervisor with: what you completed, what's next, any blockers you need help with
- Update the experiment log spreadsheet

### Every Month
- Review timeline against this plan
- Identify any slipping tasks and redistribute
- Take one example reconstruction and make it look really good — this becomes your demo example

---

## SUMMARY CHECKLIST

### FYP-I Exit Criteria (What You Must Have by End of Semester 1)
- [ ] GitHub repo set up with initial structure and data pipeline code
- [ ] PoinTr baseline results on ShapeNet-55 (reproducing paper numbers)
- [ ] PoinTr fine-tuned on archaeological/Breaking Bad data — CD/EMD recorded
- [ ] CLIP image features integrated (even naively) — comparison with geometry-only
- [ ] CRAFT + TrOCR zero-shot test on 20–50 inscription images — CER noted
- [ ] FYP-I report submitted with all above results
- [ ] 15-slide mid-review presentation delivered

### FYP-II Exit Criteria (What You Must Have by End of Semester 2)
- [ ] Full cross-attention fusion ablation table (4 configurations)
- [ ] Decoder comparison (transformer vs diffusion) with metrics
- [ ] Fine-tuned inscription pipeline with CER/WER on test set
- [ ] End-to-end Gradio demo deployed on HuggingFace Spaces
- [ ] GitHub repo with README, GIF, metrics, and install instructions
- [ ] Full thesis submitted
- [ ] Final defense delivered with live demo

### Bonus (Separates Good from Outstanding)
- [ ] ArXiv preprint submitted
- [ ] Qualitative expert evaluation (even from one domain-adjacent academic)
- [ ] Point cloud turntable video renders for all qualitative examples
- [ ] HuggingFace model card published with model weights

---

*Last updated: June 2026 | For GIKI Batch AI-33 FYP*
