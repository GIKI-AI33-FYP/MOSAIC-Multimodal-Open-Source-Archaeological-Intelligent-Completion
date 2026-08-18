#!/usr/bin/env bash
# The ONE command to run later, on a Colab GPU runtime, to get real
# train+eval results for the geometry model. Everything up to this point
# (vendoring, adapter, data pipeline, train/eval scripts) was built and
# CPU-verified without GPU access; this script is what actually produces
# numbers, because that requires CUDA this dev machine doesn't have.
#
# Usage (from the repo root, on Colab or any CUDA machine):
#   bash experiments/run_colab_pipeline.sh
#
# Optional: point MESH_DIR at a folder of real .obj/.ply meshes (e.g. a
# few ShapeNet-55 or Breaking Bad samples) to fragment those instead of
# the built-in procedural primitives:
#   MESH_DIR=/path/to/meshes bash experiments/run_colab_pipeline.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATA_DIR="${DATA_DIR:-data/datasets/fragments}"
CKPT_DIR="models/geometry/PoinTr/ckpts"
BEFORE_CKPT="$CKPT_DIR/PoinTr_ShapeNet55.pth"
AFTER_CKPT="experiments/checkpoints/pointr_finetuned.pth"

echo "############################################"
echo "# 1/4  environment bootstrap + sanity check #"
echo "############################################"
bash models/geometry/colab_bootstrap.sh

echo "############################################"
echo "# 2/4  fragment generation                  #"
echo "############################################"
if [ -n "${MESH_DIR:-}" ]; then
    python data/preprocessing/fragment_generator.py --mesh_dir "$MESH_DIR" --out_dir "$DATA_DIR" --samples_per_mesh 20
else
    echo "MESH_DIR not set -- using built-in procedural shapes (sphere/box/cylinder/torus/capsule)."
    echo "For a real result, set MESH_DIR to a folder of ShapeNet-55 / Breaking Bad meshes instead."
    python data/preprocessing/fragment_generator.py --procedural --out_dir "$DATA_DIR" --samples_per_mesh 40
fi

echo "############################################"
echo "# 3/4  fine-tuning                           #"
echo "############################################"
python experiments/train.py \
    --config configs/pointr_baseline.yaml \
    --data_dir "$DATA_DIR" \
    --pretrained_ckpt "$BEFORE_CKPT" \
    --device cuda \
    --checkpoint_out "$AFTER_CKPT"

echo "############################################"
echo "# 4/4  before vs after evaluation            #"
echo "############################################"
python experiments/evaluate.py \
    --config configs/pointr_baseline.yaml \
    --data_dir "$DATA_DIR" \
    --before_ckpt "$BEFORE_CKPT" \
    --after_ckpt "$AFTER_CKPT" \
    --device cuda

echo ""
echo "Done. Fine-tuned checkpoint: $AFTER_CKPT"
