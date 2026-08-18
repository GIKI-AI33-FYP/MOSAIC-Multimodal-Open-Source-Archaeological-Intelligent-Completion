#!/usr/bin/env bash
# Run this ON a CUDA GPU machine (Colab T4, or any machine with nvcc +
# a CUDA-capable PyTorch install) -- NOT locally. It cannot succeed on a
# CPU-only machine: pointnet2_ops and chamfer_dist are compiled CUDA
# extensions with no CPU fallback (see models/geometry/pointr_adapted.py
# module docstring for why).
#
# Usage (from the repo root, after `git clone`/uploading this repo to Colab):
#   bash models/geometry/colab_bootstrap.sh
#
# What this does:
#   1. Installs the extra pip packages PoinTr needs that aren't in
#      environment.yml (easydict, timm, einops is already there).
#   2. Builds pointnet2_ops (external CUDA kernels PoinTr's encoder calls
#      directly -- FPS, ball-query grouping, three-NN interpolation).
#   3. Builds the vendored chamfer_dist CUDA extension (PoinTr's training
#      loss AND required just to `import` the model, see PoinTr.py).
#   4. Downloads the upstream ShapeNet-55 pretrained checkpoint
#      (CD=1.09e-3 in the paper) to models/geometry/PoinTr/ckpts/.
#   5. Runs experiments/sanity_check.py to confirm a single-sample
#      inference pass actually works end to end.
set -euo pipefail

if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "ERROR: torch.cuda.is_available() is False. This script must run on a CUDA GPU runtime." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
POINTR_DIR="$REPO_ROOT/models/geometry/PoinTr"

echo "== [1/5] extra pip deps PoinTr needs (not in environment.yml) =="
pip install --quiet easydict timm

echo "== [2/5] building pointnet2_ops (CUDA kernels for FPS / grouping / interpolation) =="
pip install --quiet "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"

echo "== [3/5] building vendored chamfer_dist extension =="
(cd "$POINTR_DIR/_pointr_extensions/chamfer_dist" && python setup.py install)

echo "== [4/5] downloading ShapeNet-55 pretrained checkpoint (PoinTr, CD=1.09e-3) =="
mkdir -p "$POINTR_DIR/ckpts"
CKPT_PATH="$POINTR_DIR/ckpts/PoinTr_ShapeNet55.pth"
if [ ! -f "$CKPT_PATH" ]; then
    # Google Drive file id from the upstream README's pretrained-models table.
    pip install --quiet gdown
    gdown "1WzERLlbSwzGOBybzkjBrApwyVMTG00CJ" -O "$CKPT_PATH"
else
    echo "checkpoint already present at $CKPT_PATH, skipping download"
fi

echo "== [5/5] running single-sample sanity check =="
python "$REPO_ROOT/experiments/sanity_check.py" --ckpt "$CKPT_PATH"

echo "Done. If sanity_check.py printed 'SANITY CHECK PASSED', the environment is confirmed working."
