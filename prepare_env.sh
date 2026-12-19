#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME=scope
TORCH=2.6.0
DGL=2.5.0
CUDA=cu124

conda create -y -n "$ENV_NAME" python=3.10
set +u
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"
set -u

python -m pip install --upgrade pip
pip install "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$CUDA"
pip install "dgl==$DGL" -f "https://data.dgl.ai/wheels/torch-${TORCH%.*}/$CUDA/repo.html"
pip install -r requirements.txt
python -c "import torch, dgl; print('torch', torch.__version__, 'dgl', dgl.__version__)"
