#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../graph_classification"
PY=${PY:-python}
mkdir -p "${SCOPE_DATA_ROOT:-./data}"

M="--dataset ogbg-molhiv --num_exp 5 --epochs 100 --batch_size 256 --hidden 300 --rwse_k 16"
$PY -u graph_ogb.py $M
$PY -u graph_ogb.py $M --fp_only
$PY -u graph_ogb.py $M --input_concat
$PY -u graph_ogb.py $M --scope --scope_rank 64 --graph_cond
$PY -u graph_ogb.py $M --scope --scope_rank 64
$PY -u graph_ogb.py --dataset ogbg-molhiv --num_exp 10 --epochs 50 --gin

for DS in PROTEINS DD IMDBBINARY REDDITBINARY NCI1; do
  case $DS in DD|REDDITBINARY) BS=64;; *) BS=128;; esac
  case $DS in NCI1) POOL="--student_pool sum";; *) POOL="";; esac
  T="--dataset $DS --hidden 128 --s_layers 3 --epochs 100 --batch_size $BS"
  $PY -u graph_tu.py $T --rwse_k 8
  $PY -u graph_tu.py $T --rwse_k 16 --fp_only
  $PY -u graph_tu.py $T --rwse_k 8 --input_concat
  $PY -u graph_tu.py $T --rwse_k 16 --scope --graph_cond --scope_rank 64
  $PY -u graph_tu.py $T --rwse_k 8 --scope --scope_rank 64 $POOL
  $PY -u graph_tu.py --dataset $DS --hidden 128 --gin_epochs 300 --rwse_k 8 --batch_size $BS --gin
done
