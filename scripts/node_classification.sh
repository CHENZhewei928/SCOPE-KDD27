#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../node_classification"
PY=${PY:-python}
DEVICE=${DEVICE:-0}
NE=${NE:-10}
OUT_DIR=${OUT_DIR:-outputs}
DATASETS="cora citeseer pubmed a-computer a-photo ogbn-arxiv ogbn-products"

# Teachers. s-tran and ind share the teacher trained on the observed graph.
for DS in $DATASETS; do
  for S in tran s-tran; do
    for k in $(seq 0 $((NE - 1))); do
      case $DS.$S.$k in
        pubmed.s-tran.3) E="--max_epoch 500 --patience 150";;
        ogbn-products.*.[012]) E="--max_epoch 40 --patience 10";;
        ogbn-products.*) E="--max_epoch 40 --patience 50";;
        *) E="--max_epoch 200 --patience 50";;
      esac
      $PY -u train_teacher.py --exp_setting $S --teacher SAGE --dataset $DS --num_exp 1 --seed $k $E \
          --device $DEVICE --save_results --output_path $OUT_DIR
    done
  done
done

# CPF learning rate / dropout chosen on validation for the comparison with published systems
# (dataset, setting, arm, lr, dropout; "-" keeps the yaml value; arms not listed use the yaml).
TUNED="
cora       tran scope 0.001 0.6
citeseer   tran scope 0.002 0.1
pubmed     tran scope 0.005 0.3
a-computer tran scope 0.001 0.3
citeseer   ind  scope 0.002 0.3
a-computer ind  scope 0.001 0.3
a-photo    ind  scope 0.001 0.6
cora       tran dw    0.001 0.6
citeseer   tran dw    0.002 0.1
pubmed     tran dw    0.002 0.3
a-computer tran dw    0.002 0.3
a-photo    tran dw    0.002 0.1
cora       ind  dw    0.01  0.3
citeseer   ind  dw    0.005 0.1
pubmed     ind  dw    0.005 0.3
a-photo    ind  dw    0.001 0.6
cora       tran dwin  0.002 0.1
pubmed     tran dwin  0.001 0.3
a-computer tran dwin  0.005 0.3
a-photo    tran dwin  0.002 0.1
cora       ind  dwin  0.005 0.6
citeseer   ind  dwin  0.01  0.6
pubmed     ind  dwin  0.002 0.3
a-computer ind  dwin  0.005 0.3
a-photo    ind  dwin  0.001 0.1
"
tune() {  # tune <dataset> <setting> <arm>
  awk -v k="$1 $2 $3" '$1" "$2" "$3 == k { if ($4 != "-") printf "--learning_rate %s ", $4; if ($5 != "-") printf "--dropout_ratio %s", $5 }' <<< "$TUNED"
}

for DS in $DATASETS; do
  case $DS in ogbn-arxiv) R=32; RL=32; DW=128;; ogbn-products) R=64; RL=64; DW=64;; *) R=8; RL=32; DW=64;; esac
  for S in tran s-tran ind; do
    case $DS.$S in cora.tran|citeseer.s-tran|pubmed.s-tran|a-computer.*) W=128;; a-photo.s-tran) W=32;; *) W=64;; esac
    A="--exp_setting $S --teacher SAGE --student MLP --dataset $DS --out_t_path $OUT_DIR --output_path $OUT_DIR --num_exp $NE --max_epoch 200 --patience 50 --device $DEVICE --lamb 1.0"
    if [ "$S" != ind ]; then
      echo "## $DS $S GLNN";       $PY -u train_student.py $A
      echo "## $DS $S Low-rank";   $PY -u train_student.py $A --low_rank --low_rank_r $R
      echo "## $DS $S SCOPE-diag"; $PY -u train_student.py $A --scope_diag --gen_hidden $W
    fi
    T=""; if [ "$S" = ind ]; then T=$(tune $DS ind scope); fi
    echo "## $DS $S SCOPE";        $PY -u train_student.py $A --scope --scope_rank $R $T
    if [ "$S" = tran ] && [ -n "$(tune $DS tran scope)" ]; then
      echo "## $DS $S SCOPE (tuned)"; $PY -u train_student.py $A --scope --scope_rank $R $(tune $DS tran scope)
    fi
    if [ "$S" != ind ]; then
      echo "## $DS $S +LapPE";     $PY -u train_student.py $A --scope --scope_rank $RL --z_encoding lappe
    fi
    if [ "$S" != s-tran ]; then
      echo "## $DS $S +DW";        $PY -u train_student.py $A --scope --scope_rank $R --z_encoding deepwalk --z_spec_dim $DW $(tune $DS $S dw)
      echo "## $DS $S +DW input";  $PY -u train_student.py $A --scope --scope_rank $R --concat_z2 deepwalk --z2_spec_dim $DW $(tune $DS $S dwin)
    fi
  done
done
