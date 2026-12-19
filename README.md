<h1 align="center">
  Learning Graph-Conditioned Predictors in Weight Space
</h1>

<p align="center">
  <a href="assets/scope_overview.png"><img src="assets/scope_overview.gif" width="860" alt="Animated overview of SCOPE. Fingerprints (local statistics, diffusion, positions) give the structural context z_v; a shared generator s maps it to coefficients s(z_v) for W_eff(v) = W0 + U diag(s(z_v)) V^T, and a graph-level variant uses one graph context per graph. Inset: the cached fingerprints of two nodes pass through the same s, which moves the shared base weight W0 to two different node-specific weights."></a>
</p>

SCOPE (Structure-COnditioned PrEdictor) adapts the weights of an MLP to the structural context of each node.
A structural fingerprint is computed once from the graph and cached. A shared generator maps it to
coefficients over a shared low-rank basis, which give a node-specific update of a shared weight. Prediction
runs no message passing.

## Getting Started

### Setup Environment

`prepare_env.sh` creates a conda environment named `scope` (Python 3.10, torch 2.6.0 and dgl 2.5.0 for CUDA 12.4).

```bash
bash prepare_env.sh
conda activate scope
```

### Preparing Datasets

The five CPF graphs come from the [CPF repository](https://github.com/BUPT-GAMMA/CPF/tree/master/data/npz).
The OGB and TU datasets download on first use (OGB asks to confirm the ogbn-products download).

```bash
mkdir -p node_classification/data
base=https://raw.githubusercontent.com/BUPT-GAMMA/CPF/master/data/npz
curl -fL -o node_classification/data/cora.npz $base/cora.npz
curl -fL -o node_classification/data/citeseer.npz $base/citeseer.npz
curl -fL -o node_classification/data/pubmed.npz $base/pubmed.npz
curl -fL -o node_classification/data/a-computer.npz $base/amazon_electronics_computers.npz
curl -fL -o node_classification/data/a-photo.npz $base/amazon_electronics_photo.npz
```

### Usage

Train a GraphSAGE teacher, then distill it into a SCOPE student. Per-dataset hyperparameters are read from
`tran.conf.yaml` and `ind.conf.yaml`.

```bash
cd node_classification
python train_teacher.py --dataset cora
python train_student.py --dataset cora --scope
```

Without `--scope`, the student is the plain MLP. `--z_encoding` selects the fingerprint (`degpr` by default)
and `--z_spec_dim` its dimension where applicable; `--concat_z2 deepwalk` also appends DeepWalk embeddings
(`--z2_spec_dim`) to the input. Both commands take `--num_exp 10` (seeds 0-9) and `--exp_setting`:

| `--exp_setting` | held-out nodes | fingerprint |
|---|---|---|
| `tran` (default) | none | full graph |
| `s-tran` | 20% of the test nodes, unseen by teacher and student | full graph |
| `ind` | as in `s-tran`, with the same teacher | observed graph; held-out nodes reach it through their observed edges (`degpr` or `deepwalk`) |

`s-tran` and `ind` share the teacher, so train it once with `--exp_setting s-tran`; both read `ind.conf.yaml`.
The student then reports accuracy on the observed and on the held-out test nodes.

### Experiments

```bash
bash scripts/node_classification.sh
bash scripts/graph_classification.sh
```

## Citation

```bibtex
@inproceedings{chen2027scope,
  title     = {Learning Graph-Conditioned Predictors in Weight Space},
  author    = {Chen, Zhewei and Zhu, Hao and Zehmakan, Ahad N.},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  isbn      = {979-8-4007-3134-1},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {San Jose, CA, USA},
  doi       = {10.1145/3862868.3871190}
}
```
