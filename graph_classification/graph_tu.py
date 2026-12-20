"""SCOPE on TU benchmarks (10-fold cross-validation with nested model selection).

    python graph_tu.py --dataset PROTEINS --rwse_k 8 --scope --scope_rank 64
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from dgl.data import GINDataset, TUDataset
from dgl.dataloading import GraphDataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split

from graph_ogb import arm, graph_struct_fp, z_graph_spectral
from models import GIN, FPMLP, MLPStudent

DATA_ROOT = os.environ.get("SCOPE_DATA_ROOT", "./data")
N_RETRAIN = 3


def load_tu(name, k, z_mode):
    if name == "DD":
        raw = TUDataset(name)
        n_types = 1 + max(int(raw[i][0].ndata["node_labels"].max()) for i in range(len(raw)))
        graphs, labels = [], []
        for i in range(len(raw)):
            g, l = raw[i]
            g.ndata["attr"] = F.one_hot(g.ndata["node_labels"].view(-1).long(), n_types).float()
            graphs.append(g)
            labels.append(int(l))
        labels, n_classes, in_dim = np.array(labels), len(set(labels)), n_types
    else:
        ds = GINDataset(name, self_loop=False, degree_as_nlabel=name in ("IMDBBINARY", "REDDITBINARY"))
        graphs = [ds[i][0] for i in range(len(ds))]
        labels = np.array([int(ds[i][1]) for i in range(len(ds))])
        n_classes, in_dim = int(ds.gclasses), int(ds.dim_nfeats)
    cache = os.path.join(DATA_ROOT, f"tu_{name}_z_{z_mode}_k{k}.pt")
    if os.path.exists(cache):
        zs = torch.load(cache)
    else:
        fp = z_graph_spectral if z_mode == "graph" else graph_struct_fp
        zs = [fp(g, k) for g in graphs]
        os.makedirs(DATA_ROOT, exist_ok=True)
        torch.save(zs, cache)
    for g, z in zip(graphs, zs):
        g.ndata["structfp"] = z.float()
    return graphs, labels, n_classes, in_dim


def run_fold(graphs, labels, tr_idx, te_idx, args, a, n_classes, in_dim, device, fold):
    z_dim = graphs[int(tr_idx[0])].ndata["structfp"].shape[1]
    inner_tr, inner_val = train_test_split(tr_idx, test_size=0.1, random_state=10_000 + fold,
                                           stratify=labels[tr_idx])
    bs = args.batch_size

    if a == "fp_only":
        Z = torch.stack([g.ndata["structfp"][0].float() for g in graphs])
        L = torch.as_tensor(labels).long()

        def build(idx, shuffle):
            return torch.as_tensor(np.asarray(idx))

        def make():
            m = FPMLP(z_dim, args.hidden, args.dropout, n_classes).to(device)
            return m, torch.optim.Adam(m.parameters(), lr=args.lr), None

        def train(m, opt, idx):
            m.train()
            perm = idx[torch.randperm(len(idx))]
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                loss = F.cross_entropy(m(Z[b].to(device)), L[b].to(device))
                opt.zero_grad(); loss.backward(); opt.step()

        @torch.no_grad()
        def evaluate(m, idx):
            m.eval()
            correct = 0
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                correct += (m(Z[b].to(device)).argmax(1).cpu() == L[b]).sum().item()
            return correct / len(idx)
    else:
        def build(idx, shuffle):
            return GraphDataLoader([(graphs[i], int(labels[i])) for i in idx], batch_size=bs, shuffle=shuffle,
                                   drop_last=shuffle and a != "gin")

        def make():
            if a == "gin":
                pool = "sum" if args.dataset in ("PROTEINS", "NCI1", "DD") else "mean"
                m = GIN(in_dim, args.hidden, dropout=args.dropout, num_tasks=n_classes, pool=pool).to(device)
                opt = torch.optim.Adam(m.parameters(), lr=1e-2)
                return m, opt, torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)
            mode = "concat" if a == "input_concat" else "scope" if a.startswith("scope") else "plain"
            m = MLPStudent(args.hidden, args.s_layers, args.dropout, n_classes, z_dim, in_dim=in_dim, mode=mode,
                           rank=args.scope_rank, pool=args.student_pool).to(device)
            return m, torch.optim.Adam(m.parameters(), lr=args.lr), None

        def train(m, opt, loader):
            m.train()
            for bg, y in loader:
                bg, y = bg.to(device), y.to(device)
                loss = F.cross_entropy(m(bg, bg.ndata["structfp"]), y.view(-1))
                opt.zero_grad(); loss.backward(); opt.step()

        @torch.no_grad()
        def evaluate(m, loader):
            m.eval()
            correct = total = 0
            for bg, y in loader:
                bg, y = bg.to(device), y.to(device)
                correct += (m(bg, bg.ndata["structfp"]).argmax(1) == y.view(-1)).sum().item()
                total += y.numel()
            return correct / total

    epochs = args.gin_epochs if a == "gin" else args.epochs
    tr_l, val_l = build(inner_tr, True), build(inner_val, False)
    torch.manual_seed(20_000 + fold)
    m, opt, sched = make()
    best_val, best_ep = -1.0, 0
    for ep in range(epochs):
        train(m, opt, tr_l)
        if sched is not None:
            sched.step()
        val = evaluate(m, val_l)
        if val > best_val:
            best_val, best_ep = val, ep + 1

    full_l, te_l = build(tr_idx, True), build(te_idx, False)
    accs = []
    for r in range(N_RETRAIN):
        torch.manual_seed(30_000 + fold * N_RETRAIN + r)
        m, opt, sched = make()
        for _ in range(best_ep):
            train(m, opt, full_l)
            if sched is not None:
                sched.step()
        accs.append(evaluate(m, te_l))
    acc = float(np.mean(accs))
    print(f"fold {fold}: val {best_val:.4f} epoch {best_ep} test {acc:.4f}", flush=True)
    return acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--scope", action="store_true")
    p.add_argument("--scope_rank", type=int, default=64)
    p.add_argument("--graph_cond", action="store_true")
    p.add_argument("--fp_only", action="store_true")
    p.add_argument("--input_concat", action="store_true")
    p.add_argument("--gin", action="store_true")
    p.add_argument("--student_pool", choices=("mean", "sum"), default="mean")
    p.add_argument("--rwse_k", type=int, default=8)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--s_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--gin_epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=128)
    args = p.parse_args()
    a = arm(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_mode = "graph" if args.fp_only or args.graph_cond else "node"
    graphs, labels, n_classes, in_dim = load_tu(args.dataset, args.rwse_k, z_mode)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
    accs = np.array([run_fold(graphs, labels, tr, te, args, a, n_classes, in_dim, device, f)
                     for f, (tr, te) in enumerate(skf.split(np.zeros(len(labels)), labels))])
    print(f"RESULT {args.dataset} {a} | acc {accs.mean():.4f}±{accs.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
