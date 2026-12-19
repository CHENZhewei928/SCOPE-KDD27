"""SCOPE on ogbg-molhiv.

    python graph_ogb.py --num_exp 5 --rwse_k 16 --scope --scope_rank 64
"""
import argparse
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from dgl.dataloading import GraphDataLoader
from ogb.graphproppred import DglGraphPropPredDataset, Evaluator

from models import GINE, FPMLP, MLPStudent

DATA_ROOT = os.environ.get("SCOPE_DATA_ROOT", "./data")


def graph_struct_fp(g, k=8, dense_cap=1500):
    n = g.num_nodes()
    d = g.in_degrees().float().clamp(min=1)
    feats = [torch.log(d).unsqueeze(1)]
    if n <= dense_cap:
        src, dst = g.edges()
        adj = torch.zeros(n, n)
        adj[src.long(), dst.long()] = 1.0
        adj = ((adj + adj.t()) > 0).float()
        P = adj / adj.sum(1).clamp(min=1).unsqueeze(1)
        Pk = torch.eye(n)
        for _ in range(k):
            Pk = Pk @ P
            feats.append(Pk.diagonal().unsqueeze(1))
    else:
        feats += [torch.zeros(n, 1) for _ in range(k)]
    return torch.cat(feats, dim=1)


def z_graph_spectral(g, k_eig=16, dense_cap=1500):
    n = g.num_nodes()
    d = g.in_degrees().float()
    if n <= dense_cap:
        src, dst = g.edges()
        A = torch.zeros(n, n)
        A[src.long(), dst.long()] = 1.0
        A = ((A + A.t()) > 0).float()
        dinv = A.sum(1).clamp(min=1.0) ** -0.5
        L = torch.eye(n) - dinv.unsqueeze(1) * A * dinv.unsqueeze(0)
        eig = torch.linalg.eigvalsh(L)
        spec = eig[:k_eig] if n >= k_eig else torch.cat([eig, eig[-1:].repeat(k_eig - n)])
    else:
        spec = torch.zeros(k_eig)
    stats = torch.tensor([float(d.mean()), float(d.std(unbiased=False)), float(d.max()),
                          float(d.clamp(min=1).min()), np.log(n + 1.0), np.log(float(g.num_edges()) + 1.0)],
                         dtype=torch.float32)
    return torch.cat([spec.float(), stats]).unsqueeze(0).repeat(n, 1)


def arm(args):
    if args.gin:
        return "gin"
    if args.fp_only:
        return "fp_only"
    if args.input_concat:
        return "input_concat"
    if args.scope:
        return "scope_graph" if args.graph_cond else "scope_node"
    return "mlp"


def task_loss(logit, target):
    target = target.float()
    mask = ~torch.isnan(target)
    loss = F.binary_cross_entropy_with_logits(logit, torch.nan_to_num(target, nan=0.0), reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def gin_loss(logit, target):
    return F.binary_cross_entropy_with_logits(logit, target.float().view(-1, 1))


def fit(model, epochs, step, score):
    best_val, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        step()
        val = score("valid")
        if val > best_val:
            best_val, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_val, score("test")


def run_graph(model, opt, graphs, split, evaluator, metric, device, args, loss_fn, use_z):
    loaders = {k: GraphDataLoader([graphs[int(i)] for i in split[k]], batch_size=args.batch_size,
                                  shuffle=k == "train") for k in ("train", "valid", "test")}

    def fwd(bg):
        return model(bg, bg.ndata["structfp"] if use_z else None)

    def step():
        for bg, y in loaders["train"]:
            bg, y = bg.to(device), y.to(device)
            loss = loss_fn(fwd(bg), y)
            opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def score(k):
        model.eval()
        ys, ps = [], []
        for bg, y in loaders[k]:
            ps.append(fwd(bg.to(device)).cpu())
            ys.append(y)
        return evaluator.eval({"y_true": torch.cat(ys).numpy(), "y_pred": torch.cat(ps).numpy()})[metric]

    return fit(model, args.epochs, step, score)


def run_fp(model, opt, Z, Y, split, evaluator, metric, device, args):
    idx = {k: torch.as_tensor([int(i) for i in split[k]]) for k in ("train", "valid", "test")}
    bs = args.batch_size

    def step():
        perm = idx["train"][torch.randperm(len(idx["train"]))]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = task_loss(model(Z[b].to(device)), Y[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def score(k):
        model.eval()
        ix = idx[k]
        logit = torch.cat([model(Z[ix[i:i + bs]].to(device)).cpu() for i in range(0, len(ix), bs)])
        return evaluator.eval({"y_true": Y[ix].numpy(), "y_pred": logit.numpy()})[metric]

    return fit(model, args.epochs, step, score)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ogbg-molhiv")
    p.add_argument("--scope", action="store_true")
    p.add_argument("--scope_rank", type=int, default=32)
    p.add_argument("--graph_cond", action="store_true")
    p.add_argument("--fp_only", action="store_true")
    p.add_argument("--input_concat", action="store_true")
    p.add_argument("--gin", action="store_true")
    p.add_argument("--rwse_k", type=int, default=8)
    p.add_argument("--hidden", type=int, default=300)
    p.add_argument("--s_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_exp", type=int, default=3)
    args = p.parse_args()
    a = arm(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = DglGraphPropPredDataset(name=args.dataset, root=DATA_ROOT)
    split, evaluator, metric, D = ds.get_idx_split(), Evaluator(name=args.dataset), ds.eval_metric, int(ds.num_tasks)
    graphs = [ds[i] for i in range(len(ds))]
    if a != "gin":
        z_mode = "graph" if args.fp_only or args.graph_cond else "node"
        cache = os.path.join(DATA_ROOT, f"{args.dataset.split('-')[-1]}_z_{z_mode}_k{args.rwse_k}.pt")
        if os.path.exists(cache):
            zs = torch.load(cache)
        else:
            fp = z_graph_spectral if z_mode == "graph" else graph_struct_fp
            zs = [fp(g, args.rwse_k) for g, _ in graphs]
            torch.save(zs, cache)
        for (g, _), z in zip(graphs, zs):
            g.ndata["structfp"] = z.float()
        z_dim = zs[0].shape[1]
    if a == "fp_only":
        Z = torch.stack([g.ndata["structfp"][0] for g, _ in graphs])
        Y = torch.stack([y.view(-1).float() for _, y in graphs])
    mode = "concat" if a == "input_concat" else "scope" if a.startswith("scope") else "plain"

    vals, tests = [], []
    for s in range(args.num_exp):
        torch.manual_seed(s)
        if a == "gin":
            np.random.seed(s)
            model = GINE(args.hidden, dropout=args.dropout, num_tasks=D).to(device)
        elif a == "fp_only":
            model = FPMLP(z_dim, args.hidden, args.dropout, D).to(device)
        else:
            model = MLPStudent(args.hidden, args.s_layers, args.dropout, D, z_dim, mode=mode,
                               rank=args.scope_rank).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if a == "fp_only":
            v, t = run_fp(model, opt, Z, Y, split, evaluator, metric, device, args)
        else:
            v, t = run_graph(model, opt, graphs, split, evaluator, metric, device, args,
                             gin_loss if a == "gin" else task_loss, a != "gin")
        vals.append(v); tests.append(t)
        print(f"seed {s}: val {v:.4f} test {t:.4f}", flush=True)
    print(f"RESULT {args.dataset} {a} | val {np.mean(vals):.4f}±{np.std(vals):.4f} "
          f"| {metric} {np.mean(tests):.4f}±{np.std(tests):.4f}", flush=True)


if __name__ == "__main__":
    main()
