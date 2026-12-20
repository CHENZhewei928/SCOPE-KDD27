import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
from dgl.nn import GINConv, AvgPooling, SumPooling
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder


class ScopeLinear(nn.Module):
    def __init__(self, in_dim, out_dim, rank, z_dim, gen_hidden=64, gen_layers=2):
        super().__init__()
        self.W0 = nn.Linear(in_dim, out_dim)
        self.U = nn.Parameter(torch.randn(out_dim, rank) * (1.0 / rank) ** 0.5)
        self.V = nn.Parameter(torch.randn(in_dim, rank) * (1.0 / in_dim) ** 0.5)
        trunk, d = [], z_dim
        for _ in range(gen_layers):
            trunk += [nn.Linear(d, gen_hidden), nn.ReLU()]
            d = gen_hidden
        self.s_trunk = nn.Sequential(*trunk)
        self.s_head = nn.Linear(d, rank)
        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)

    def forward(self, x, z):
        out = self.W0(x)
        s = self.s_head(self.s_trunk(z))
        Vx = x @ self.V
        return out + (s * Vx) @ self.U.t()


class MLPStudent(nn.Module):
    def __init__(self, hidden, num_layers, dropout, num_tasks, z_dim, in_dim=None, mode="plain", rank=32,
                 pool="mean"):
        super().__init__()
        self.enc = AtomEncoder(hidden) if in_dim is None else nn.Linear(in_dim, hidden)
        self.key = "feat" if in_dim is None else "attr"
        self.mode = mode
        self.layers, self.bns = nn.ModuleList(), nn.ModuleList()
        for i in range(num_layers):
            if mode == "scope":
                self.layers.append(ScopeLinear(hidden, hidden, rank, z_dim))
            else:
                self.layers.append(nn.Linear(hidden + z_dim if mode == "concat" and i == 0 else hidden, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.pool = SumPooling() if pool == "sum" else AvgPooling()
        self.dropout = dropout
        self.out = nn.Linear(hidden, num_tasks)

    def forward(self, g, z):
        h = self.enc(g.ndata[self.key])
        if self.mode == "concat":
            h = torch.cat([h, z], dim=1)
        for layer, bn in zip(self.layers, self.bns):
            h = layer(h, z) if self.mode == "scope" else layer(h)
            h = F.relu(bn(h))
            h = F.dropout(h, self.dropout, training=self.training)
        return self.out(self.pool(g, h))


class FPMLP(nn.Module):
    def __init__(self, z_dim, hidden, dropout, num_tasks, num_layers=2):
        super().__init__()
        self.layers, self.bns = nn.ModuleList(), nn.ModuleList()
        d = z_dim
        for _ in range(num_layers):
            self.layers.append(nn.Linear(d, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            d = hidden
        self.dropout = dropout
        self.out = nn.Linear(hidden, num_tasks)

    def forward(self, h):
        for layer, bn in zip(self.layers, self.bns):
            h = F.relu(bn(layer(h)))
            h = F.dropout(h, self.dropout, training=self.training)
        return self.out(h)


class GIN(nn.Module):
    def __init__(self, in_dim, hidden, num_layers=5, dropout=0.5, num_tasks=2, pool="sum"):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.BatchNorm1d(2 * hidden),
                                nn.ReLU(), nn.Linear(2 * hidden, hidden))
            self.convs.append(GINConv(mlp, "sum", learn_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.pool = SumPooling() if pool == "sum" else AvgPooling()
        self.dropout = dropout
        self.out = nn.Linear(hidden, num_tasks)

    def forward(self, g, z=None):
        h = self.lin_in(g.ndata["attr"])
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(g, h)))
            h = F.dropout(h, self.dropout, training=self.training)
        return self.out(self.pool(g, h))


class GINEConv(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.BatchNorm1d(2 * hidden),
                                 nn.ReLU(), nn.Linear(2 * hidden, hidden))
        self.eps = nn.Parameter(torch.zeros(1))
        self.bond = BondEncoder(hidden)

    def forward(self, g, h, edge_attr):
        with g.local_scope():
            g.ndata["h"] = h
            g.edata["e"] = self.bond(edge_attr)
            g.apply_edges(fn.copy_u("h", "m"))
            g.edata["m"] = F.relu(g.edata["m"] + g.edata["e"])
            g.update_all(fn.copy_e("m", "m"), fn.sum("m", "agg"))
            return self.mlp((1 + self.eps) * h + g.ndata["agg"])


class GINE(nn.Module):
    def __init__(self, hidden, num_layers=5, dropout=0.5, num_tasks=1):
        super().__init__()
        self.atom = AtomEncoder(hidden)
        self.convs = nn.ModuleList([GINEConv(hidden) for _ in range(num_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.pool = AvgPooling()
        self.dropout = dropout
        self.out = nn.Linear(hidden, num_tasks)

    def forward(self, g, z=None):
        h = self.atom(g.ndata["feat"])
        ea = g.edata["feat"]
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(g, h, ea)))
            h = F.dropout(h, self.dropout, training=self.training)
        return self.out(self.pool(g, h))
