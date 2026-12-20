import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn import GraphConv, SAGEConv, GATConv


class LowRankLinear(nn.Module):
    def __init__(self, in_dim, out_dim, rank=64):
        super().__init__()
        target_std = nn.Linear(in_dim, out_dim).weight.std().item()
        s = (target_std ** 2 / rank) ** 0.25
        self.U = nn.Parameter(s * torch.randn(out_dim, rank))
        self.V = nn.Parameter(s * torch.randn(in_dim, rank))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.register_buffer("scale", torch.tensor(1.0))
        self._W = None

    def gen_weight(self):
        return self.scale * (self.U @ self.V.t())

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            with torch.no_grad():
                self._W = self.gen_weight()
        return self

    def forward(self, x):
        W = self._W if (not self.training and self._W is not None) else self.gen_weight()
        return F.linear(x, W, self.bias)


class DiagGenerator(nn.Module):
    def __init__(self, z_dim, hidden_dim, gen_hidden=64, gen_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        trunk, d = [], z_dim
        for _ in range(gen_layers):
            trunk.append(nn.Linear(d, gen_hidden))
            trunk.append(nn.ReLU())
            d = gen_hidden
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Linear(d, 2 * hidden_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z):
        gb = self.head(self.trunk(z))
        H = self.hidden_dim
        return 1.0 + gb[:, :H], gb[:, H:2 * H]


class ScopeLinear(nn.Module):
    def __init__(self, in_dim, out_dim, rank=8, z_dim=7, gen_hidden=64, gen_layers=2):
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

    def forward(self, x, z=None):
        out = self.W0(x)
        if z is not None:
            s = self.s_head(self.s_trunk(z))
            out = out + (s * (x @ self.V)) @ self.U.t()
        return out


class MLP(nn.Module):
    def __init__(
            self,
            num_layers,
            input_dim,
            position_dim,
            hidden_dim,
            output_dim,
            dropout_ratio,
            norm_type="none",
            low_rank=False,
            low_rank_r=64,
            scope_diag=False,
            z_dim=0,
            gen_hidden=32,
            scope=False,
            scope_rank=8,
    ):
        super(MLP, self).__init__()
        self.num_layers = num_layers
        self.norm_type = norm_type
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if num_layers == 1:
            self.layers.append(nn.Linear(input_dim + position_dim, output_dim))
        else:
            self.layers.append(nn.Linear(input_dim + position_dim, hidden_dim))
            if self.norm_type == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            elif self.norm_type == "layer":
                self.norms.append(nn.LayerNorm(hidden_dim))

            for i in range(num_layers - 2):
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
                if self.norm_type == "batch":
                    self.norms.append(nn.BatchNorm1d(hidden_dim))
                elif self.norm_type == "layer":
                    self.norms.append(nn.LayerNorm(hidden_dim))

            self.layers.append(nn.Linear(hidden_dim, output_dim))

        if low_rank or scope:
            layers = nn.ModuleList()
            for l, lin in enumerate(self.layers):
                if l != num_layers - 1 and lin.in_features * lin.out_features >= 4096:
                    if low_rank:
                        layers.append(LowRankLinear(lin.in_features, lin.out_features, rank=low_rank_r))
                    else:
                        layers.append(ScopeLinear(lin.in_features, lin.out_features, rank=scope_rank,
                                                  z_dim=z_dim, gen_hidden=gen_hidden))
                else:
                    layers.append(lin)
            self.layers = layers

        self.diag = DiagGenerator(z_dim, hidden_dim, gen_hidden=gen_hidden) if scope_diag else None

    def forward(self, feats, z_node=None):
        h = feats
        h_list = []
        for l, layer in enumerate(self.layers):
            h = layer(h, z_node) if isinstance(layer, ScopeLinear) else layer(h)
            if l != self.num_layers - 1:
                h_list.append(h)
                if self.norm_type != "none":
                    h = self.norms[l](h)
                if l == 0 and self.diag is not None and z_node is not None:
                    gamma, beta = self.diag(z_node)
                    h = gamma * h + beta
                h = F.relu(h)
                h = self.dropout(h)
        return h_list, h


"""
Adapted from the SAGE implementation from the official DGL example
https://github.com/dmlc/dgl/blob/master/examples/pytorch/ogb/ogbn-products/graphsage/main.py
"""


class SAGE(nn.Module):
    def __init__(
            self,
            num_layers,
            input_dim,
            hidden_dim,
            output_dim,
            dropout_ratio,
            activation,
            norm_type="none",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.norm_type = norm_type
        self.activation = activation
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if num_layers == 1:
            self.layers.append(SAGEConv(input_dim, output_dim, "gcn"))
        else:
            self.layers.append(SAGEConv(input_dim, hidden_dim, "gcn"))
            if self.norm_type == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            elif self.norm_type == "layer":
                self.norms.append(nn.LayerNorm(hidden_dim))

            for i in range(num_layers - 2):
                self.layers.append(SAGEConv(hidden_dim, hidden_dim, "gcn"))
                if self.norm_type == "batch":
                    self.norms.append(nn.BatchNorm1d(hidden_dim))
                elif self.norm_type == "layer":
                    self.norms.append(nn.LayerNorm(hidden_dim))

            self.layers.append(SAGEConv(hidden_dim, output_dim, "gcn"))

    def forward(self, blocks, feats):
        h = feats
        h_list = []
        for l, (layer, block) in enumerate(zip(self.layers, blocks)):
            h_dst = h[: block.num_dst_nodes()]
            h = layer(block, (h, h_dst))
            if l != self.num_layers - 1:
                h_list.append(h)
                if self.norm_type != "none":
                    h = self.norms[l](h)
                h = self.activation(h)
                h = self.dropout(h)
        return h_list, h

    def inference(self, dataloader, feats):
        device = feats.device
        emb_list = []
        for l, layer in enumerate(self.layers):
            hidden_emb = torch.zeros(
                feats.shape[0],
                self.hidden_dim if l != self.num_layers - 1 else self.output_dim,
            ).to(device)

            y = torch.zeros(
                feats.shape[0],
                self.hidden_dim if l != self.num_layers - 1 else self.output_dim,
            ).to(device)
            for input_nodes, output_nodes, blocks in dataloader:
                block = blocks[0].int().to(device)

                h = feats[input_nodes]
                h_dst = h[: block.num_dst_nodes()]
                h = layer(block, (h, h_dst))
                if l != self.num_layers - 1:
                    hidden_emb[output_nodes] = h
                    if self.norm_type != "none":
                        h = self.norms[l](h)
                    h = self.activation(h)
                    h = self.dropout(h)

                y[output_nodes] = h

            feats = y
            if l != self.num_layers - 1:
                emb_list.append(hidden_emb)
        return y, emb_list


class GCN(nn.Module):
    def __init__(
            self,
            num_layers,
            input_dim,
            hidden_dim,
            output_dim,
            dropout_ratio,
            activation,
            norm_type="none",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.norm_type = norm_type
        self.dropout = nn.Dropout(dropout_ratio)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        if num_layers == 1:
            self.layers.append(GraphConv(input_dim, output_dim, activation=activation))
        else:
            self.layers.append(GraphConv(input_dim, hidden_dim, activation=activation))
            if self.norm_type == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            elif self.norm_type == "layer":
                self.norms.append(nn.LayerNorm(hidden_dim))

            for i in range(num_layers - 2):
                self.layers.append(
                    GraphConv(hidden_dim, hidden_dim, activation=activation)
                )
                if self.norm_type == "batch":
                    self.norms.append(nn.BatchNorm1d(hidden_dim))
                elif self.norm_type == "layer":
                    self.norms.append(nn.LayerNorm(hidden_dim))

            self.layers.append(GraphConv(hidden_dim, output_dim))

    def forward(self, g, feats):
        h = feats
        h_list = []
        for l, layer in enumerate(self.layers):
            h = layer(g, h)
            if l != self.num_layers - 1:
                h_list.append(h)
                if self.norm_type != "none":
                    h = self.norms[l](h)
                h = self.dropout(h)
        return h_list, h


class GAT(nn.Module):
    def __init__(
            self,
            num_layers,
            input_dim,
            hidden_dim,
            output_dim,
            dropout_ratio,
            activation,
            num_heads=8,
            attn_drop=0.3,
            negative_slope=0.2,
            residual=False,
    ):
        super(GAT, self).__init__()
        assert num_layers > 1

        hidden_dim //= num_heads
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.activation = activation

        heads = ([num_heads] * num_layers) + [1]
        self.layers.append(
            GATConv(
                input_dim,
                hidden_dim,
                heads[0],
                dropout_ratio,
                attn_drop,
                negative_slope,
                False,
                self.activation,
            )
        )

        for l in range(1, num_layers - 1):
            self.layers.append(
                GATConv(
                    hidden_dim * heads[l - 1],
                    hidden_dim,
                    heads[l],
                    dropout_ratio,
                    attn_drop,
                    negative_slope,
                    residual,
                    self.activation,
                )
            )

        self.layers.append(
            GATConv(
                hidden_dim * heads[-2],
                output_dim,
                heads[-1],
                dropout_ratio,
                attn_drop,
                negative_slope,
                residual,
                None,
            )
        )

    def forward(self, g, feats):
        h = feats
        h_list = []
        for l, layer in enumerate(self.layers):
            h = layer(g, h)
            if l != self.num_layers - 1:
                h = h.flatten(1)
                h_list.append(h)
            else:
                h = h.mean(1)
        return h_list, h


class Model(nn.Module):
    def __init__(self, conf, position_dim=0):
        super(Model, self).__init__()
        self.model_name = conf["model_name"]
        if "MLP" in conf["model_name"]:
            self.encoder = MLP(
                num_layers=conf["num_layers"],
                input_dim=conf["feat_dim"],
                position_dim=position_dim,
                hidden_dim=conf["hidden_dim"],
                output_dim=conf["label_dim"],
                dropout_ratio=conf["dropout_ratio"],
                norm_type=conf["norm_type"],
                low_rank=conf.get("low_rank", False),
                low_rank_r=conf.get("low_rank_r", 64),
                scope_diag=conf.get("scope_diag", False),
                z_dim=conf.get("z_dim", 0),
                gen_hidden=conf.get("gen_hidden", 32),
                scope=conf.get("scope", False),
                scope_rank=conf.get("scope_rank", 8),
            ).to(conf["device"])
        elif "SAGE" in conf["model_name"]:
            self.encoder = SAGE(
                num_layers=conf["num_layers"],
                input_dim=conf["feat_dim"],
                hidden_dim=conf["hidden_dim"],
                output_dim=conf["label_dim"],
                dropout_ratio=conf["dropout_ratio"],
                activation=F.relu,
                norm_type=conf["norm_type"],
            ).to(conf["device"])
        elif "GCN" in conf["model_name"]:
            self.encoder = GCN(
                num_layers=conf["num_layers"],
                input_dim=conf["feat_dim"],
                hidden_dim=conf["hidden_dim"],
                output_dim=conf["label_dim"],
                dropout_ratio=conf["dropout_ratio"],
                activation=F.relu,
                norm_type=conf["norm_type"],
            ).to(conf["device"])
        elif "GAT" in conf["model_name"]:
            self.encoder = GAT(
                num_layers=conf["num_layers"],
                input_dim=conf["feat_dim"],
                hidden_dim=conf["hidden_dim"],
                output_dim=conf["label_dim"],
                dropout_ratio=conf["dropout_ratio"],
                activation=F.relu,
                attn_drop=conf["attn_dropout_ratio"],
            ).to(conf["device"])

    def forward(self, data, feats):
        if "MLP" in self.model_name:
            return self.encoder(feats, z_node=data)
        elif "GCN" in self.model_name or "GAT" in self.model_name:
            return self.encoder(data, feats)
        else:
            return self.encoder(data, feats)[1]

    def inference(self, data, feats):
        if "SAGE" in self.model_name:
            return self.encoder.inference(data, feats)
        else:
            return self.forward(data, feats)
