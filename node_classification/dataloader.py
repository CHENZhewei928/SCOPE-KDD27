import numpy as np
import scipy.sparse as sp
import torch
import dgl
import os
from pathlib import Path
from data_preprocess import (
    normalize_adj,
    eliminate_self_loops_adj,
    largest_connected_components,
    binarize_labels,
)
from ogb.nodeproppred import DglNodePropPredDataset

CPF_data = ["cora", "citeseer", "pubmed", "a-computer", "a-photo"]
OGB_data = ["ogbn-arxiv", "ogbn-products"]


def load_data(dataset, dataset_path, **kwargs):
    if dataset in CPF_data:
        return load_cpf_data(
            dataset,
            dataset_path,
            kwargs["seed"],
            kwargs["labelrate_train"],
            kwargs["labelrate_val"],
        )
    elif dataset in OGB_data:
        return load_ogb_data(dataset, dataset_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def load_ogb_data(dataset, dataset_path):
    data = DglNodePropPredDataset(dataset, dataset_path)
    splitted_idx = data.get_idx_split()
    idx_train, idx_val, idx_test = (
        splitted_idx["train"],
        splitted_idx["valid"],
        splitted_idx["test"],
    )

    g, labels = data[0]
    labels = labels.squeeze()

    if dataset == "ogbn-arxiv":
        srcs, dsts = g.all_edges()
        g.add_edges(dsts, srcs)
        g = g.remove_self_loop().add_self_loop()

    return g, labels, idx_train, idx_val, idx_test


def load_cpf_data(dataset, dataset_path, seed, labelrate_train, labelrate_val):
    data_path = Path.cwd().joinpath(dataset_path, f"{dataset}.npz")
    if os.path.isfile(data_path):
        data = load_npz_to_sparse_graph(data_path)
    else:
        raise ValueError(f"{data_path} doesn't exist.")

    data = data.standardize()
    adj, features, labels = data.unpack()

    labels = binarize_labels(labels)

    random_state = np.random.RandomState(seed)
    idx_train, idx_val, idx_test = get_train_val_test_split(
        random_state, labels, labelrate_train, labelrate_val
    )

    features = torch.FloatTensor(np.array(features.todense()))
    labels = torch.LongTensor(labels.argmax(axis=1))

    adj = normalize_adj(adj)
    adj_sp = adj.tocoo()
    g = dgl.graph((adj_sp.row, adj_sp.col))
    g.ndata["feat"] = features

    idx_train = torch.LongTensor(idx_train)
    idx_val = torch.LongTensor(idx_val)
    idx_test = torch.LongTensor(idx_test)
    return g, labels, idx_train, idx_val, idx_test


def load_out_t(out_t_dir):
    return torch.from_numpy(np.load(out_t_dir.joinpath("out.npz"))["arr_0"])


def _spectral_fp(A, deg, kind, dim=None):
    import scipy.sparse.linalg as sla
    N = A.shape[0]
    n_lappe = dim or 32
    n_hks = dim or 5
    n_rwse = dim or 16
    d_safe = np.maximum(deg, 1.0)
    Dis = sp.diags(1.0 / np.sqrt(d_safe))
    Ahat = (Dis @ A @ Dis).astype(np.float64)
    K = int(min(max(n_lappe if kind == "lappe" else 32, 4), N - 2))
    mu, phi = sla.eigsh(Ahat, k=K, which="LA", maxiter=5000)
    order = np.argsort(-mu); mu, phi = mu[order], phi[:, order]
    if kind == "lappe":
        phi = phi[:, :n_lappe]
        for i in range(phi.shape[1]):
            if phi[np.argmax(np.abs(phi[:, i])), i] < 0:
                phi[:, i] = -phi[:, i]
        return phi
    phi2 = phi ** 2
    if kind == "hks":
        lam = 1.0 - mu
        return np.column_stack([(np.exp(-t * lam)[None, :] * phi2).sum(axis=1) for t in np.geomspace(1.0, 16.0, n_hks)])
    if kind == "rwse":
        return np.column_stack([((mu ** k)[None, :] * phi2).sum(axis=1) for k in range(1, n_rwse + 1)])
    raise ValueError(f"unknown spectral kind {kind}")


def compute_struct_fp(g, rwse_steps=16, rwse_max_nodes=30000, kind="degpr", spec_dim=None):
    import networkx as nx
    N = g.num_nodes()
    src, dst = g.edges()
    src = src.cpu().numpy(); dst = dst.cpu().numpy()
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(N, N))
    A = ((A + A.T) > 0).astype(np.float64)
    if kind == "deepwalk":  # walks keep the loaded graph's self-loops (ogbn-arxiv has one per node)
        Z = _deepwalk(A.tocsr(), spec_dim or 64)
        sd = Z.std(axis=0, keepdims=True); sd[sd < 1e-8] = 1.0
        return ((Z - Z.mean(axis=0, keepdims=True)) / sd).astype(np.float32)
    A.setdiag(0); A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_safe = np.maximum(deg, 1.0)

    if kind != "degpr":
        Z = _spectral_fp(A, deg, kind, dim=spec_dim).astype(np.float64)
    elif N > rwse_max_nodes:
        cols = [deg, np.log1p(deg)]
        x = deg.copy()
        for _ in range(4):
            x = (A @ x) / d_safe
            cols.append(x.copy())
        pr = np.full(N, 1.0 / N)
        for _ in range(60):
            pr = 0.15 / N + 0.85 * (A.T @ (pr / d_safe))
        cols.append(pr)
        Z = np.column_stack(cols).astype(np.float64)
    else:
        Gx = nx.from_scipy_sparse_array(A)
        clust = np.asarray([v for _, v in sorted(nx.clustering(Gx).items())], dtype=np.float64)
        d_inv = np.zeros(N); nz = deg > 0; d_inv[nz] = 1.0 / deg[nz]
        P = sp.diags(d_inv) @ A
        Pk = sp.identity(N, format="csr")
        rwse = np.zeros((N, rwse_steps), dtype=np.float64)
        for i in range(rwse_steps):
            Pk = (Pk @ P).tocsr()
            rwse[:, i] = Pk.diagonal()
        Z = np.concatenate([deg.reshape(-1, 1), clust.reshape(-1, 1), rwse], axis=1).astype(np.float64)

    mu = Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True); sd[sd < 1e-8] = 1.0
    return ((Z - mu) / sd).astype(np.float32)


def load_struct_fp(dataset, struct_fp_dir, g, kind="degpr", spec_dim=None):
    suffix = ("" if kind == "degpr" else f"_{kind}") + (f"d{spec_dim}" if spec_dim else "")
    path = Path(struct_fp_dir).joinpath(f"{dataset}{suffix}.npz")
    if os.path.isfile(path):
        return torch.from_numpy(np.load(path)["arr_0"])
    os.makedirs(struct_fp_dir, exist_ok=True)
    z = compute_struct_fp(g, kind=kind, spec_dim=spec_dim)
    np.savez(path, z)
    return torch.from_numpy(z)


def _deepwalk(A, dim, walk_length=50, num_walks=5, window=5, epochs=1, workers=8):
    """DeepWalk on a CSR adjacency: uniform random walks and skip-gram with hierarchical softmax
    (NOSMOG's OGB settings, used on every dataset). A node without neighbours stays in place.
    Word2Vec runs multi-threaded, so the embeddings are not bit-reproducible."""
    from gensim.models import Word2Vec
    N = A.shape[0]
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    deg = np.diff(indptr)
    rng = np.random.default_rng(0)
    starts = np.tile(np.arange(N, dtype=np.int64), num_walks)
    walks = np.empty((len(starts), walk_length), dtype=np.int64)
    walks[:, 0] = starts
    cur = starts.copy()
    for t in range(1, walk_length):
        d = deg[cur]
        offs = (rng.random(len(cur)) * np.maximum(d, 1)).astype(np.int64)
        nxt = indices[indptr[cur] + np.minimum(offs, np.maximum(d - 1, 0))]
        cur = np.where(d > 0, nxt, cur)
        walks[:, t] = cur

    class _Corpus:
        def __iter__(self):
            for row in walks:
                yield [str(x) for x in row]

    model = Word2Vec(sentences=_Corpus(), min_count=0, vector_size=dim, sg=1, hs=1,
                     workers=workers, window=window, epochs=epochs)
    return np.array([model.wv[str(i)] for i in range(N)], dtype=np.float64)


def _observed_split(g, idx_obs, idx_test_ind, keep_self_loops=False):
    N = g.num_nodes()
    src, dst = g.edges()
    src = src.cpu().numpy(); dst = dst.cpu().numpy()
    A = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(N, N))
    A = ((A + A.T) > 0).astype(np.float64)
    if not keep_self_loops:
        A.setdiag(0); A.eliminate_zeros()
    A = A.tocsr()
    obs = idx_obs.cpu().numpy() if torch.is_tensor(idx_obs) else np.asarray(idx_obs)
    test = idx_test_ind.cpu().numpy() if torch.is_tensor(idx_test_ind) else np.asarray(idx_test_ind)
    A_obs = A[obs][:, obs].tocsr()      # observed-observed edges
    B = A[test][:, obs].tocsr()         # held-out-to-observed edges; held-out-to-held-out edges are never used
    return N, obs, test, A_obs, B


def _fit_on_observed(N, obs, test, Z_obs, Z_test):
    """z-score with statistics of the observed rows only, applied to both."""
    mu = Z_obs.mean(axis=0, keepdims=True)
    sd = Z_obs.std(axis=0, keepdims=True); sd[sd < 1e-8] = 1.0
    Z = np.zeros((N, Z_obs.shape[1]), dtype=np.float64)
    Z[obs] = (Z_obs - mu) / sd
    Z[test] = (Z_test - mu) / sd
    return Z


def fp_observed_large(g, idx_obs, idx_test_ind):
    """ind fingerprint for large graphs: the 7-dim matvec fingerprint of compute_struct_fp on the
    observed graph G_obs. A held-out node uses only its edges into G_obs: degree and k-hop average
    neighbour degree are exact; PageRank is one propagation step from G_obs's PageRank."""
    N, obs, test, A_obs, B = _observed_split(g, idx_obs, idx_test_ind)
    N_obs = len(obs)
    deg_obs = np.asarray(A_obs.sum(axis=1)).ravel()
    d_obs_safe = np.maximum(deg_obs, 1.0)
    hop = [deg_obs.copy()]
    x = deg_obs.copy()
    for _ in range(4):
        x = (A_obs @ x) / d_obs_safe
        hop.append(x.copy())
    pr_obs = np.full(N_obs, 1.0 / N_obs)
    for _ in range(60):
        pr_obs = 0.15 / N_obs + 0.85 * (A_obs.T @ (pr_obs / d_obs_safe))
    Z_obs = np.column_stack([deg_obs, np.log1p(deg_obs), *hop[1:5], pr_obs])

    deg_test = np.asarray(B.sum(axis=1)).ravel()
    d_test_safe = np.maximum(deg_test, 1.0)
    hop_test = [(B @ hop[k]) / d_test_safe for k in range(4)]
    pr_test = 0.15 / N_obs + 0.85 * (B @ (pr_obs / d_obs_safe))
    Z_test = np.column_stack([deg_test, np.log1p(deg_test), *hop_test, pr_test])
    return _fit_on_observed(N, obs, test, Z_obs, Z_test).astype(np.float32)


def fp_observed_small(g, idx_obs, idx_test_ind, rwse_steps=16):
    """ind fingerprint for small graphs: [degree, clustering, RWSE_1..K] on G_obs, as in
    compute_struct_fp. For a held-out node every entry is exact on G_obs plus that node and its
    observed edges (RWSE by incremental walks on this augmented graph). A held-out node without
    observed edges gets a zero row."""
    import networkx as nx
    N, obs, test, A_obs, B = _observed_split(g, idx_obs, idx_test_ind)
    N_obs = len(obs)
    deg_obs = np.asarray(A_obs.sum(axis=1)).ravel()
    deg_test = np.asarray(B.sum(axis=1)).ravel()

    Gx = nx.from_scipy_sparse_array(A_obs)
    clust_obs = np.asarray([v for _, v in sorted(nx.clustering(Gx).items())], dtype=np.float64)
    tri = np.asarray((B @ A_obs).multiply(B).sum(axis=1)).ravel() / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        clust_test = np.where(deg_test >= 2, 2.0 * tri / (deg_test * (deg_test - 1.0)), 0.0)

    d_inv = np.zeros(N_obs); nz = deg_obs > 0; d_inv[nz] = 1.0 / deg_obs[nz]
    P = sp.diags(d_inv) @ A_obs
    Pk = sp.identity(N_obs, format="csr")
    rwse_obs = np.zeros((N_obs, rwse_steps), dtype=np.float64)
    for i in range(rwse_steps):
        Pk = (Pk @ P).tocsr()
        rwse_obs[:, i] = Pk.diagonal()

    rwse_test = np.zeros((len(test), rwse_steps), dtype=np.float64)
    for j in range(len(test)):
        Nv = B.indices[B.indptr[j]:B.indptr[j + 1]]
        dv = len(Nv)
        if dv == 0:
            continue
        deg_aug = deg_obs.copy(); deg_aug[Nv] += 1.0
        inv_aug = np.zeros(N_obs); nza = deg_aug > 0; inv_aug[nza] = 1.0 / deg_aug[nza]
        x_obs = np.zeros(N_obs); x_v = 1.0
        for t in range(rwse_steps):
            y = x_obs * inv_aug
            new_obs = A_obs @ y
            new_obs[Nv] += x_v / dv
            x_v = y[Nv].sum()
            x_obs = new_obs
            rwse_test[j, t] = x_v

    Z_obs = np.column_stack([deg_obs, clust_obs, rwse_obs])
    Z_test = np.column_stack([deg_test, clust_test, rwse_test])
    Z = _fit_on_observed(N, obs, test, Z_obs, Z_test)
    Z[test[deg_test == 0]] = 0.0
    return Z.astype(np.float32)


def fp_observed_deepwalk(g, idx_obs, idx_test_ind, spec_dim=None):
    """ind DeepWalk fingerprint: DeepWalk on G_obs; a held-out node gets the mean embedding of its
    observed neighbours (NOSMOG's inductive recipe)."""
    N, obs, test, A_obs, B = _observed_split(g, idx_obs, idx_test_ind, keep_self_loops=True)
    Z_obs = _deepwalk(A_obs, spec_dim or 64)
    nb = np.asarray(B.sum(axis=1)).ravel()
    Z_test = (B @ Z_obs) / np.maximum(nb, 1.0)[:, None]
    return _fit_on_observed(N, obs, test, Z_obs, Z_test).astype(np.float32)


def compute_struct_fp_observed(g, idx_obs, idx_test_ind, kind="degpr", spec_dim=None, rwse_max_nodes=30000):
    """Fingerprint for --exp_setting ind, computed on the observed graph only. It depends on the
    split (and so on the seed), so it is not cached."""
    if kind == "deepwalk":
        return fp_observed_deepwalk(g, idx_obs, idx_test_ind, spec_dim=spec_dim)
    if kind == "degpr":
        if g.num_nodes() > rwse_max_nodes:
            return fp_observed_large(g, idx_obs, idx_test_ind)
        return fp_observed_small(g, idx_obs, idx_test_ind)
    raise ValueError(f"--exp_setting ind computes the fingerprint on the observed graph, which is "
                     f"implemented for --z_encoding degpr and deepwalk (got {kind}); use s-tran instead")


# SparseGraph, load_npz_to_sparse_graph, sample_per_class and get_train_val_test_split follow
# gnn-benchmark (https://github.com/shchur/gnn-benchmark, MIT licence), via CPF and GLNN;
# see THIRD_PARTY_NOTICES.md.


class SparseGraph:
    def __init__(
            self,
            adj_matrix,
            attr_matrix=None,
            labels=None,
            node_names=None,
            attr_names=None,
            class_names=None,
            metadata=None,
    ):
        if sp.isspmatrix(adj_matrix):
            adj_matrix = adj_matrix.tocsr().astype(np.float32)
        else:
            raise ValueError(f"Adjacency matrix must be in sparse format (got {type(adj_matrix)} instead)")

        if attr_matrix is not None:
            if sp.isspmatrix(attr_matrix):
                attr_matrix = attr_matrix.tocsr().astype(np.float32)
            elif isinstance(attr_matrix, np.ndarray):
                attr_matrix = attr_matrix.astype(np.float32)
            else:
                raise ValueError(f"Attribute matrix must be a sp.spmatrix or a np.ndarray (got {type(attr_matrix)} instead)")

        self.adj_matrix = adj_matrix
        self.attr_matrix = attr_matrix
        self.labels = labels
        self.node_names = node_names
        self.attr_names = attr_names
        self.class_names = class_names
        self.metadata = metadata

    def to_undirected(self):
        if self.is_weighted():
            raise ValueError("Convert to unweighted graph first.")
        else:
            self.adj_matrix = self.adj_matrix + self.adj_matrix.T
            self.adj_matrix[self.adj_matrix != 0] = 1
        return self

    def is_weighted(self):
        return np.any(np.unique(self.adj_matrix[self.adj_matrix != 0].A1) != 1)

    def to_unweighted(self):
        self.adj_matrix.data = np.ones_like(self.adj_matrix.data)
        return self

    def standardize(self):
        G = self.to_unweighted().to_undirected()
        G.adj_matrix = eliminate_self_loops_adj(G.adj_matrix)
        G = largest_connected_components(G, 1)
        return G

    def unpack(self):
        return self.adj_matrix, self.attr_matrix, self.labels


def load_npz_to_sparse_graph(file_name):
    with np.load(file_name, allow_pickle=True) as loader:
        loader = dict(loader)
        adj_matrix = sp.csr_matrix(
            (loader["adj_data"], loader["adj_indices"], loader["adj_indptr"]),
            shape=loader["adj_shape"],
        )

        if "attr_data" in loader:
            attr_matrix = sp.csr_matrix(
                (loader["attr_data"], loader["attr_indices"], loader["attr_indptr"]),
                shape=loader["attr_shape"],
            )
        elif "attr_matrix" in loader:
            attr_matrix = loader["attr_matrix"]
        else:
            attr_matrix = None

        if "labels_data" in loader:
            labels = sp.csr_matrix(
                (
                    loader["labels_data"],
                    loader["labels_indices"],
                    loader["labels_indptr"],
                ),
                shape=loader["labels_shape"],
            )
        elif "labels" in loader:
            labels = loader["labels"]
        else:
            labels = None

        node_names = loader.get("node_names")
        attr_names = loader.get("attr_names")
        class_names = loader.get("class_names")
        metadata = loader.get("metadata")

    return SparseGraph(
        adj_matrix, attr_matrix, labels, node_names, attr_names, class_names, metadata
    )


def sample_per_class(
        random_state, labels, num_examples_per_class, forbidden_indices=None
):
    num_samples, num_classes = labels.shape
    sample_indices_per_class = {index: [] for index in range(num_classes)}

    for class_index in range(num_classes):
        for sample_index in range(num_samples):
            if labels[sample_index, class_index] > 0.0:
                if forbidden_indices is None or sample_index not in forbidden_indices:
                    sample_indices_per_class[class_index].append(sample_index)

    return np.concatenate(
        [
            random_state.choice(
                sample_indices_per_class[class_index],
                num_examples_per_class,
                replace=False,
            )
            for class_index in range(len(sample_indices_per_class))
        ]
    )


def get_train_val_test_split(random_state, labels, train_examples_per_class, val_examples_per_class):
    num_samples, num_classes = labels.shape
    remaining_indices = list(range(num_samples))
    train_indices = sample_per_class(random_state, labels, train_examples_per_class)
    val_indices = sample_per_class(
        random_state,
        labels,
        val_examples_per_class,
        forbidden_indices=train_indices,
    )
    forbidden_indices = np.concatenate((train_indices, val_indices))
    test_indices = np.setdiff1d(remaining_indices, forbidden_indices)
    return train_indices, val_indices, test_indices
