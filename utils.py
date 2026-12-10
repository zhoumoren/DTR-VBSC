"""Utilities to load the preprocessed pickle and build training tensors."""

import pickle

import numpy as np
import torch


def sparse_to_torch(mx):
    """Convert a scipy sparse matrix to a coalesced torch COO float tensor."""
    mx = mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((mx.row, mx.col)).astype(np.int64))
    values = torch.from_numpy(mx.data)
    try:
        out = torch.sparse_coo_tensor(indices, values, mx.shape,
                                      check_invariants=False)
    except TypeError:  # older torch without the ``check_invariants`` argument
        out = torch.sparse_coo_tensor(indices, values, mx.shape)
    return out.coalesce()


def build_context_edges(delaunay_adj, edge_dim=4):
    """Build ``(edge_index, edge_attr)`` for the Delaunay context branch.

    ``delaunay_adj`` is binary and symmetric (both directions stored). The edge
    features are ``edge_dim`` structural quantities aligned with ``edge_index``::

        f0 = w_ij / deg_i                    # row-normalized weight
        f1 = w_ij / w_max                    # normalized weight (== 1, binary)
        f2 = log1p(deg_i) / log1p(deg_max)   # source-node density
        f3 = log1p(deg_j) / log1p(deg_max)   # target-node density
    """
    coo = delaunay_adj.tocoo()
    src = coo.row.astype(np.int64)
    dst = coo.col.astype(np.int64)
    n = delaunay_adj.shape[0]

    edge_index = torch.from_numpy(np.vstack((src, dst)))

    deg = np.bincount(src, minlength=n).astype(np.float64)
    deg_max = max(deg.max(), 1.0)
    log_deg = np.log1p(deg) / np.log1p(deg_max)

    w = np.ones_like(src, dtype=np.float64)  # binary adjacency -> w == 1
    f = np.stack([
        w / np.maximum(deg[src], 1.0),  # f0
        w,                              # f1
        log_deg[src],                   # f2
        log_deg[dst],                   # f3
    ], axis=1)

    if edge_dim > f.shape[1]:
        f = np.pad(f, ((0, 0), (0, edge_dim - f.shape[1])))
    f = f[:, :edge_dim].astype(np.float32)

    return edge_index, torch.from_numpy(f)


def load_data(pkl_path):
    """Load the preprocessed pickle and return a dict of tensors.

    Returns
    -------
    dict with keys:
        features   : (N, F) float32 vertex features
        labels     : (G,)   int64 graph labels
        batch      : (N,)   int64 graph id of each vertex
        ring_adj   : (N, N) sparse float32 directed ring adjacency
        edge_index : (2, E) int64 Delaunay context edges
        edge_attr  : (E, D) float32 context edge features
        nfeat      : int
        nclass     : int
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    features = np.asarray(data["feature_list"], dtype=np.float32)
    labels = np.asarray(data["labels"], dtype=np.int64)
    batch = np.asarray(data["graph_id_list"], dtype=np.int64)

    ring_adj = sparse_to_torch(data["ring_adj"])
    edge_index, edge_attr = build_context_edges(data["delaunay_adj"])

    return {
        "features": torch.from_numpy(features),
        "labels": torch.from_numpy(labels),
        "batch": torch.from_numpy(batch),
        "ring_adj": ring_adj,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "nfeat": int(features.shape[1]),
        "nclass": int(labels.max()) + 1,
    }
