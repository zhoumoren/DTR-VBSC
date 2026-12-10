"""Model definition for DTR-VBSC.

Dual-Topology Relational Network for Vector Building Shape Classification.

A building polygon is treated as a graph whose vertices carry a 4-dimensional
rotation- and scale-invariant feature (see ``preprocess.py``). The network
builds a graph-level embedding from two complementary topologies and classifies
the polygon:

1. Ring topology (local branch): the polygon boundary is a directed cycle.
   A directed adjacency ``A`` stores, for each vertex, its counter-clockwise
   successor. ``A @ x`` gathers the "next" vertex and ``A.T @ x`` gathers the
   "previous" vertex; a stack of linear fusion layers combines them with the
   vertex itself.

2. Delaunay topology (context branch): a GatedGCN runs over the Delaunay
   triangulation of the polygon, capturing long-range spatial context.

Both branches are pooled (mean and max over each graph) and the two graph
embeddings are summed before a shared classifier.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_max_pool, global_mean_pool
from torch_geometric.nn.conv import MessagePassing


class GatedGCNConv(MessagePassing):
    """Element-wise gated GCN layer used by the context branch.

    For each edge ``(i, j)`` with edge feature ``e_ij``::

        eta_ij = sigmoid(E(relu(e_ij)))      # gate
        m_ij   = eta_ij * V(x_j)             # gated message
        h_i    = GRU(U(x_i) + sum_j m_ij, x_i)
    """

    def __init__(self, dim: int):
        super().__init__(aggr="add")
        self.U = nn.Linear(dim, dim)
        self.V = nn.Linear(dim, dim)
        self.E = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)

    def forward(self, x, edge_index, edge_attr):
        m = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.gru(self.U(x) + m, x)

    def message(self, x_j, edge_attr):
        eta = torch.sigmoid(self.E(F.relu(edge_attr)))
        return eta * self.V(x_j)


class DTR_VBSC(nn.Module):
    """Dual-topology relational network (see module docstring)."""

    def __init__(self, nfeat, nhid, nclass, dropout,
                 num_fusions=4, num_gcn=2, edge_dim=4):
        super().__init__()
        self.dropout = dropout

        # Input projection shared by both branches.
        self.mlp = nn.Sequential(
            nn.Linear(nfeat, nhid),
            nn.ReLU(),
            nn.Linear(nhid, nhid),
        )

        # Local branch: stack of ring-fusion layers (prev / self / next).
        self.fusions = nn.ModuleList([
            nn.ModuleDict({
                "prev": nn.Linear(nhid, nhid, bias=False),
                "self": nn.Linear(nhid, nhid, bias=True),
                "next": nn.Linear(nhid, nhid, bias=False),
            })
            for _ in range(num_fusions)
        ])

        # Context branch: edge-feature projection + GatedGCN stack.
        self.edge_proj = nn.Linear(edge_dim, nhid)
        self.gcs = nn.ModuleList([GatedGCNConv(nhid) for _ in range(num_gcn)])

        # Graph-level readouts.
        self.mlp1_mean = nn.Linear(nhid, 2 * nhid)
        self.mlp1_max = nn.Linear(nhid, 2 * nhid, bias=False)
        self.mlp1_out = nn.Sequential(
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * nhid, nhid))

        self.mlp2_mean = nn.Linear(nhid, 2 * nhid)
        self.mlp2_max = nn.Linear(nhid, 2 * nhid, bias=False)
        self.mlp2_out = nn.Sequential(
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * nhid, nhid))

        self.classifier = nn.Sequential(
            nn.Linear(nhid, nhid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(nhid, nclass),
        )

    def _pool_fuse(self, x, batch, mean_proj, max_proj, out_layer):
        """Mean/max pool each graph, combine, and project back to ``nhid``."""
        mean = global_mean_pool(x, batch)
        maxv = global_max_pool(x, batch)
        return out_layer(mean_proj(mean) + max_proj(maxv))

    def forward(self, x, ring_adj, batch, edge_index, edge_attr):
        # ---- shared input projection ----
        x1 = self.mlp(x)
        x = F.dropout(F.relu(x1), self.dropout, training=self.training)

        # ---- local branch: directed ring topology ----
        # A @ x   -> counter-clockwise successor ("next")
        # A.T @ x -> counter-clockwise predecessor ("prev")
        ring_adj_t = ring_adj.t()
        for fusion in self.fusions:
            next_agg = torch.sparse.mm(ring_adj, x)
            prev_agg = torch.sparse.mm(ring_adj_t, x)
            h = (fusion["prev"](prev_agg)
                 + fusion["self"](x)
                 + fusion["next"](next_agg))
            x1 = F.relu(h + x1)
            x = F.dropout(x1, self.dropout, training=self.training)
        x_local = self._pool_fuse(
            x, batch, self.mlp1_mean, self.mlp1_max, self.mlp1_out)

        # ---- context branch: Delaunay topology (GatedGCN) ----
        n = x.size(0)
        e = self.edge_proj(edge_attr)  # (E, nhid)
        # Append explicit self-loops with zero edge features.
        loop_index = torch.arange(n, device=x.device).unsqueeze(0).repeat(2, 1)
        ctx_edge_index = torch.cat([edge_index, loop_index], dim=1)
        e = torch.cat([e, x.new_zeros((n, x.size(1)))], dim=0)
        for gc in self.gcs:
            h = F.relu(gc(x, ctx_edge_index, e))
            h = F.dropout(h, self.dropout, training=self.training)
            x = h + x
        x_context = self._pool_fuse(
            x, batch, self.mlp2_mean, self.mlp2_max, self.mlp2_out)

        fused = x_local + x_context
        return F.log_softmax(self.classifier(fused), dim=1)
