"""Preprocess the raw ESRI JSON into a pickle for DTR-VBSC training.

Reads ``data/myself_37_500_FeaturesToJSON.json`` and writes
``data/myself_37_500.pkl``.

Each building polygon contributes two complementary topologies over its
vertices plus one rotation- and scale-invariant feature vector per vertex.

Topologies
----------
ring_adj
    Directed ring adjacency of shape ``(N, N)``. ``ring_adj[i, j] = 1`` iff
    ``j`` is the counter-clockwise successor ("next") of vertex ``i``. Its
    transpose ``ring_adj.T`` therefore points to the counter-clockwise
    predecessor ("prev") of each vertex. Every ring is normalized to
    counter-clockwise order first, so "next"/"prev" are consistent across all
    polygons.
delaunay_adj
    Undirected adjacency (stored symmetrically) of the Delaunay triangulation
    of each polygon. It encodes long-range spatial context.

Vertex features
---------------
For vertex ``i`` with predecessor ``p`` and successor ``n``::

    vec_in  = p_i - p_p                 # incoming edge
    vec_out = p_n - p_i                 # outgoing edge
    rho_in  = ||vec_in||  / perimeter
    rho_out = ||vec_out|| / perimeter
    delta   = angle(vec_in -> vec_out)  # signed turning angle

    feature = [rho_in, rho_out, cos(delta), sin(delta)]

Pickle layout
-------------
    feature_list   : (N, 4) float32 vertex features
    graph_id_list  : (N,)   int64 graph id of each vertex (0 .. G-1, contiguous)
    ring_adj       : scipy.sparse.coo_matrix (N, N) int8, directed
    delaunay_adj   : scipy.sparse.coo_matrix (N, N) int8, undirected
    labels         : (G,)   int64 class id of each graph (0 .. nclass-1)
    label_to_id    : dict   original string label -> integer class id
    num_classes    : int
"""

import json
import math
import os
import pickle

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import Delaunay


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
JSON_PATH = os.path.join("data", "myself_37_500_FeaturesToJSON.json")
PKL_PATH = os.path.join("data", "myself_37_500.pkl")

# Use the ``round`` attribute as the perimeter when True; otherwise compute the
# perimeter from the vertex coordinates. Falls back to the geometric perimeter
# whenever the attribute is missing or zero.
USE_ROUND_FIELD = True

# Fixed 37-class ordering (matches the original dataset).
LABELS = [
    "++", "?", "E", "ES", "F", "G", "H", "HH", "I", "IC", "IU", "J", "K", "L",
    "O", "S", "T", "TC", "TL", "U", "W", "X", "Y", "Z", "f", "h", "hE",
    "丂", "上", "卫", "土", "屮", "广", "弓", "斤", "王", "飞",
]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def signed_area(ring):
    """Signed area of a polygon (shoelace formula); positive = counter-clockwise."""
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(ring):
    """Return ``ring`` in counter-clockwise order, reversing it if needed."""
    return ring[::-1].copy() if signed_area(ring) < 0.0 else ring


def perimeter_of(ring):
    """Euclidean perimeter of a closed ring (first vertex not repeated)."""
    diff = np.diff(np.vstack([ring, ring[:1]]), axis=0)
    return float(np.sum(np.linalg.norm(diff, axis=1)))


def load_json(json_path):
    """Load geometries, perimeters and labels from the ESRI JSON.

    Returns
    -------
    geometries : list of np.ndarray (n_i, 2) float64, counter-clockwise
    perimeters : list of float or None
    labels     : list of int
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    geometries, perimeters, labels = [], [], []
    for feature in data["features"]:
        attrs = feature["attributes"]
        ring = feature["geometry"]["rings"][0]

        # Drop the repeated closing vertex.
        if len(ring) >= 2 and ring[0] == ring[-1]:
            ring = ring[:-1]
        if len(ring) < 3:  # cannot form a closed polygon
            continue

        name = attrs.get("label")
        if name not in LABEL_TO_ID:
            raise KeyError(
                f"Unknown label {name!r}; add it to LABELS in preprocess.py"
            )

        geometries.append(ensure_ccw(np.asarray(ring, dtype=np.float64)))
        perimeters.append(attrs.get("round"))
        labels.append(LABEL_TO_ID[name])

    return geometries, perimeters, labels


# ---------------------------------------------------------------------------
# Ring topology (directed) + vertex features
# ---------------------------------------------------------------------------
def build_ring_adj_and_features(geometries, perimeters, use_round_field):
    """Build the directed ring adjacency and the per-vertex features.

    Returns
    -------
    feature_list  : list of [rho_in, rho_out, cos_delta, sin_delta]
    graph_id_list : list of graph id per vertex
    ring_adj      : scipy.sparse.coo_matrix (N, N), directed
    num_nodes     : int
    """
    feature_list, graph_id_list = [], []
    rows, cols, data = [], [], []
    offset = 0

    for graph_id, ring in enumerate(geometries):
        n = len(ring)
        perimeter = perimeters[graph_id] if use_round_field else None
        if perimeter is None or perimeter == 0:
            perimeter = perimeter_of(ring)
        perimeter = float(perimeter)

        indices = np.arange(offset, offset + n)
        offset += n
        graph_id_list.extend([graph_id] * n)

        for i in range(n):
            cur = int(indices[i])
            nxt = int(indices[(i + 1) % n])

            # Directed edge: current vertex -> counter-clockwise successor.
            rows.append(cur)
            cols.append(nxt)
            data.append(1)

            p_prev = ring[(i - 1) % n]
            p_cur = ring[i]
            p_next = ring[(i + 1) % n]

            vec_in = p_cur - p_prev
            vec_out = p_next - p_cur
            rho_in = float(np.linalg.norm(vec_in)) / perimeter
            rho_out = float(np.linalg.norm(vec_out)) / perimeter
            ang_in = math.atan2(vec_in[1], vec_in[0])
            ang_out = math.atan2(vec_out[1], vec_out[0])
            delta = ang_out - ang_in

            feature_list.append([rho_in, rho_out, math.cos(delta), math.sin(delta)])

    ring_adj = coo_matrix(
        (data, (rows, cols)), shape=(offset, offset), dtype=np.int8
    )
    return feature_list, graph_id_list, ring_adj, offset


# ---------------------------------------------------------------------------
# Delaunay context topology (undirected)
# ---------------------------------------------------------------------------
def build_delaunay_adj(geometries):
    """Build the undirected Delaunay adjacency for each polygon.

    Edges are stored symmetrically (``u -> v`` and ``v -> u``), matching the
    directed edge-index representation consumed by the context branch.
    """
    rows, cols, data = [], [], []
    offset = 0

    for ring in geometries:
        n = len(ring)

        try:
            tri = Delaunay(ring)
        except Exception as exc:  # degenerate polygons
            print(f"[warn] Delaunay failed for a polygon: {exc}")
            offset += n
            continue

        edge_set = set()
        for simplex in tri.simplices:
            a, b, c = int(simplex[0]), int(simplex[1]), int(simplex[2])
            for u, v in ((a, b), (b, c), (a, c)):
                if u > v:
                    u, v = v, u
                edge_set.add((u, v))

        for u, v in edge_set:
            gu, gv = offset + u, offset + v
            rows.append(gu)
            cols.append(gv)
            data.append(1)
            rows.append(gv)
            cols.append(gu)
            data.append(1)

        offset += n

    return coo_matrix((data, (rows, cols)), shape=(offset, offset), dtype=np.int8)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    os.makedirs(os.path.dirname(PKL_PATH) or ".", exist_ok=True)

    geometries, perimeters, labels = load_json(JSON_PATH)

    feature_list, graph_id_list, ring_adj, num_nodes = build_ring_adj_and_features(
        geometries, perimeters, USE_ROUND_FIELD
    )
    delaunay_adj = build_delaunay_adj(geometries)

    assert ring_adj.shape == delaunay_adj.shape == (num_nodes, num_nodes)

    result = {
        "feature_list": feature_list,
        "graph_id_list": graph_id_list,
        "ring_adj": ring_adj,
        "delaunay_adj": delaunay_adj,
        "labels": labels,
        "label_to_id": LABEL_TO_ID,
        "num_classes": len(LABELS),
    }

    with open(PKL_PATH, "wb") as f:
        pickle.dump(result, f)

    print(f"nodes            : {num_nodes}")
    print(f"graphs           : {len(labels)}")
    print(f"classes          : {len(LABELS)}")
    print(f"ring_adj nnz     : {ring_adj.nnz}  (one directed edge per vertex)")
    print(f"delaunay_adj nnz : {delaunay_adj.nnz}")
    print(f"saved            : {PKL_PATH}")


if __name__ == "__main__":
    main()
