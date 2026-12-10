# DTR-VBSC

**A Dual-Topology Relational Network for Vector Building Shape Classification**

A graph neural network for classifying vector building footprints (polygons)
by shape. Each building polygon is modeled as a graph over its vertices, and
the model fuses two complementary topologies of that graph.

## Overview

Every vertex of a building polygon carries a 4-dimensional rotation- and
scale-invariant feature `[rho_in, rho_out, cos(delta), sin(delta)]`, where
`rho_in` / `rho_out` are the normalized incoming/outgoing edge lengths and
`delta` is the signed turning angle. On top of these features the model builds
a graph-level embedding from two branches:

1. **Ring topology (local branch).** The polygon boundary is a directed cycle.
   A directed adjacency matrix `A` stores, for each vertex, its
   counter-clockwise successor. `A @ x` gathers the "next" vertex and
   `A.T @ x` gathers the "previous" vertex; a stack of linear fusion layers
   combines them with the vertex itself. Rings are normalized to
   counter-clockwise order during preprocessing so that "next"/"prev" are
   consistent across polygons.

2. **Delaunay topology (context branch).** A gated graph convolution
   (GatedGCN) runs over the Delaunay triangulation of the polygon, capturing
   long-range spatial context.

Each branch pools its node embeddings (mean and max) into a graph embedding;
the two graph embeddings are summed and fed to a shared classifier.

## Repository layout

```
DTR-VBSC/
├── preprocess.py       # JSON -> pickle (directed CCW ring adj + Delaunay adj + features)
├── model.py            # DTR_VBSC model definition
├── utils.py            # load the pickle and build tensors
├── train_5fold.py      # 5-fold cross-validation training
├── requirements.txt
├── data/
│   └── myself_37_500_FeaturesToJSON.json   # raw dataset (not committed, see below)
└── README.md
```

## Dataset

`myself_37_500_FeaturesToJSON.json` is an ESRI-JSON file containing 500
building polygons over 37 shape classes (roughly 270k vertices in total). The
relevant attributes are:

| field   | meaning                       |
|---------|-------------------------------|
| `label` | shape class (string)          |
| `round` | polygon perimeter (double)     |
| `rings` | polygon geometry (x, y pairs)  |

Place the raw JSON at `data/myself_37_500_FeaturesToJSON.json` (see
`data/README.md`). The generated pickle `data/myself_37_500.pkl` is produced by
`preprocess.py` and is ignored by git.

## Installation

```bash
pip install -r requirements.txt
```

`torch-geometric` must match your installed `torch` version; see the
[PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
if `pip` does not pick a compatible pair automatically.

## Usage

1. Build the dataset pickle:

   ```bash
   python preprocess.py
   ```

   This writes `data/myself_37_500.pkl`.

2. Train and evaluate with 5-fold cross-validation:

   ```bash
   python train_5fold.py
   ```

   Key options (run `python train_5fold.py --help` for the full list):

   | option            | default | meaning                        |
   |-------------------|---------|--------------------------------|
   | `--epochs`        | 3000    | epochs per fold                |
   | `--lr`            | 0.001   | learning rate                  |
   | `--nhid`          | 128     | hidden dimension               |
   | `--num-fusions`   | 4       | ring-fusion layers             |
   | `--num-gcn`       | 2       | GatedGCN layers                |
   | `--dropout`       | 0.5     | dropout probability            |
   | `--folds`         | 5       | number of CV folds             |
   | `--seed`          | 42      | random seed                    |
   | `--device`        | auto    | `auto`, `cpu`, `cuda`, `cuda:0`|

   Results (accuracy, macro precision/recall/F1, Cohen's kappa) are printed and
   saved to `results.txt` as mean/std/min/max over the folds.

## Requirements

- Python 3.8+
- PyTorch ≥ 1.13
- PyTorch Geometric ≥ 2.3
- NumPy, SciPy, scikit-learn, tqdm
