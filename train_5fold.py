"""Train DTR-VBSC with 5-fold cross-validation.

Usage
-----
    1. Build the dataset once::

        python preprocess.py

    2. Train and evaluate::

        python train_5fold.py
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import KFold
from tqdm import tqdm

from model import DTR_VBSC
from utils import load_data

METRICS = ["ACC", "PREC", "REC", "F1", "KAPPA"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(spec):
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def compute_metrics(y_true, y_pred):
    return {
        "ACC": accuracy_score(y_true, y_pred),
        "PREC": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "REC": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "KAPPA": cohen_kappa_score(y_true, y_pred),
    }


def train_one_fold(model, data, train_idx, test_idx, epochs, lr, device):
    features = data["features"]
    labels = data["labels"]
    batch = data["batch"]
    ring_adj = data["ring_adj"]
    edge_index = data["edge_index"]
    edge_attr = data["edge_attr"]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()

    best_acc = -1.0
    best_metrics = None

    pbar = tqdm(range(epochs), desc="Fold")
    for _ in pbar:
        model.train()
        optimizer.zero_grad()
        out = model(features, ring_adj, batch, edge_index, edge_attr)
        loss = criterion(out[train_idx], labels[train_idx])
        loss.backward()
        optimizer.step()

        # Evaluate with a fresh forward pass (no dropout).
        model.eval()
        with torch.no_grad():
            out = model(features, ring_adj, batch, edge_index, edge_attr)
        pred = out[test_idx].argmax(1).cpu().numpy()
        true = labels[test_idx].cpu().numpy()
        acc = float((pred == true).mean())
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_metrics = compute_metrics(true, pred)

    return best_metrics


def write_results(path, fold_metrics):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{'Metric':>6} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}\n")
        for k in METRICS:
            arr = np.array([m[k] for m in fold_metrics])
            f.write(f"{k:>6} {arr.mean():>10.6f} {arr.std(ddof=1):>10.6f} "
                    f"{arr.min():>10.6f} {arr.max():>10.6f}\n")
        f.write("\nPer-fold metrics:\n")
        for i, m in enumerate(fold_metrics):
            f.write(f"Fold {i}: "
                    + ", ".join(f"{k}={v:.4f}" for k, v in m.items()) + "\n")
    print(f"\nResults written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Train DTR-VBSC (5-fold CV).")
    parser.add_argument("--pkl", default="data/myself_37_500.pkl")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--nhid", type=int, default=128)
    parser.add_argument("--num-fusions", type=int, default=4)
    parser.add_argument("--num-gcn", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="results.txt")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)

    data = load_data(args.pkl)
    for key in ("features", "labels", "batch", "ring_adj",
                "edge_index", "edge_attr"):
        data[key] = data[key].to(device)

    nfeat, nclass = data["nfeat"], data["nclass"]
    num_graphs = data["labels"].size(0)

    print(f"[data] graphs={num_graphs} nodes={data['features'].size(0)} "
          f"nfeat={nfeat} nclass={nclass} "
          f"edges={data['edge_index'].size(1)} device={device}")

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []

    for fold, (tr, te) in enumerate(kf.split(np.arange(num_graphs))):
        train_idx = torch.as_tensor(tr, dtype=torch.long, device=device)
        test_idx = torch.as_tensor(te, dtype=torch.long, device=device)

        model = DTR_VBSC(
            nfeat=nfeat, nhid=args.nhid, nclass=nclass, dropout=args.dropout,
            num_fusions=args.num_fusions, num_gcn=args.num_gcn,
            edge_dim=data["edge_attr"].size(1),
        ).to(device)

        metrics = train_one_fold(
            model, data, train_idx, test_idx, args.epochs, args.lr, device)
        fold_metrics.append(metrics)
        print(f"Fold {fold}: "
              + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    print("\n" + "=" * 56)
    print(f"{'Metric':>6} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    for k in METRICS:
        arr = np.array([m[k] for m in fold_metrics])
        print(f"{k:>6} {arr.mean():>10.6f} {arr.std(ddof=1):>10.6f} "
              f"{arr.min():>10.6f} {arr.max():>10.6f}")

    if args.out:
        write_results(args.out, fold_metrics)


if __name__ == "__main__":
    main()
