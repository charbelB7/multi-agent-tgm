"""
Node-level prediction on OASIS temporal graph data.

Predicts static node properties (behavior type, MBTI, activity level) from
accumulated interaction patterns using a snapshot-based GCN. This is uniquely
possible with OASIS because real datasets lack ground-truth agent archetypes.

Task formulation
----------------
Labels are *static* (a user's behavior_type never changes). The question is:
do the temporal interaction patterns accumulated up to time T reveal a user's
archetype? We test three increasing-evidence settings:

  - train snapshot  : edges up to 70% of time span
  - val snapshot    : edges up to 85% of time span
  - test snapshot   : all edges

A GCN is trained to classify nodes in the train subgraph; we evaluate on nodes
visible in val/test. This is semi-supervised node classification on a graph
whose structure grows over time.

Usage:
    python scripts/evaluate_node_pred.py --data data/processed/oasis_tgm.pt
    python scripts/evaluate_node_pred.py --data data/processed/oasis_tgm.pt --label-type mbti
    python scripts/evaluate_node_pred.py --data data/processed/oasis_tgm.pt --label-type activity --epochs 50
    python scripts/evaluate_node_pred.py --data data/processed/oasis_tgm.pt --methods gcn mlp --runs 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def build_snapshot(edge_time, edge_src, edge_dst, t_max: float, num_nodes: int, device):
    """Build a PyG-style edge_index from all edges up to t_max."""
    mask = edge_time <= t_max
    src = edge_src[mask]
    dst = edge_dst[mask]
    # Undirected: add both directions
    edge_index = torch.stack([
        torch.cat([src, dst]),
        torch.cat([dst, src]),
    ], dim=0).to(device)
    # Nodes that appear in this snapshot
    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[src] = True
    node_mask[dst] = True
    return edge_index, node_mask


def prepare_data(data_path: str, label_type: str, device: str):
    """Load OASIS .pt file and return everything needed for node prediction."""
    saved = torch.load(data_path, weights_only=False)
    dgdata = saved["dgdata"]
    node_labels_dict = saved.get("node_labels")

    if node_labels_dict is None:
        print("ERROR: node_labels not found in .pt file.")
        print("Re-run: python scripts/oasis_to_tgm.py --db-path <db>")
        sys.exit(1)

    valid_types = ["behavior_type", "mbti", "primary_topic", "activity"]
    if label_type not in valid_types:
        print(f"ERROR: --label-type must be one of {valid_types}")
        sys.exit(1)

    labels = node_labels_dict[label_type].to(device)
    class_names = node_labels_dict.get(f"_{label_type}_names", [])
    num_classes = int(labels.max().item()) + 1

    # Static node features
    node_x = dgdata.static_node_x
    if node_x is None:
        node_x = torch.zeros(dgdata.num_nodes, 8)
    node_x = node_x.to(device)

    # Edge data
    edge_mask = dgdata.edge_mask
    times = dgdata.time[edge_mask].float()
    edge_index_full = dgdata.edge_index  # [N_edges, 2]
    edge_src = edge_index_full[:, 0].to(device)
    edge_dst = edge_index_full[:, 1].to(device)
    times = times.to(device)

    t_min, t_max = times.min().item(), times.max().item()
    t_span = t_max - t_min

    # Snapshot cutoffs: 70 / 85 / 100 % of time span
    t_train = t_min + 0.70 * t_span
    t_val   = t_min + 0.85 * t_span
    t_test  = t_max

    snapshots = {}
    for split_name, t_cut in [("train", t_train), ("val", t_val), ("test", t_test)]:
        ei, node_mask = build_snapshot(times, edge_src, edge_dst, t_cut,
                                       dgdata.num_nodes, device)
        snapshots[split_name] = {"edge_index": ei, "node_mask": node_mask}

    print(f"\nLabel type       : {label_type}")
    print(f"Num classes      : {num_classes}")
    if class_names:
        counts = torch.bincount(labels, minlength=num_classes)
        for i, (name, c) in enumerate(zip(class_names, counts.tolist())):
            print(f"  class {i} '{name}': {c} nodes")
    print(f"Train snapshot   : {snapshots['train']['node_mask'].sum().item()} nodes visible")
    print(f"Val snapshot     : {snapshots['val']['node_mask'].sum().item()} nodes visible")
    print(f"Test snapshot    : {snapshots['test']['node_mask'].sum().item()} nodes visible")

    return {
        "node_x": node_x,
        "labels": labels,
        "snapshots": snapshots,
        "num_nodes": dgdata.num_nodes,
        "num_classes": num_classes,
        "class_names": class_names,
        "node_feat_dim": node_x.shape[1],
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class GCNNodeClassifier(nn.Module):
    """Two-layer GCN for node classification."""

    def __init__(self, in_channels: int, hidden: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.head = nn.Linear(hidden, num_classes)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return self.head(x)


class SAGENodeClassifier(nn.Module):
    """GraphSAGE for node classification — better on sparse/evolving graphs."""

    def __init__(self, in_channels: int, hidden: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.conv1 = SAGEConv(in_channels, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.head = nn.Linear(hidden, num_classes)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return self.head(x)


class MLPNodeClassifier(nn.Module):
    """MLP baseline — ignores graph structure, uses only static features."""

    def __init__(self, in_channels: int, hidden: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.net(x)


MODEL_REGISTRY = {
    "gcn":  GCNNodeClassifier,
    "sage": SAGENodeClassifier,
    "mlp":  MLPNodeClassifier,
}

ALL_METHODS = list(MODEL_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> dict:
    preds = logits[mask].argmax(dim=-1).cpu().numpy()
    true = labels[mask].cpu().numpy()
    acc = float(accuracy_score(true, preds))
    f1_macro = float(f1_score(true, preds, average="macro", zero_division=0))
    f1_weighted = float(f1_score(true, preds, average="weighted", zero_division=0))
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}


def run_method(method_name: str, data: dict, args) -> dict:
    print(f"\n--- {method_name.upper()} ---")
    device = args.device
    node_x = data["node_x"]
    labels = data["labels"]
    snapshots = data["snapshots"]
    num_classes = data["num_classes"]

    train_snap = snapshots["train"]
    val_snap   = snapshots["val"]
    test_snap  = snapshots["test"]

    # Train on train snapshot; val/test use progressively more edges
    train_ei = train_snap["edge_index"]
    val_ei   = val_snap["edge_index"]
    test_ei  = test_snap["edge_index"]
    train_mask = train_snap["node_mask"]
    val_mask   = val_snap["node_mask"]
    test_mask  = test_snap["node_mask"]

    ModelClass = MODEL_REGISTRY[method_name]
    model = ModelClass(
        in_channels=data["node_feat_dim"],
        hidden=args.hidden,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_f1 = 0.0
    best_val_metrics: dict = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(node_x, train_ei)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        opt.step()
        scheduler.step()

        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(node_x, val_ei)
            val_m = compute_metrics(val_logits, labels, val_mask)
            if val_m["f1_macro"] >= best_val_f1:
                best_val_f1 = val_m["f1_macro"]
                best_val_metrics = val_m
                # Cache best model state
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if args.verbose:
                print(f"  Epoch {epoch:3d}: loss={loss.item():.4f}  "
                      f"val_acc={val_m['accuracy']:.4f}  val_f1={val_m['f1_macro']:.4f}")

    # Test with best model
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(node_x, test_ei)
    test_m = compute_metrics(test_logits, labels, test_mask)

    print(f"  Best val  → acc={best_val_metrics.get('accuracy', 0):.4f}  "
          f"F1-macro={best_val_metrics.get('f1_macro', 0):.4f}  "
          f"F1-w={best_val_metrics.get('f1_weighted', 0):.4f}")
    print(f"  Test      → acc={test_m['accuracy']:.4f}  "
          f"F1-macro={test_m['f1_macro']:.4f}  "
          f"F1-w={test_m['f1_weighted']:.4f}")

    return {
        **{f"val_{k}": v for k, v in best_val_metrics.items()},
        **{f"test_{k}": v for k, v in test_m.items()},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    set_seed(args.seed)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Data not found at {data_path}")
        print("Run: python scripts/oasis_to_tgm.py --db-path <db>")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    data = prepare_data(str(data_path), args.label_type, args.device)

    methods = args.methods or ALL_METHODS
    run_results: dict[str, list[dict]] = {m: [] for m in methods}

    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n====== Run {run}/{args.runs} (seed={args.seed + run - 1}) ======")
            set_seed(args.seed + run - 1)

        for method in methods:
            t0 = time.time()
            res = run_method(method, data, args)
            res["time_seconds"] = round(time.time() - t0, 2)
            run_results[method].append(res)

    # Average over runs
    all_results: dict = {}
    for method, runs in run_results.items():
        if not runs:
            continue
        if len(runs) == 1:
            all_results[method] = runs[0]
        else:
            avg: dict = {}
            for key in runs[0]:
                vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
                if vals:
                    avg[key] = float(np.mean(vals))
                    avg[f"{key}_std"] = float(np.std(vals))
            all_results[method] = avg

    # Save results
    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    label_slug = args.label_type.replace("_", "-")
    out_path = results_dir / f"oasis_node_pred_{label_slug}_results.json"
    payload = {
        "label_type": args.label_type,
        "class_names": data["class_names"],
        "num_classes": data["num_classes"],
        "results": all_results,
    }
    with open(str(out_path), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    # Summary table
    print(f"\n=== Summary: node prediction ({args.label_type}) ===")
    header = (
        f"  {'Method':8s}  {'Val Acc':>8}  {'Val F1-mac':>10}  "
        f"{'Test Acc':>8}  {'Test F1-mac':>10}  {'Time':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        std_str = f"±{res.get('test_f1_macro_std', 0):.3f}" if "test_f1_macro_std" in res else ""
        print(
            f"  {method:8s}  "
            f"{res.get('val_accuracy', 0):8.4f}  "
            f"{res.get('val_f1_macro', 0):10.4f}  "
            f"{res.get('test_accuracy', 0):8.4f}  "
            f"{res.get('test_f1_macro', 0):10.4f}{std_str:8s}  "
            f"{res.get('time_seconds', 0):6.1f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Node-level prediction on OASIS temporal graph data"
    )
    parser.add_argument(
        "--data", type=str, default="data/processed/oasis_tgm.pt",
        help="Path to OASIS TGM data (.pt file)",
    )
    parser.add_argument(
        "--label-type", type=str, default="behavior_type",
        choices=["behavior_type", "mbti", "primary_topic", "activity"],
        help=(
            "Node label to predict: "
            "behavior_type (6-class agent archetype), "
            "mbti (16-class personality), "
            "primary_topic (15-class topic), "
            "activity (3-class low/mid/high)"
        ),
    )
    parser.add_argument(
        "--methods", nargs="+", default=None, choices=ALL_METHODS,
        help=f"Models to run (default: all). Choices: {ALL_METHODS}",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--wd", type=float, default=5e-4,
                        help="Weight decay (L2 regularisation)")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of independent runs for mean±std reporting")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-epoch training progress")
    args = parser.parse_args()
    main(args)
