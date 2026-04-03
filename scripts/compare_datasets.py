"""
Compare temporal graph properties between OASIS-generated data and
a real-world TGB dataset (e.g. tgbl-wiki).

Computes and plots:
  - Degree distribution
  - Edge count over time
  - Inter-event time distribution
  - Reciprocity
  - Connected component evolution
  - Model performance comparison (reads from results/metrics/)

Usage:
    python scripts/compare_datasets.py --oasis-data data/processed/oasis_tgm.pt --tgb-dataset tgbl-wiki
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

sns.set_theme(style="whitegrid", palette="muted")


def load_oasis_data(path: str):
    saved = torch.load(path, weights_only=False)
    data = saved["dgdata"]
    return data


def load_tgb_data(dataset_name: str):
    from tgm.data import DGData
    data = DGData.from_tgb(dataset_name)
    return data


def get_edge_arrays(data):
    """Extract edge arrays from DGData object."""
    mask = data.edge_mask
    times = data.time[mask].numpy()
    src = data.edge_index[:, 0].numpy()
    dst = data.edge_index[:, 1].numpy()
    return times, src, dst


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def degree_distribution(src, dst):
    degree = Counter()
    for s in src:
        degree[s] += 1
    for d in dst:
        degree[d] += 1
    return sorted(degree.values(), reverse=True)


def inter_event_times(times):
    sorted_t = np.sort(times)
    return np.diff(sorted_t)


def reciprocity(src, dst):
    """Fraction of directed edges (u,v) where (v,u) also exists."""
    edge_set = set(zip(src, dst))
    reciprocal = sum(1 for s, d in edge_set if (d, s) in edge_set)
    return reciprocal / len(edge_set) if edge_set else 0.0


def edges_over_time(times, num_bins=50):
    if len(times) == 0:
        return np.array([]), np.array([])
    bin_edges = np.linspace(times.min(), times.max(), num_bins + 1)
    counts, _ = np.histogram(times, bins=bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, counts


def connected_components_over_time(times, src, dst, num_snapshots=20):
    """Track number of connected components as edges accumulate."""
    sorted_idx = np.argsort(times)
    n_edges = len(times)
    checkpoints = np.linspace(0, n_edges - 1, num_snapshots, dtype=int)

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components as cc

    results = []
    all_nodes = set(src) | set(dst)
    num_nodes = max(all_nodes) + 1 if all_nodes else 1

    for cp in checkpoints:
        idx = sorted_idx[:cp + 1]
        s, d = src[idx], dst[idx]
        data = np.ones(len(s))
        # Undirected
        row = np.concatenate([s, d])
        col = np.concatenate([d, s])
        vals = np.concatenate([data, data])
        graph = csr_matrix((vals, (row, col)), shape=(num_nodes, num_nodes))
        n_cc, _ = cc(graph, directed=False)
        frac = (cp + 1) / n_edges
        results.append((frac, n_cc))

    return results


def compute_all_metrics(name, data):
    """Compute all temporal graph metrics for a dataset."""
    times, src, dst = get_edge_arrays(data)
    metrics = {
        "name": name,
        "num_nodes": data.num_nodes,
        "num_edges": len(times),
        "time_span": float(times.max() - times.min()) if len(times) > 0 else 0,
        "reciprocity": reciprocity(src, dst),
    }

    iet = inter_event_times(times)
    if len(iet) > 0:
        metrics["mean_inter_event_time"] = float(np.mean(iet))
        metrics["median_inter_event_time"] = float(np.median(iet))
        metrics["std_inter_event_time"] = float(np.std(iet))
        metrics["burstiness"] = (
            (float(np.std(iet)) - float(np.mean(iet)))
            / (float(np.std(iet)) + float(np.mean(iet)))
            if (float(np.std(iet)) + float(np.mean(iet))) > 0 else 0
        )

    degrees = degree_distribution(src, dst)
    if degrees:
        metrics["mean_degree"] = float(np.mean(degrees))
        metrics["max_degree"] = int(max(degrees))
        metrics["min_degree"] = int(min(degrees))

    return metrics, times, src, dst


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_degree_distributions(datasets, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (_, src, dst) in datasets.items():
        degrees = degree_distribution(src, dst)
        ax.plot(range(1, len(degrees) + 1), degrees, label=name, alpha=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Node rank")
    ax.set_ylabel("Degree")
    ax.set_title("Degree Distribution (log-log)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(fig_dir / "degree_distribution.png"), dpi=150)
    plt.close()
    print("  Saved degree_distribution.png")


def plot_edges_over_time(datasets, fig_dir):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4),
                              squeeze=False)
    for i, (name, (times, _, _)) in enumerate(datasets.items()):
        ax = axes[0][i]
        centers, counts = edges_over_time(times)
        ax.bar(range(len(counts)), counts, alpha=0.7)
        ax.set_xlabel("Time bin")
        ax.set_ylabel("Edge count")
        ax.set_title(f"Edges Over Time: {name}")
    plt.tight_layout()
    plt.savefig(str(fig_dir / "edges_over_time.png"), dpi=150)
    plt.close()
    print("  Saved edges_over_time.png")


def plot_inter_event_time(datasets, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (times, _, _) in datasets.items():
        iet = inter_event_times(times)
        if len(iet) > 0:
            iet_clipped = iet[iet > 0]
            if len(iet_clipped) > 0:
                ax.hist(np.log10(iet_clipped + 1), bins=50, alpha=0.5, label=name, density=True)
    ax.set_xlabel("log10(inter-event time + 1)")
    ax.set_ylabel("Density")
    ax.set_title("Inter-Event Time Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(fig_dir / "inter_event_time.png"), dpi=150)
    plt.close()
    print("  Saved inter_event_time.png")


def plot_connected_components(datasets, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (times, src, dst) in datasets.items():
        cc_data = connected_components_over_time(times, src, dst)
        fracs, n_ccs = zip(*cc_data)
        ax.plot(fracs, n_ccs, marker="o", label=name, alpha=0.8)
    ax.set_xlabel("Fraction of edges added")
    ax.set_ylabel("Number of connected components")
    ax.set_title("Connected Components Over Time")
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(fig_dir / "connected_components.png"), dpi=150)
    plt.close()
    print("  Saved connected_components.png")


def plot_model_comparison(fig_dir):
    """Compare model performance across datasets using saved results (MRR + Hits@K)."""
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    result_files = list(metrics_dir.glob("*_link_pred_results.json"))
    if len(result_files) < 1:
        print("  Skipping model comparison plot (no results found).")
        return

    all_data = {}
    for f in result_files:
        with open(str(f)) as fh:
            name = f.stem.replace("_link_pred_results", "")
            all_data[name] = json.load(fh)

    methods = set()
    for dataset_results in all_data.values():
        methods.update(dataset_results.keys())
    methods = sorted(methods)

    metric_keys = [
        ("test_mrr", "Test MRR"),
        ("test_hits@1", "Hits@1"),
        ("test_hits@3", "Hits@3"),
        ("test_hits@10", "Hits@10"),
    ]

    fig, axes = plt.subplots(1, len(metric_keys), figsize=(5 * len(metric_keys), 5),
                              squeeze=False)

    for col, (metric_key, metric_label) in enumerate(metric_keys):
        ax = axes[0][col]
        x = np.arange(len(methods))
        width = 0.8 / max(len(all_data), 1)

        for i, (ds_name, ds_results) in enumerate(all_data.items()):
            values = []
            for m in methods:
                method_res = ds_results.get(m, {})
                # Handle both flat keys (test_mrr) and nested keys (test)
                val = method_res.get(metric_key, method_res.get("test", 0))
                values.append(val)
            ax.bar(x + i * width, values, width, label=ds_name, alpha=0.8)

        ax.set_xticks(x + width * (len(all_data) - 1) / 2)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1)

    plt.suptitle("Link Prediction: OASIS vs Real-World", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(str(fig_dir / "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved model_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    datasets_raw = {}
    all_metrics = {}

    # Load OASIS data
    if args.oasis_data and Path(args.oasis_data).exists():
        print(f"Loading OASIS data from: {args.oasis_data}")
        oasis_data = load_oasis_data(args.oasis_data)
        metrics, times, src, dst = compute_all_metrics("OASIS", oasis_data)
        datasets_raw["OASIS"] = (times, src, dst)
        all_metrics["OASIS"] = metrics
        print(f"  OASIS: {metrics['num_nodes']} nodes, {metrics['num_edges']} edges")
    else:
        print(f"WARNING: OASIS data not found at {args.oasis_data}")

    # Load TGB data
    if args.tgb_dataset:
        print(f"Loading TGB dataset: {args.tgb_dataset}")
        tgb_data = load_tgb_data(args.tgb_dataset)
        metrics, times, src, dst = compute_all_metrics(args.tgb_dataset, tgb_data)
        datasets_raw[args.tgb_dataset] = (times, src, dst)
        all_metrics[args.tgb_dataset] = metrics
        print(f"  {args.tgb_dataset}: {metrics['num_nodes']} nodes, {metrics['num_edges']} edges")

    if not datasets_raw:
        print("No datasets loaded. Exiting.")
        sys.exit(1)

    # Print metrics table
    print("\n=== Temporal Graph Metrics ===")
    print(f"{'Metric':<30} ", end="")
    for name in all_metrics:
        print(f"{name:>15}", end="")
    print()
    print("-" * (30 + 15 * len(all_metrics)))

    all_keys = set()
    for m in all_metrics.values():
        all_keys.update(m.keys())
    all_keys.discard("name")

    for key in sorted(all_keys):
        print(f"{key:<30} ", end="")
        for name in all_metrics:
            val = all_metrics[name].get(key, "N/A")
            if isinstance(val, float):
                print(f"{val:>15.4f}", end="")
            else:
                print(f"{val:>15}", end="")
        print()

    # Save metrics
    metrics_path = metrics_dir / "graph_metrics_comparison.json"
    with open(str(metrics_path), "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # Generate plots
    print("\nGenerating plots...")
    if len(datasets_raw) >= 1:
        plot_degree_distributions(datasets_raw, fig_dir)
        plot_edges_over_time(datasets_raw, fig_dir)
        plot_inter_event_time(datasets_raw, fig_dir)
        plot_connected_components(datasets_raw, fig_dir)
    plot_model_comparison(fig_dir)

    print(f"\nAll figures saved to: {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare OASIS vs real-world TG data")
    parser.add_argument(
        "--oasis-data", type=str, default="data/processed/oasis_tgm.pt",
        help="Path to OASIS TGM data",
    )
    parser.add_argument(
        "--tgb-dataset", type=str, default="tgbl-wiki",
        help="TGB dataset name for comparison",
    )
    args = parser.parse_args()
    main(args)
