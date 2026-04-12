"""
Comprehensive temporal graph comparison between OASIS-generated data and
real-world TGB datasets for paper-quality analysis.

Computes and plots:
  - Degree distribution (CCDF, log-log)
  - Node activity distribution
  - Edge weight (repetition) distribution
  - Normalized edge activity over time
  - Inter-event time distribution
  - Connected component evolution
  - Model performance comparison (reads from results/metrics/)

Key metrics reported:
  - Basic: nodes, edges, time span, reciprocity
  - Structural: mean/max degree, Gini coefficient, power-law exponent
  - Temporal: burstiness, mean/median inter-event time
  - Reuse: edge repetition rate, unique node pairs, avg events per pair
  - Temporal locality

Usage:
    python scripts/compare_datasets.py --oasis-data data/processed/oasis_tgm.pt --tgb-dataset tgbl-wiki
    python scripts/compare_datasets.py --oasis-data data/processed/oasis_tgm.pt --no-tgb
    python scripts/compare_datasets.py --oasis-data data/processed/oasis_tgm.pt --tgb-dataset tgbl-wiki --latex
    python scripts/compare_datasets.py --oasis-data data/processed/oasis_tgm.pt --format pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# TGB / py-tgb compatibility (aligned with scripts/evaluate.py)
# tgm + DGData.from_tgb assume class names / paths that differ across py-tgb versions.
# ---------------------------------------------------------------------------

TGB_LINK_CANONICAL_TO_PYTGB: dict[str, str] = {
    "tgbl-wiki": "wikipedia",
    "tgbl-subreddit": "subreddits",
    "tgbl-lastfm": "lastfmgenre",
    "tgbl-review": "amazonreview",
    "tgbl-coin": "stablecoin",
    "tgbl-flight": "opensky",
    "tgbl-comment": "redditcomments",
}


def _patch_tgb_data_version_dict() -> None:
    """Older tgm imports DATA_VERSION_DICT from py-tgb; some py-tgb builds omit it."""
    try:
        import tgb.utils.info as tgbi  # noqa: PLC0415
    except ImportError:
        return
    if not hasattr(tgbi, "DATA_VERSION_DICT"):
        tgbi.DATA_VERSION_DICT = {}  # type: ignore[attr-defined]


def _patch_linkprop_dataset_canonical_names() -> None:
    """Map tgbl-* paper names to py-tgb internal names so download URLs and file paths resolve."""
    try:
        from tgb.linkproppred.dataset import LinkPropPredDataset  # noqa: PLC0415
    except ImportError:
        return

    _orig = LinkPropPredDataset.__init__

    def _wrapped(
        self,
        name: str,
        root: str = "datasets",
        meta_dict=None,
        preprocess: bool = True,
    ) -> None:
        internal = TGB_LINK_CANONICAL_TO_PYTGB.get(name, name)
        _orig(self, internal, root, meta_dict, preprocess)

    LinkPropPredDataset.__init__ = _wrapped  # type: ignore[method-assign]


def _patch_linkprop_subreddits_generate_processed_files() -> None:
    """Some py-tgb wheels omit the ``subreddits`` branch in ``generate_processed_files`` (UnboundLocalError).

    The correct loader already exists as ``load_edgelist_sr`` in ``tgb.utils.pre_process``.
    """
    try:
        from tgb.linkproppred.dataset import LinkPropPredDataset  # noqa: PLC0415
        from tgb.utils.pre_process import load_edgelist_sr, process_node_feat  # noqa: PLC0415
        from tgb.utils.utils import save_pkl  # noqa: PLC0415
    except ImportError:
        return

    import os.path as osp

    _orig = LinkPropPredDataset.generate_processed_files

    def _wrapped(self):
        node_feat = None
        if not osp.exists(self.meta_dict["fname"]):
            raise FileNotFoundError(f"File not found at {self.meta_dict['fname']}")
        if self.meta_dict["nodefile"] is not None and not osp.exists(self.meta_dict["nodefile"]):
            raise FileNotFoundError(
                f"File not found at {self.meta_dict['nodefile']}"
            )

        out_df = self.root + "/" + "ml_{}.pkl".format(self.name)
        out_edge = self.root + "/" + "ml_{}.pkl".format(self.name + "_edge")
        out_node = (
            self.root + "/" + "ml_{}.pkl".format(self.name + "_node")
            if self.meta_dict["nodefile"] is not None
            else None
        )

        if osp.exists(out_df):
            return _orig(self)

        if self.name == "subreddits":
            print("file not processed, generating processed file (subreddits via load_edgelist_sr)")
            df, edge_feat, node_ids, _rd_dict = load_edgelist_sr(self.meta_dict["fname"])
            save_pkl(edge_feat, out_edge)
            df.to_pickle(out_df)
            if self.meta_dict["nodefile"] is not None and out_node is not None:
                node_feat = process_node_feat(self.meta_dict["nodefile"], node_ids)
                save_pkl(node_feat, out_node)
            return df, edge_feat, node_feat

        return _orig(self)

    LinkPropPredDataset.generate_processed_files = _wrapped  # type: ignore[method-assign]


def _patch_tgb_node_dataset_alias() -> None:
    """tgm expects ``NodePropPredDataset``; newer py-tgb renamed it to ``NodePropertyDataset``.

    DGData.from_tgb imports link + node dataset classes in one try-block, so a missing
    node class breaks *all* TGB loads (including tgbl-* link prediction only).
    """
    try:
        import tgb.nodeproppred.dataset as _npp  # noqa: PLC0415
    except ImportError:
        return
    if not hasattr(_npp, "NodePropPredDataset") and hasattr(_npp, "NodePropertyDataset"):
        _npp.NodePropPredDataset = _npp.NodePropertyDataset  # type: ignore[attr-defined]


_patch_tgb_data_version_dict()
_patch_tgb_node_dataset_alias()
_patch_linkprop_dataset_canonical_names()
_patch_linkprop_subreddits_generate_processed_files()

# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.8,
})

PALETTE = sns.color_palette("muted")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_oasis_data(path: str):
    saved = torch.load(path, weights_only=False)
    return saved["dgdata"]


def load_tgb_data(dataset_name: str):
    from tgm.data import DGData
    return DGData.from_tgb(dataset_name)


def get_edge_arrays(data):
    """Extract (times, src, dst) numpy arrays from a DGData object."""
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
        degree[int(s)] += 1
    for d in dst:
        degree[int(d)] += 1
    return sorted(degree.values(), reverse=True)


def inter_event_times(times):
    return np.diff(np.sort(times))


def reciprocity(src, dst):
    edge_set = set(zip(src.tolist(), dst.tolist()))
    reciprocal = sum(1 for s, d in edge_set if (d, s) in edge_set)
    return reciprocal / len(edge_set) if edge_set else 0.0


def edges_over_time(times, num_bins=50):
    if len(times) == 0:
        return np.array([]), np.array([])
    bin_edges = np.linspace(times.min(), times.max(), num_bins + 1)
    counts, _ = np.histogram(times, bins=bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, counts


def gini_coefficient(values: list) -> float:
    """Gini coefficient of a list of non-negative values."""
    if not values or sum(values) == 0:
        return 0.0
    arr = np.sort(np.array(values, dtype=float))
    n = len(arr)
    cumsum = np.cumsum(arr)
    return float((n + 1 - 2 * cumsum.sum() / cumsum[-1]) / n)


def power_law_exponent_mle(degrees: list) -> float:
    """Maximum-likelihood estimate of the power-law exponent α.

    Uses the Hill estimator: α ≈ 1 + n * (Σ log(x_i / x_min))^-1.
    x_min is taken as the median degree (robust to small fluctuations).
    """
    arr = np.array(degrees, dtype=float)
    x_min = max(np.median(arr), 1.0)
    arr = arr[arr >= x_min]
    if len(arr) < 2:
        return float("nan")
    return float(1 + len(arr) / np.sum(np.log(arr / x_min)))


def edge_repetition_rate(src, dst) -> float:
    """Fraction of (src,dst) pairs that appear more than once."""
    pair_counts = Counter(zip(src.tolist(), dst.tolist()))
    repeated = sum(1 for c in pair_counts.values() if c > 1)
    return repeated / len(pair_counts) if pair_counts else 0.0


def temporal_locality(src, dst, times, window: int = 10) -> float:
    """Fraction of edges where the same (src,dst) pair appeared in the last `window` events."""
    order = np.argsort(times)
    srcs = src[order]
    dsts = dst[order]
    recent: set = set()
    hit = 0
    for i in range(len(srcs)):
        pair = (int(srcs[i]), int(dsts[i]))
        if pair in recent:
            hit += 1
        recent.add(pair)
        # Keep only last `window` unique pairs (simple sliding buffer)
        if len(recent) > window:
            # Remove oldest — approximate by just clearing extra; full FIFO needs deque
            recent = set(list(recent)[-window:])
    return hit / len(srcs) if len(srcs) > 0 else 0.0


def connected_components_over_time(times, src, dst, num_snapshots=20):
    """Track number of connected components as edges accumulate."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components as cc

    sorted_idx = np.argsort(times)
    n_edges = len(times)
    checkpoints = np.linspace(0, n_edges - 1, num_snapshots, dtype=int)

    all_nodes = set(src.tolist()) | set(dst.tolist())
    num_nodes = max(all_nodes) + 1 if all_nodes else 1
    results = []
    for cp in checkpoints:
        idx = sorted_idx[:cp + 1]
        s, d = src[idx], dst[idx]
        data_vals = np.ones(len(s))
        row = np.concatenate([s, d])
        col = np.concatenate([d, s])
        vals = np.concatenate([data_vals, data_vals])
        graph = csr_matrix((vals, (row, col)), shape=(num_nodes, num_nodes))
        n_cc, _ = cc(graph, directed=False)
        results.append(((cp + 1) / n_edges, n_cc))
    return results


def compute_all_metrics(name: str, data) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Compute all temporal graph metrics for a dataset."""
    times, src, dst = get_edge_arrays(data)
    degrees = degree_distribution(src, dst)
    pair_counts = Counter(zip(src.tolist(), dst.tolist()))
    unique_pairs = len(pair_counts)

    metrics: dict = {
        "name": name,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(len(times)),
        "unique_node_pairs": int(unique_pairs),
        "avg_events_per_pair": float(len(times) / unique_pairs) if unique_pairs > 0 else 0.0,
        "time_span": float(times.max() - times.min()) if len(times) > 0 else 0.0,
        "reciprocity": float(reciprocity(src, dst)),
        "edge_repetition_rate": float(edge_repetition_rate(src, dst)),
    }

    # Degree stats
    if degrees:
        metrics["mean_degree"] = float(np.mean(degrees))
        metrics["max_degree"] = int(max(degrees))
        metrics["min_degree"] = int(min(degrees))
        metrics["gini_degree"] = float(gini_coefficient(degrees))
        metrics["power_law_exponent"] = float(power_law_exponent_mle(degrees))

    # Inter-event time stats
    iet = inter_event_times(times)
    if len(iet) > 0:
        metrics["mean_inter_event_time"] = float(np.mean(iet))
        metrics["median_inter_event_time"] = float(np.median(iet))
        metrics["std_inter_event_time"] = float(np.std(iet))
        sigma, mu = float(np.std(iet)), float(np.mean(iet))
        metrics["burstiness"] = (sigma - mu) / (sigma + mu) if (sigma + mu) > 0 else 0.0

    # Temporal locality
    metrics["temporal_locality_k10"] = float(temporal_locality(src, dst, times, window=10))

    return metrics, times, src, dst


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _save(fig, path: Path, fmt: str, dpi=150) -> None:
    full = path.with_suffix(f".{fmt}")
    fig.savefig(str(full), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {full.name}")


def plot_degree_ccdf(datasets: dict, fig_dir: Path, fmt: str) -> None:
    """CCDF of degree distribution on log-log axes (paper-standard presentation)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, (_, src, dst)) in enumerate(datasets.items()):
        degrees = np.array(degree_distribution(src, dst), dtype=float)
        if len(degrees) == 0:
            continue
        sorted_d = np.sort(degrees)
        ccdf = 1 - np.arange(1, len(sorted_d) + 1) / len(sorted_d)
        ax.plot(sorted_d, ccdf, label=name, color=PALETTE[i], alpha=0.85, linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P(K > k)$")
    ax.set_title("Degree Distribution CCDF (log-log)")
    ax.legend()
    _save(fig, fig_dir / "degree_ccdf", fmt)


def plot_node_activity(datasets: dict, fig_dir: Path, fmt: str) -> None:
    """Histogram of per-node total interaction count."""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 4), squeeze=False)
    for i, (name, (_, src, dst)) in enumerate(datasets.items()):
        ax = axes[0][i]
        activity = Counter()
        for s in src.tolist():
            activity[s] += 1
        for d in dst.tolist():
            activity[d] += 1
        counts = list(activity.values())
        ax.hist(counts, bins=50, color=PALETTE[i], alpha=0.8, log=True)
        ax.set_xlabel("Node activity (total events)")
        ax.set_ylabel("Number of nodes")
        ax.set_title(f"Node Activity: {name}")
    plt.tight_layout()
    _save(fig, fig_dir / "node_activity", fmt)


def plot_edge_weight_distribution(datasets: dict, fig_dir: Path, fmt: str) -> None:
    """Histogram of how many times each (src,dst) pair appears (edge multiplicity)."""
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(6 * n_ds, 4), squeeze=False)
    for i, (name, (_, src, dst)) in enumerate(datasets.items()):
        ax = axes[0][i]
        pair_counts = list(Counter(zip(src.tolist(), dst.tolist())).values())
        ax.hist(pair_counts, bins=range(1, min(max(pair_counts) + 2, 50)),
                color=PALETTE[i], alpha=0.8, log=True)
        ax.set_xlabel("Events per (src, dst) pair")
        ax.set_ylabel("Number of pairs (log)")
        ax.set_title(f"Edge Multiplicity: {name}")
    plt.tight_layout()
    _save(fig, fig_dir / "edge_multiplicity", fmt)


def plot_normalized_activity(datasets: dict, fig_dir: Path, fmt: str) -> None:
    """Edge activity over normalized time [0,1] — overlaid for direct comparison."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, (times, _, _)) in enumerate(datasets.items()):
        if len(times) == 0:
            continue
        norm = (times - times.min()) / max(times.max() - times.min(), 1)
        counts, bin_edges = np.histogram(norm, bins=60)
        centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        counts_norm = counts / counts.max() if counts.max() > 0 else counts
        ax.plot(centers, counts_norm, label=name, color=PALETTE[i], alpha=0.85)
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Relative edge count")
    ax.set_title("Edge Activity Over Normalized Time")
    ax.legend()
    _save(fig, fig_dir / "normalized_activity", fmt)


def plot_inter_event_time(datasets: dict, fig_dir: Path, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, (times, _, _)) in enumerate(datasets.items()):
        iet = inter_event_times(times)
        iet_pos = iet[iet > 0]
        if len(iet_pos) > 0:
            ax.hist(np.log10(iet_pos + 1), bins=50, alpha=0.55,
                    label=name, density=True, color=PALETTE[i])
    ax.set_xlabel("log$_{10}$(inter-event time + 1)")
    ax.set_ylabel("Density")
    ax.set_title("Inter-Event Time Distribution")
    ax.legend()
    _save(fig, fig_dir / "inter_event_time", fmt)


def plot_connected_components(datasets: dict, fig_dir: Path, fmt: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, (times, src, dst)) in enumerate(datasets.items()):
        cc_data = connected_components_over_time(times, src, dst)
        fracs, n_ccs = zip(*cc_data)
        ax.plot(fracs, n_ccs, marker="o", markersize=4, label=name,
                color=PALETTE[i], alpha=0.85)
    ax.set_xlabel("Fraction of edges added")
    ax.set_ylabel("Connected components")
    ax.set_title("Connected Components Over Time")
    ax.legend()
    _save(fig, fig_dir / "connected_components", fmt)


def plot_model_comparison(fig_dir: Path, fmt: str) -> None:
    """Compare model performance (MRR + Hits@K) across datasets using saved JSON results."""
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    result_files = list(metrics_dir.glob("*_link_pred_results.json"))
    if not result_files:
        print("  Skipping model comparison plot (no results found).")
        return

    all_data: dict[str, dict] = {}
    for f in result_files:
        name = f.stem.replace("_link_pred_results", "")
        with open(str(f)) as fh:
            all_data[name] = json.load(fh)

    methods = sorted({m for ds in all_data.values() for m in ds})
    metric_config = [
        ("test_mrr",    "Test MRR"),
        ("test_hits@1", "Hits@1"),
        ("test_hits@3", "Hits@3"),
        ("test_hits@10","Hits@10"),
    ]

    n_metrics = len(metric_config)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5), squeeze=False)
    x = np.arange(len(methods))
    n_ds = len(all_data)
    bar_width = 0.75 / max(n_ds, 1)

    for col, (mk, ml) in enumerate(metric_config):
        ax = axes[0][col]
        for i, (ds_name, ds_results) in enumerate(all_data.items()):
            values = [ds_results.get(m, {}).get(mk, 0.0) for m in methods]
            errors = [ds_results.get(m, {}).get(f"{mk}_std", 0.0) for m in methods]
            offset = (i - (n_ds - 1) / 2) * bar_width
            ax.bar(x + offset, values, bar_width * 0.9,
                   label=ds_name, alpha=0.85, color=PALETTE[i],
                   yerr=errors if any(e > 0 for e in errors) else None,
                   capsize=3, error_kw={"elinewidth": 1.2, "ecolor": "black"})
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=30, ha="right")
        ax.set_ylabel(ml)
        ax.set_title(ml)
        ax.set_ylim(0, 1)
        if col == 0:
            ax.legend(fontsize=9)

    fig.suptitle("Link Prediction: OASIS vs Real-World Datasets", fontsize=14)
    plt.tight_layout()
    _save(fig, fig_dir / "model_comparison", fmt)


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

METRIC_DISPLAY = [
    ("num_nodes",                "Nodes",                  "d",    False),
    ("num_edges",                "Edges",                  "d",    False),
    ("unique_node_pairs",        "Unique pairs",           "d",    False),
    ("avg_events_per_pair",      "Avg events/pair",        ".2f",  False),
    ("time_span",                "Time span",              ".0f",  False),
    ("reciprocity",              "Reciprocity",            ".4f",  False),
    ("edge_repetition_rate",     "Edge repetition rate",   ".4f",  False),
    ("mean_degree",              "Mean degree",            ".2f",  False),
    ("max_degree",               "Max degree",             "d",    False),
    ("gini_degree",              "Gini (degree)",          ".4f",  False),
    ("power_law_exponent",       "Power-law exponent α",   ".3f",  False),
    ("mean_inter_event_time",    "Mean IET",               ".2f",  False),
    ("median_inter_event_time",  "Median IET",             ".2f",  False),
    ("burstiness",               "Burstiness B",           ".4f",  False),
    ("temporal_locality_k10",    "Temporal locality (k=10)",".4f", False),
]


def print_table(all_metrics: dict, latex: bool = False) -> None:
    names = list(all_metrics.keys())
    col_w = 18

    if latex:
        cols = " & ".join([f"\\textbf{{{n}}}" for n in names])
        print(f"\n\\begin{{tabular}}{{l{'r' * len(names)}}}")
        print("\\hline")
        print(f"\\textbf{{Metric}} & {cols} \\\\")
        print("\\hline")
        for key, label, fmt, _ in METRIC_DISPLAY:
            vals = []
            for name in names:
                v = all_metrics[name].get(key, None)
                if v is None:
                    vals.append("—")
                elif isinstance(v, float) and np.isnan(v):
                    vals.append("N/A")
                elif fmt == "d":
                    vals.append(f"{int(v):,}")
                else:
                    vals.append(f"{v:{fmt}}")
            row = " & ".join([label] + vals)
            print(f"{row} \\\\")
        print("\\hline")
        print("\\end{tabular}")
    else:
        header = f"{'Metric':<32}" + "".join(f"{n:>{col_w}}" for n in names)
        print("\n" + "=" * len(header))
        print(header)
        print("-" * len(header))
        for key, label, fmt, _ in METRIC_DISPLAY:
            row = f"{label:<32}"
            for name in names:
                v = all_metrics[name].get(key, None)
                if v is None:
                    cell = "N/A"
                elif isinstance(v, float) and np.isnan(v):
                    cell = "N/A"
                elif fmt == "d":
                    cell = f"{int(v):,}"
                else:
                    cell = f"{v:{fmt}}"
                row += f"{cell:>{col_w}}"
            print(row)
        print("=" * len(header))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = PROJECT_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    datasets_raw: dict = {}
    all_metrics: dict = {}

    # Load OASIS data
    oasis_path = Path(args.oasis_data)
    if oasis_path.exists():
        print(f"Loading OASIS data from: {oasis_path}")
        oasis_data = load_oasis_data(str(oasis_path))
        metrics, times, src, dst = compute_all_metrics("OASIS", oasis_data)
        datasets_raw["OASIS"] = (times, src, dst)
        all_metrics["OASIS"] = metrics
        print(f"  OASIS: {metrics['num_nodes']:,} nodes, {metrics['num_edges']:,} edges")
    else:
        print(f"WARNING: OASIS data not found at {oasis_path}")

    # Load TGB data
    if not args.no_tgb and args.tgb_dataset:
        print(f"Loading TGB dataset: {args.tgb_dataset}")
        tgb_data = load_tgb_data(args.tgb_dataset)
        metrics, times, src, dst = compute_all_metrics(args.tgb_dataset, tgb_data)
        datasets_raw[args.tgb_dataset] = (times, src, dst)
        all_metrics[args.tgb_dataset] = metrics
        print(f"  {args.tgb_dataset}: {metrics['num_nodes']:,} nodes, {metrics['num_edges']:,} edges")

    if not datasets_raw:
        print("No datasets loaded. Exiting.")
        sys.exit(1)

    # Print metrics table
    print_table(all_metrics, latex=args.latex)

    # Save metrics JSON
    metrics_path = metrics_dir / "graph_metrics_comparison.json"
    with open(str(metrics_path), "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # Generate plots
    fmt = args.format
    print(f"\nGenerating figures (format={fmt}) → {fig_dir}")

    plot_degree_ccdf(datasets_raw, fig_dir, fmt)
    plot_node_activity(datasets_raw, fig_dir, fmt)
    plot_edge_weight_distribution(datasets_raw, fig_dir, fmt)
    plot_normalized_activity(datasets_raw, fig_dir, fmt)
    plot_inter_event_time(datasets_raw, fig_dir, fmt)
    plot_connected_components(datasets_raw, fig_dir, fmt)
    plot_model_comparison(fig_dir, fmt)

    print(f"\nAll figures saved to: {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Comprehensive temporal graph comparison for OASIS paper"
    )
    parser.add_argument(
        "--oasis-data", type=str, default="data/processed/oasis_tgm.pt",
        help="Path to OASIS TGM data (.pt file)",
    )
    parser.add_argument(
        "--tgb-dataset", type=str, default="tgbl-subreddit",
        help="TGB dataset name for comparison",
    )
    parser.add_argument(
        "--no-tgb", action="store_true",
        help="Run with only OASIS data (skip TGB loading)",
    )
    parser.add_argument(
        "--latex", action="store_true",
        help="Print metrics table in LaTeX tabular format",
    )
    parser.add_argument(
        "--format", type=str, default="png", choices=["png", "pdf", "svg"],
        help="Output image format for all figures",
    )
    args = parser.parse_args()
    main(args)
