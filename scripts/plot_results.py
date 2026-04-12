"""
Publication-quality visualization of TGL link-prediction results.

Reads all *_link_pred_results.json files from results/metrics/ and produces:
  - 2x2 summary figure (MRR, Hits@1, Hits@3, Hits@10) grouped by method/dataset
  - Per-dataset breakdown figures
  - Cross-dataset comparison heatmap
  - Optional: side-by-side val vs test MRR comparison

Results JSON format (from ``scripts/evaluate.py`` link-pred):
  {
    "method_name": {
      "val_mrr": ..., "test_mrr": ...,
      "test_hits@1": ..., "test_hits@3": ..., "test_hits@10": ...,
      ["test_mrr_std": ..., ...]   <- optional, from multi-run
    }
  }

Usage:
    python scripts/plot_results.py
    python scripts/plot_results.py --datasets oasis tgbl-wiki --methods edgebank tgat gcn
    python scripts/plot_results.py --format pdf --out-dir results/figures
    python scripts/plot_results.py --val-vs-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------

FONT_SIZE_TITLE = 13
FONT_SIZE_LABEL = 11
FONT_SIZE_TICK = 10
FONT_SIZE_LEGEND = 10

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.size": FONT_SIZE_LABEL,
    "axes.titlesize": FONT_SIZE_TITLE,
    "axes.labelsize": FONT_SIZE_LABEL,
    "xtick.labelsize": FONT_SIZE_TICK,
    "ytick.labelsize": FONT_SIZE_TICK,
    "legend.fontsize": FONT_SIZE_LEGEND,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.8,
})

PALETTE = sns.color_palette("muted")

# Display names for datasets
DATASET_LABELS = {
    "oasis": "OASIS (ours)",
    "tgbl-wiki": "tgbl-wiki",
    "tgbl-subreddit": "tgbl-subreddit",
    "tgbl-comment": "tgbl-comment",
    "tgbl-enron": "tgbl-enron",
    "tgbl-uci": "tgbl-uci",
    "tgbl-review": "tgbl-review",
    "tgbl-coin": "tgbl-coin",
    "tgbl-flight": "tgbl-flight",
    "tgbl-lastfm": "tgbl-lastfm",
}

METHOD_LABELS = {
    "edgebank": "EdgeBank",
    "tgat": "TGAT",
    "gcn": "GCN",
}

METRIC_CONFIG = [
    ("test_mrr",    "Test MRR"),
    ("test_hits@1", "Hits@1"),
    ("test_hits@3", "Hits@3"),
    ("test_hits@10","Hits@10"),
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _result_json_files(results_path: Path) -> list[Path]:
    """Paths to result JSONs: either a single ``*_link_pred_results.json`` file or all such files in a directory."""
    if results_path.is_file():
        name = results_path.name
        if name.endswith("_link_pred_results.json"):
            return [results_path]
        print(
            f"ERROR: --results-dir must be a directory or a file named *_link_pred_results.json, "
            f"got file: {results_path}"
        )
        return []
    if results_path.is_dir():
        return sorted(results_path.glob("*_link_pred_results.json"))
    return []


def load_all_results(results_path: Path, dataset_filter=None, method_filter=None):
    """Load *_link_pred_results.json file(s). Returns dict[dataset -> dict[method -> metrics]]."""
    all_data: dict[str, dict] = {}
    for f in _result_json_files(results_path):
        ds_name = f.stem.replace("_link_pred_results", "")
        if dataset_filter and ds_name not in dataset_filter:
            continue
        with open(str(f)) as fh:
            raw = json.load(fh)
        filtered = {}
        for method, metrics in raw.items():
            if method_filter and method not in method_filter:
                continue
            filtered[method] = metrics
        if filtered:
            all_data[ds_name] = filtered
    return all_data


def pretty_ds(name: str) -> str:
    return DATASET_LABELS.get(name, name)


def pretty_method(name: str) -> str:
    return METHOD_LABELS.get(name, name)


# ---------------------------------------------------------------------------
# Figure 1: 2x2 summary — all datasets × all methods, one panel per metric
# ---------------------------------------------------------------------------

def plot_summary_grid(all_data: dict, out_dir: Path, fmt: str) -> None:
    """2×2 grid: each panel is one metric, bars grouped by method, hue=dataset."""
    datasets = list(all_data.keys())
    methods_all = sorted({m for ds in all_data.values() for m in ds})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
    axes = axes.flatten()

    x = np.arange(len(methods_all))
    n_ds = len(datasets)
    bar_width = 0.75 / max(n_ds, 1)
    colors = PALETTE[:n_ds]

    for col, (metric_key, metric_label) in enumerate(METRIC_CONFIG):
        ax = axes[col]
        handles = []
        for i, ds_name in enumerate(datasets):
            ds_results = all_data[ds_name]
            values, errors = [], []
            for method in methods_all:
                mres = ds_results.get(method, {})
                val = mres.get(metric_key, 0.0)
                err = mres.get(f"{metric_key}_std", 0.0)
                values.append(val)
                errors.append(err)
            offset = (i - (n_ds - 1) / 2) * bar_width
            bars = ax.bar(
                x + offset, values,
                bar_width * 0.92,
                label=pretty_ds(ds_name),
                color=colors[i],
                alpha=0.85,
                yerr=errors if any(e > 0 for e in errors) else None,
                capsize=3,
                error_kw={"elinewidth": 1.2, "ecolor": "black"},
            )
            handles.append(bars)

        ax.set_xticks(x)
        ax.set_xticklabels([pretty_method(m) for m in methods_all], rotation=30, ha="right")
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.set_ylim(bottom=0)

    # Shared legend
    legend_labels = [pretty_ds(ds) for ds in datasets]
    legend_patches = [
        mpl.patches.Patch(color=colors[i], alpha=0.85, label=legend_labels[i])
        for i in range(n_ds)
    ]
    fig.legend(
        legend_patches, legend_labels,
        loc="lower center", ncol=min(n_ds, 4),
        frameon=True, bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle("Link Prediction Benchmark: OASIS vs Real-World TGB Datasets",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = out_dir / f"summary_grid.{fmt}"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 2: Per-dataset breakdown — one figure per dataset
# ---------------------------------------------------------------------------

def plot_per_dataset(all_data: dict, out_dir: Path, fmt: str) -> None:
    """For each dataset: 4-panel figure (one per metric), bars = methods."""
    for ds_name, ds_results in all_data.items():
        methods = list(ds_results.keys())
        x = np.arange(len(methods))
        colors = PALETTE[:len(methods)]

        fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=False)
        for col, (metric_key, metric_label) in enumerate(METRIC_CONFIG):
            ax = axes[col]
            values = [ds_results[m].get(metric_key, 0.0) for m in methods]
            errors = [ds_results[m].get(f"{metric_key}_std", 0.0) for m in methods]
            ax.bar(
                x, values, 0.6,
                color=colors[:len(methods)],
                alpha=0.85,
                yerr=errors if any(e > 0 for e in errors) else None,
                capsize=4,
                error_kw={"elinewidth": 1.2, "ecolor": "black"},
            )
            for i, (v, e) in enumerate(zip(values, errors)):
                label = f"{v:.3f}"
                if e > 0:
                    label += f"\n±{e:.3f}"
                ax.text(i, v + max(errors) * 0.05 + 0.002, label,
                        ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels([pretty_method(m) for m in methods], rotation=30, ha="right")
            ax.set_ylabel(metric_label)
            ax.set_title(metric_label)
            ax.set_ylim(bottom=0)

        fig.suptitle(f"Link Prediction: {pretty_ds(ds_name)}", fontsize=14)
        plt.tight_layout()
        out_path = out_dir / f"per_dataset_{ds_name}.{fmt}"
        plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 3: Cross-dataset heatmap — method × dataset, value = Test MRR
# ---------------------------------------------------------------------------

def plot_heatmap(all_data: dict, out_dir: Path, fmt: str) -> None:
    """Heatmap: rows = methods, columns = datasets, cell = Test MRR."""
    datasets = list(all_data.keys())
    methods_all = sorted({m for ds in all_data.values() for m in ds})

    matrix = np.zeros((len(methods_all), len(datasets)))
    for j, ds_name in enumerate(datasets):
        for i, method in enumerate(methods_all):
            matrix[i, j] = all_data[ds_name].get(method, {}).get("test_mrr", 0.0)

    fig, ax = plt.subplots(figsize=(max(4, len(datasets) * 1.8), max(3, len(methods_all) * 0.9)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=matrix.max() or 1)

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([pretty_ds(ds) for ds in datasets], rotation=30, ha="right")
    ax.set_yticks(range(len(methods_all)))
    ax.set_yticklabels([pretty_method(m) for m in methods_all])

    for i in range(len(methods_all)):
        for j in range(len(datasets)):
            val = matrix[i, j]
            color = "white" if val > 0.5 * matrix.max() else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, color=color, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test MRR", fontsize=FONT_SIZE_LABEL)
    ax.set_title("Test MRR Heatmap: Methods × Datasets", fontsize=FONT_SIZE_TITLE)
    plt.tight_layout()
    out_path = out_dir / f"heatmap_mrr.{fmt}"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 4: Val vs Test MRR comparison (optional)
# ---------------------------------------------------------------------------

def plot_val_vs_test(all_data: dict, out_dir: Path, fmt: str) -> None:
    """Scatter / grouped bar showing val MRR vs test MRR for each method × dataset."""
    datasets = list(all_data.keys())
    methods_all = sorted({m for ds in all_data.values() for m in ds})
    n_methods = len(methods_all)

    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds_name in zip(axes, datasets):
        ds_results = all_data[ds_name]
        x = np.arange(n_methods)
        val_vals = [ds_results.get(m, {}).get("val_mrr", 0.0) for m in methods_all]
        test_vals = [ds_results.get(m, {}).get("test_mrr", 0.0) for m in methods_all]
        w = 0.35
        ax.bar(x - w / 2, val_vals, w, label="Val MRR", color=PALETTE[0], alpha=0.85)
        ax.bar(x + w / 2, test_vals, w, label="Test MRR", color=PALETTE[1], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([pretty_method(m) for m in methods_all], rotation=30, ha="right")
        ax.set_title(pretty_ds(ds_name))
        ax.set_ylabel("MRR")
        ax.set_ylim(bottom=0)
        if ax is axes[0]:
            ax.legend()

    fig.suptitle("Validation vs Test MRR", fontsize=FONT_SIZE_TITLE)
    plt.tight_layout()
    out_path = out_dir / f"val_vs_test_mrr.{fmt}"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Figure 5: Hits@K progression (H@1, H@3, H@10) line chart per dataset
# ---------------------------------------------------------------------------

def plot_hits_progression(all_data: dict, out_dir: Path, fmt: str) -> None:
    """For each dataset: line chart of Hits@K across methods."""
    ks = [1, 3, 10]
    hit_keys = [f"test_hits@{k}" for k in ks]

    for ds_name, ds_results in all_data.items():
        methods = list(ds_results.keys())
        colors = PALETTE[:len(methods)]

        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.array(ks)
        for i, method in enumerate(methods):
            mres = ds_results[method]
            y = [mres.get(hk, 0.0) for hk in hit_keys]
            err = [mres.get(f"{hk}_std", 0.0) for hk in hit_keys]
            ax.plot(x, y, marker="o", label=pretty_method(method),
                    color=colors[i], linewidth=2)
            if any(e > 0 for e in err):
                ax.fill_between(x,
                                [yi - ei for yi, ei in zip(y, err)],
                                [yi + ei for yi, ei in zip(y, err)],
                                alpha=0.2, color=colors[i])
        ax.set_xticks(ks)
        ax.set_xticklabels([f"Hits@{k}" for k in ks])
        ax.set_ylabel("Score")
        ax.set_title(f"Hits@K Progression: {pretty_ds(ds_name)}")
        ax.set_ylim(bottom=0)
        ax.legend()
        plt.tight_layout()
        out_path = out_dir / f"hits_progression_{ds_name}.{fmt}"
        plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Console table
# ---------------------------------------------------------------------------

def print_table(all_data: dict) -> None:
    datasets = list(all_data.keys())
    methods_all = sorted({m for ds in all_data.values() for m in ds})
    metric_keys = [mk for mk, _ in METRIC_CONFIG]

    col_w = 10
    header = f"{'Dataset':<20} {'Method':<12}" + "".join(
        f"{ml:>{col_w}}" for _, ml in METRIC_CONFIG
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for ds_name in datasets:
        for method in methods_all:
            mres = all_data[ds_name].get(method, {})
            if not mres:
                continue
            row = f"{pretty_ds(ds_name):<20} {pretty_method(method):<12}"
            for mk in metric_keys:
                v = mres.get(mk, 0.0)
                s = mres.get(f"{mk}_std", 0.0)
                cell = f"{v:.4f}" if s == 0 else f"{v:.4f}±{s:.3f}"
                row += f"{cell:>{col_w}}"
            print(row)
    print("=" * len(header))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.exists():
        print(f"ERROR: results path not found: {results_dir}")
        sys.exit(1)

    dataset_filter = set(args.datasets) if args.datasets else None
    method_filter = set(args.methods) if args.methods else None

    all_data = load_all_results(results_dir, dataset_filter, method_filter)

    if not all_data:
        print(
            "No result files found. Expected a directory containing *_link_pred_results.json "
            "(default: results/metrics/) or pass one such file. "
            "Generate them with: python scripts/evaluate.py link-pred ..."
        )
        sys.exit(1)

    print(f"Loaded results for datasets: {list(all_data.keys())}")
    print_table(all_data)

    print(f"\nGenerating figures (format={args.format}) -> {out_dir}")

    plot_summary_grid(all_data, out_dir, args.format)
    plot_per_dataset(all_data, out_dir, args.format)
    plot_heatmap(all_data, out_dir, args.format)
    plot_hits_progression(all_data, out_dir, args.format)

    if args.val_vs_test:
        plot_val_vs_test(all_data, out_dir, args.format)

    print(f"\nAll figures saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot TGL link-prediction results for the paper"
    )
    parser.add_argument(
        "--results-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "metrics"),
        metavar="PATH",
        help="Directory with *_link_pred_results.json files, or a single *_link_pred_results.json file",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "figures"),
        help="Output directory for figures",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Filter datasets by name (default: all found)",
    )
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="Filter methods (default: all found)",
    )
    parser.add_argument(
        "--format", type=str, default="png", choices=["png", "pdf", "svg"],
        help="Output image format",
    )
    parser.add_argument(
        "--val-vs-test", action="store_true",
        help="Also produce a val vs test MRR comparison figure",
    )
    args = parser.parse_args()
    main(args)
