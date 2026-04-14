"""
Visualize the OASIS temporal interaction graph.

Loads the processed edge CSV and user profile JSON to produce:
  1. Aggregate interaction graph — nodes colored by behavior type,
     sized by degree, edges weighted by interaction count.
  2. Edge-type breakdown — four subplots showing each interaction type
     (follow / like / comment / repost) separately on the same layout.

Usage:
    python scripts/visualize_graph.py
    python scripts/visualize_graph.py --csv data/processed/oasis_tgm.csv \\
        --profiles data/reddit/user_data_150.json \\
        --out-dir results/figures --format png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EDGE_TYPE_NAMES = {0: "follow", 1: "like", 2: "comment", 3: "repost"}

BEHAVIOR_COLORS = {
    "lurker":        "#7fb3d3",
    "engager":       "#52be80",
    "active_poster": "#f39c12",
    "curator":       "#9b59b6",
    "socializer":    "#e74c3c",
    "provocateur":   "#1abc9c",
    "unknown":       "#bdc3c7",
}

EDGE_TYPE_COLORS = {
    0: "#2980b9",   # follow   – blue
    1: "#e74c3c",   # like     – red
    2: "#27ae60",   # comment  – green
    3: "#f39c12",   # repost   – orange
}


def load_profiles(profile_path: str) -> dict[int, dict]:
    """Return {1-indexed oasis_id -> profile_dict}."""
    path = Path(profile_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        profiles = json.load(f)
    return {i + 1: p for i, p in enumerate(profiles)}


def build_graph(edge_df: pd.DataFrame) -> nx.MultiDiGraph:
    """Build a weighted MultiDiGraph from the edge DataFrame."""
    G = nx.MultiDiGraph()
    for _, row in edge_df.iterrows():
        G.add_edge(int(row["src"]), int(row["dst"]), edge_type=int(row["edge_type"]))
    return G


def aggregate_graph(G: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel edges into a single weighted DiGraph."""
    A = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        if A.has_edge(u, v):
            A[u][v]["weight"] += 1
        else:
            A.add_edge(u, v, weight=1)
    A.add_nodes_from(G.nodes())
    return A


def node_attributes(
    G: nx.MultiDiGraph,
    profiles: dict[int, dict],
    node_map_inv: dict[int, int],
) -> tuple[list, list]:
    """Return (colors, sizes) aligned with G.nodes()."""
    colors, sizes = [], []
    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1

    for node in G.nodes():
        oasis_id = node_map_inv.get(node, node + 1)
        profile = profiles.get(oasis_id, {})
        bt = profile.get("behavior_type", "unknown")
        colors.append(BEHAVIOR_COLORS.get(bt, BEHAVIOR_COLORS["unknown"]))
        deg = degrees.get(node, 0)
        sizes.append(100 + 600 * (deg / max_deg))

    return colors, sizes


def compute_layout(A: nx.DiGraph, seed: int = 42) -> dict:
    return nx.spring_layout(A, k=2.5 / (len(A) ** 0.5), seed=seed, weight="weight")


# ---------------------------------------------------------------------------
# Figure 1: Aggregate interaction graph
# ---------------------------------------------------------------------------

def plot_aggregate(
    G: nx.MultiDiGraph,
    profiles: dict[int, dict],
    node_map_inv: dict[int, int],
    out_path: Path,
    fmt: str,
) -> None:
    A = aggregate_graph(G)
    pos = compute_layout(A)

    node_list = list(G.nodes())
    colors, sizes = node_attributes(G, profiles, node_map_inv)

    weights = np.array([A[u][v]["weight"] for u, v in A.edges()])
    max_w = weights.max() if len(weights) else 1
    edge_widths = 0.3 + 2.5 * (weights / max_w)
    edge_alphas = 0.15 + 0.45 * (weights / max_w)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor("#f8f9fa")
    fig.patch.set_facecolor("#f8f9fa")

    # Draw edges (color by most-common type for that pair)
    edge_colors = []
    for u, v in A.edges():
        type_counts: dict[int, int] = {}
        for _, _, d in G.edges(u, data=True):
            if _ == u:
                pass
        # count edge types between u and v
        counts: dict[int, int] = {}
        for etype in [d["edge_type"] for _, vv, d in G.out_edges(u, data=True) if vv == v]:
            counts[etype] = counts.get(etype, 0) + 1
        dominant = max(counts, key=counts.get) if counts else 0
        edge_colors.append(EDGE_TYPE_COLORS[dominant])

    for i, (u, v) in enumerate(A.edges()):
        nx.draw_networkx_edges(
            A, pos,
            edgelist=[(u, v)],
            ax=ax,
            width=float(edge_widths[i]),
            alpha=float(edge_alphas[i]),
            edge_color=edge_colors[i],
            arrows=True,
            arrowsize=6,
            connectionstyle="arc3,rad=0.08",
            node_size=sizes,
        )

    nx.draw_networkx_nodes(
        G, pos,
        nodelist=node_list,
        ax=ax,
        node_color=colors,
        node_size=sizes,
        linewidths=0.8,
        edgecolors="#444444",
    )

    # Node ID labels for small graphs
    if len(G) <= 50:
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#222222")

    # Behavior-type legend
    bt_patches = [
        mpatches.Patch(color=c, label=bt.replace("_", " ").title())
        for bt, c in BEHAVIOR_COLORS.items() if bt != "unknown"
    ]
    leg1 = ax.legend(
        handles=bt_patches, title="Behavior type",
        loc="upper left", framealpha=0.9, fontsize=9, title_fontsize=9,
    )
    ax.add_artist(leg1)

    # Edge-type legend
    et_patches = [
        mpatches.Patch(color=c, label=EDGE_TYPE_NAMES[et])
        for et, c in EDGE_TYPE_COLORS.items()
    ]
    ax.legend(
        handles=et_patches, title="Interaction type",
        loc="upper right", framealpha=0.9, fontsize=9, title_fontsize=9,
    )

    # Degree-size legend (representative sizes)
    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1
    for label, frac in [("low degree", 0.1), ("mid degree", 0.5), ("high degree", 1.0)]:
        ax.scatter([], [], s=100 + 600 * frac, c="#aaaaaa",
                   edgecolors="#444444", linewidths=0.8, label=label)
    ax.legend(
        *ax.get_legend_handles_labels(),
        title="Node degree", loc="lower right",
        framealpha=0.9, fontsize=9, title_fontsize=9,
        scatterpoints=1,
    )
    ax.add_artist(leg1)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    ax.set_title(
        f"OASIS Interaction Graph  ·  {n_nodes} users  ·  {n_edges:,} interactions",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Per-edge-type subplots
# ---------------------------------------------------------------------------

def plot_edge_types(
    G: nx.MultiDiGraph,
    profiles: dict[int, dict],
    node_map_inv: dict[int, int],
    out_path: Path,
    fmt: str,
) -> None:
    A_full = aggregate_graph(G)
    pos = compute_layout(A_full)

    colors, sizes = node_attributes(G, profiles, node_map_inv)
    node_list = list(G.nodes())

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.patch.set_facecolor("#f8f9fa")

    for ax, (etype, ename) in zip(axes.flat, EDGE_TYPE_NAMES.items()):
        ax.set_facecolor("#f8f9fa")
        sub_edges = [(u, v) for u, v, d in G.edges(data=True) if d["edge_type"] == etype]
        sub = nx.DiGraph()
        sub.add_nodes_from(G.nodes())
        for u, v in sub_edges:
            if sub.has_edge(u, v):
                sub[u][v]["weight"] += 1
            else:
                sub.add_edge(u, v, weight=1)

        if sub.number_of_edges() > 0:
            weights = np.array([sub[u][v]["weight"] for u, v in sub.edges()])
            max_w = weights.max()
            nx.draw_networkx_edges(
                sub, pos, ax=ax,
                width=0.4 + 2.0 * (weights / max_w),
                alpha=0.25 + 0.45 * (weights / max_w),
                edge_color=EDGE_TYPE_COLORS[etype],
                arrows=True, arrowsize=7,
                connectionstyle="arc3,rad=0.08",
                node_size=sizes,
            )

        nx.draw_networkx_nodes(
            G, pos, nodelist=node_list, ax=ax,
            node_color=colors, node_size=sizes,
            linewidths=0.6, edgecolors="#555555",
        )

        ax.set_title(
            f"{ename.capitalize()}  ({len(sub_edges):,} events)",
            fontsize=11, fontweight="bold",
        )
        ax.axis("off")

    # Shared behavior legend under the figure
    bt_patches = [
        mpatches.Patch(color=c, label=bt.replace("_", " ").title())
        for bt, c in BEHAVIOR_COLORS.items() if bt != "unknown"
    ]
    fig.legend(
        handles=bt_patches, title="Behavior type",
        loc="lower center", ncol=6, fontsize=9, title_fontsize=9,
        framealpha=0.9, bbox_to_anchor=(0.5, -0.01),
    )

    fig.suptitle("OASIS Interaction Graph by Edge Type", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: edge CSV not found at {csv_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading edges from {csv_path} …")
    edge_df = pd.read_csv(csv_path)
    print(f"  {len(edge_df):,} edges, {edge_df[['src','dst']].stack().nunique()} unique nodes")
    for et, name in EDGE_TYPE_NAMES.items():
        print(f"    {name}: {(edge_df['edge_type'] == et).sum():,}")

    print(f"\nLoading profiles from {args.profiles} …")
    profiles = load_profiles(args.profiles)
    print(f"  {len(profiles)} profiles loaded")

    # Remap: node IDs in CSV are 0-indexed; OASIS profiles are 1-indexed
    node_map_inv = {node: node + 1 for node in
                    set(edge_df["src"].tolist() + edge_df["dst"].tolist())}

    print("\nBuilding graph …")
    G = build_graph(edge_df)
    print(f"  Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges():,}")

    print("\nPlotting aggregate graph …")
    plot_aggregate(
        G, profiles, node_map_inv,
        out_dir / f"graph_aggregate.{args.format}", args.format,
    )

    print("Plotting per-edge-type breakdown …")
    plot_edge_types(
        G, profiles, node_map_inv,
        out_dir / f"graph_edge_types.{args.format}", args.format,
    )

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize OASIS interaction graph")
    parser.add_argument(
        "--csv", type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "oasis_tgm.csv"),
        help="Path to edge CSV (time, src, dst, edge_type)",
    )
    parser.add_argument(
        "--profiles", type=str,
        default=str(PROJECT_ROOT / "data" / "reddit" / "user_data_150.json"),
        help="Path to user profile JSON",
    )
    parser.add_argument(
        "--out-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "figures"),
        help="Directory to write figures into",
    )
    parser.add_argument(
        "--format", type=str, default="png", choices=["png", "pdf", "svg"],
        help="Output figure format",
    )
    args = parser.parse_args()
    main(args)
