"""
Evaluate TGL methods on real-world TGB datasets for comparison with OASIS.

Uses the TGB-native pipeline (negative sampling, MRR evaluator) to run the
same methods on standard benchmarks like tgbl-wiki or tgbl-review.

Mirrors the structure of evaluate_tgl.py so both pipelines are directly
comparable. GCN, TGAT, and EdgeBank are supported.

Usage:
    python scripts/evaluate_tgl_tgb.py --dataset tgbl-wiki --device cuda
    python scripts/evaluate_tgl_tgb.py --dataset tgbl-wiki --methods edgebank tgat gcn
    python scripts/evaluate_tgl_tgb.py --dataset tgbl-wiki --runs 3 --seed 42
"""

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
from tgb.linkproppred.evaluate import Evaluator
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tgm import DGBatch, DGraph
from tgm.constants import METRIC_TGB_LINKPROPPRED, PADDED_NODE_ID, RECIPE_TGB_LINK_PRED
from tgm.data import DGData, DGDataLoader
from tgm.hooks import (
    HookManager,
    RecencyNeighborHook,
    RecipeRegistry,
    TGBNegativeEdgeSamplerHook,
)
from tgm.nn import EdgeBankPredictor, LinkPredictor, TemporalAttention, Time2Vec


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
# Metric helpers (mirrors evaluate_tgl.py)
# ---------------------------------------------------------------------------

def compute_mrr(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor) -> float:
    """Compute Mean Reciprocal Rank for a single query."""
    y_pred_all = torch.cat([y_pred_pos.unsqueeze(0), y_pred_neg])
    ranks = (y_pred_all >= y_pred_pos).sum().item()
    return 1.0 / ranks if ranks > 0 else 0.0


def compute_hits_at_k(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor, k: int) -> float:
    """Returns 1.0 if the positive prediction ranks in the top-K, else 0.0."""
    y_pred_all = torch.cat([y_pred_pos.unsqueeze(0), y_pred_neg])
    rank = (y_pred_all >= y_pred_pos).sum().item()
    return 1.0 if rank <= k else 0.0


def compute_ranking_metrics(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor) -> dict:
    """Compute MRR and Hits@1/3/10 for a single query."""
    return {
        "mrr": compute_mrr(y_pred_pos, y_pred_neg),
        "hits@1": compute_hits_at_k(y_pred_pos, y_pred_neg, 1),
        "hits@3": compute_hits_at_k(y_pred_pos, y_pred_neg, 3),
        "hits@10": compute_hits_at_k(y_pred_pos, y_pred_neg, 10),
    }


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class MergeLayer(nn.Module):
    def __init__(self, in_dim1, in_dim2, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim1 + in_dim2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x1, x2):
        return self.fc2(F.relu(self.fc1(torch.cat([x1, x2], dim=1))))


class TGATEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, time_dim, embed_dim, num_layers, n_heads=2, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.time_encoder = Time2Vec(time_dim=time_dim)
        self.attn = nn.ModuleList()
        self.merge_layers = nn.ModuleList()
        for i in range(num_layers):
            self.attn.append(
                TemporalAttention(
                    n_heads=n_heads,
                    node_dim=node_dim if i == 0 else embed_dim,
                    edge_dim=edge_dim,
                    time_dim=time_dim,
                    dropout=dropout,
                )
            )
            self.merge_layers.append(
                MergeLayer(self.attn[-1].out_dim, node_dim, embed_dim, embed_dim)
            )

    def forward(self, batch: DGBatch, static_node_feat: torch.Tensor):
        device = batch.edge_src.device
        z = {j: {} for j in range(self.num_layers + 1)}
        z[0][0] = static_node_feat[batch.seed_nids[0]]
        for i in range(1, self.num_layers + 1):
            z[0][i] = static_node_feat[batch.nbr_nids[i - 1].flatten()]
        for j in range(1, self.num_layers + 1):
            for i in range(self.num_layers - j + 1):
                num_nodes = z[j - 1][i].size(0)
                num_nbr = batch.nbr_nids[j - 1].shape[-1]
                out = self.attn[j - 1](
                    node_feat=z[j - 1][i],
                    time_feat=self.time_encoder(torch.zeros(num_nodes, device=device)),
                    nbr_node_feat=z[j - 1][i + 1].reshape(num_nodes, num_nbr, -1),
                    edge_feat=batch.nbr_edge_x[i],
                    valid_nbr_mask=batch.nbr_nids[i] != PADDED_NODE_ID,
                    nbr_time_feat=self.time_encoder(
                        batch.seed_times[i][:, None] - batch.nbr_edge_time[i]
                    ),
                )
                z[j][i] = self.merge_layers[j - 1](out, z[0][i])
        return z[self.num_layers][0]


class SimpleGCNEncoder(nn.Module):
    """GCN operating on the full static edge set (snapshot / DTDG approach)."""

    def __init__(self, in_channels, embed_dim, num_layers=2, dropout=0.1):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        self.convs.append(GCNConv(in_channels, embed_dim))
        self.bns.append(nn.BatchNorm1d(embed_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(embed_dim, embed_dim))
            self.bns.append(nn.BatchNorm1d(embed_dim))
        self.convs.append(GCNConv(embed_dim, embed_dim))

    def forward_on_edges(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x

    def forward(self, batch: DGBatch, node_feat: torch.Tensor):
        edge_index = torch.stack([batch.edge_src, batch.edge_dst], dim=0)
        return self.forward_on_edges(node_feat, edge_index)


# ---------------------------------------------------------------------------
# Training loop (mirrors evaluate_tgl.py train_epoch)
# ---------------------------------------------------------------------------

def train_epoch(loader, encoder, decoder, opt, use_neighbor_sampling=True):
    encoder.train()
    decoder.train()
    total_loss = 0
    static_node_x = loader.dgraph.static_node_x

    for batch in tqdm(loader, desc="  Train", leave=False):
        opt.zero_grad()

        if use_neighbor_sampling:
            z = encoder(batch, static_node_x)
            z_src, z_dst, z_neg = torch.chunk(z, 3)
        else:
            z = encoder(batch, static_node_x)
            z_src = z[batch.edge_src]
            z_dst = z[batch.edge_dst]
            neg_idx = torch.randint(0, static_node_x.shape[0], batch.edge_src.shape,
                                    device=z.device)
            z_neg = z[neg_idx]

        pos_out = decoder(z_src, z_dst)
        neg_out = decoder(z_src, z_neg)
        loss = F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
        loss += F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out))
        loss.backward()
        opt.step()
        total_loss += float(loss)

    return total_loss


# ---------------------------------------------------------------------------
# TGB eval loop (uses TGB-provided negatives via neg_batch_list)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_tgb(loader, encoder, decoder, evaluator, use_neighbor_sampling=True,
             gcn_train_edge_src=None, gcn_train_edge_dst=None):
    """Evaluate with TGB official negatives (neg_batch_list).

    For GCN, pass gcn_train_edge_src/dst so embeddings are built from training
    edges only, avoiding data leakage.
    """
    encoder.eval()
    decoder.eval()
    perf_list = []
    hits_data = {"hits@1": [], "hits@3": [], "hits@10": []}
    static_node_x = loader.dgraph.static_node_x

    z_gcn_fixed = None
    if (
        not use_neighbor_sampling
        and gcn_train_edge_src is not None
        and gcn_train_edge_dst is not None
    ):
        edge_index = torch.stack([gcn_train_edge_src, gcn_train_edge_dst], dim=0)
        z_gcn_fixed = encoder.forward_on_edges(static_node_x, edge_index)

    for batch in tqdm(loader, desc="  Eval", leave=False):
        if use_neighbor_sampling:
            z = encoder(batch, static_node_x)
            id_map = {nid.item(): i for i, nid in enumerate(batch.seed_nids[0])}
        else:
            z = z_gcn_fixed if z_gcn_fixed is not None else encoder(batch, static_node_x)

        for idx, neg_batch in enumerate(batch.neg_batch_list):
            if use_neighbor_sampling:
                dst_ids = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
                src_ids = batch.edge_src[idx].repeat(len(dst_ids))
                src_idx = torch.tensor(
                    [id_map.get(n.item(), 0) for n in src_ids], device=z.device
                )
                dst_idx = torch.tensor(
                    [id_map.get(n.item(), 0) for n in dst_ids], device=z.device
                )
                y_pred = decoder(z[src_idx], z[dst_idx]).sigmoid()
            else:
                all_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
                src_rep = batch.edge_src[idx].expand(len(all_dst))
                y_pred = decoder(z[src_rep], z[all_dst]).sigmoid().squeeze()

            input_dict = {
                "y_pred_pos": y_pred[0],
                "y_pred_neg": y_pred[1:],
                "eval_metric": [METRIC_TGB_LINKPROPPRED],
            }
            perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_LINKPROPPRED])
            metrics = compute_ranking_metrics(y_pred[0], y_pred[1:])
            for k in [1, 3, 10]:
                hits_data[f"hits@{k}"].append(metrics[f"hits@{k}"])

    mrr = float(np.mean(perf_list)) if perf_list else 0.0
    hits = {k: float(np.mean(v)) if v else 0.0 for k, v in hits_data.items()}
    return {"mrr": mrr, **hits}


# ---------------------------------------------------------------------------
# Method runners
# ---------------------------------------------------------------------------

def run_edgebank(dataset, train_data, val_data, test_data, train_dg, val_dg, test_dg, args):
    print("\n--- EdgeBank (TGB) ---")
    evaluator = Evaluator(name=dataset)
    train_mat = train_dg.materialize(materialize_features=False)
    model = EdgeBankPredictor(train_mat.edge_src, train_mat.edge_dst, train_mat.edge_time)

    hm = HookManager(keys=["val", "test"])
    hm.register("val", TGBNegativeEdgeSamplerHook(dataset, split_mode="val"))
    hm.register("test", TGBNegativeEdgeSamplerHook(dataset, split_mode="test"))

    results = {}
    for split_name, dg in [("val", val_dg), ("test", test_dg)]:
        loader = DGDataLoader(dg, args.bsize, hook_manager=hm)
        perf_list = []
        hits_data = {"hits@1": [], "hits@3": [], "hits@10": []}
        with hm.activate(split_name):
            for batch in tqdm(loader, desc=f"  EdgeBank {split_name}"):
                for idx, neg_batch in enumerate(batch.neg_batch_list):
                    query_src = batch.edge_src[idx].repeat(len(neg_batch) + 1)
                    query_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
                    y_pred = model(query_src, query_dst)
                    input_dict = {
                        "y_pred_pos": y_pred[0],
                        "y_pred_neg": y_pred[1:],
                        "eval_metric": [METRIC_TGB_LINKPROPPRED],
                    }
                    perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_LINKPROPPRED])
                    metrics = compute_ranking_metrics(y_pred[0], y_pred[1:])
                    for k in [1, 3, 10]:
                        hits_data[f"hits@{k}"].append(metrics[f"hits@{k}"])
                model.update(batch.edge_src, batch.edge_dst, batch.edge_time)

        mrr = float(np.mean(perf_list)) if perf_list else 0.0
        hits = {k: float(np.mean(v)) if v else 0.0 for k, v in hits_data.items()}
        results[f"{split_name}_mrr"] = mrr
        for k, v in hits.items():
            results[f"{split_name}_{k}"] = v
        print(f"  {split_name} MRR={mrr:.4f}  H@1={hits['hits@1']:.4f}  "
              f"H@3={hits['hits@3']:.4f}  H@10={hits['hits@10']:.4f}")

    return results


def run_tgat(dataset, full_data, train_data, val_data, test_data,
             train_dg, val_dg, test_dg, args):
    print("\n--- TGAT (TGB) ---")
    evaluator = Evaluator(name=dataset)
    n_nbrs = [10, 10]
    nbr_hook = RecencyNeighborHook(
        num_nbrs=n_nbrs, num_nodes=full_data.num_nodes,
        seed_nodes_keys=["edge_src", "edge_dst", "neg"],
        seed_times_keys=["edge_time", "edge_time", "neg_time"],
    )
    hm = RecipeRegistry.build(RECIPE_TGB_LINK_PRED, dataset_name=dataset, train_dg=train_dg)
    train_key, val_key, test_key = hm.keys
    hm.register_shared(nbr_hook)

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
    test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

    node_dim = train_dg.static_node_x_dim or 1
    edge_dim = train_dg.edge_x_dim or 1
    encoder = TGATEncoder(
        node_dim=node_dim, edge_dim=edge_dim, time_dim=64,
        embed_dim=64, num_layers=len(n_nbrs),
    ).to(args.device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(args.device)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr
    )

    best_val_mrr = 0
    best_val_metrics = {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate(train_key):
            loss = train_epoch(train_loader, encoder, decoder, opt,
                               use_neighbor_sampling=True)
        with hm.activate(val_key):
            val_metrics = eval_tgb(val_loader, encoder, decoder, evaluator,
                                   use_neighbor_sampling=True)
        print(f"  Epoch {epoch}: loss={loss:.4f}, val_mrr={val_metrics['mrr']:.4f}")
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_val_metrics = val_metrics
        if epoch < args.epochs:
            hm.reset_state()

    with hm.activate(test_key):
        test_metrics = eval_tgb(test_loader, encoder, decoder, evaluator,
                                use_neighbor_sampling=True)
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_metrics.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_metrics['mrr']:.4f}  "
          f"Test H@10={test_metrics['hits@10']:.4f}")
    return results


def run_gcn(dataset, full_data, train_data, val_data, test_data,
            train_dg, val_dg, test_dg, args):
    """GCN (snapshot-based DTDG) evaluated with TGB official negatives."""
    print("\n--- GCN (TGB) ---")
    evaluator = Evaluator(name=dataset)

    hm = HookManager(keys=["val", "test"])
    hm.register("val", TGBNegativeEdgeSamplerHook(dataset, split_mode="val"))
    hm.register("test", TGBNegativeEdgeSamplerHook(dataset, split_mode="test"))

    # For GCN training, use a plain loader (no TGB neg sampler needed during train)
    train_loader = DGDataLoader(train_dg, args.bsize)

    val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
    test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

    # Materialise training edges for fixed GCN message passing at eval time
    train_mat = train_dg.materialize(materialize_features=False)
    gcn_train_es = train_mat.edge_src.to(args.device)
    gcn_train_ed = train_mat.edge_dst.to(args.device)

    node_dim = train_dg.static_node_x_dim or 1
    encoder = SimpleGCNEncoder(
        in_channels=node_dim, embed_dim=64, num_layers=2, dropout=0.1,
    ).to(args.device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(args.device)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr
    )

    best_val_mrr = 0
    best_val_metrics = {}
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(train_loader, encoder, decoder, opt,
                           use_neighbor_sampling=False)
        with hm.activate("val"):
            val_metrics = eval_tgb(
                val_loader, encoder, decoder, evaluator,
                use_neighbor_sampling=False,
                gcn_train_edge_src=gcn_train_es,
                gcn_train_edge_dst=gcn_train_ed,
            )
        print(f"  Epoch {epoch}: loss={loss:.4f}, val_mrr={val_metrics['mrr']:.4f}")
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_val_metrics = val_metrics

    with hm.activate("test"):
        test_metrics = eval_tgb(
            test_loader, encoder, decoder, evaluator,
            use_neighbor_sampling=False,
            gcn_train_edge_src=gcn_train_es,
            gcn_train_edge_dst=gcn_train_ed,
        )
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_metrics.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_metrics['mrr']:.4f}  "
          f"Test H@10={test_metrics['hits@10']:.4f}")
    return results


ALL_METHODS = ["edgebank", "tgat", "gcn"]


def main(args):
    set_seed(args.seed)

    print(f"Loading TGB dataset: {args.dataset}")
    full_data = DGData.from_tgb(args.dataset)
    if full_data.static_node_x is None:
        full_data.static_node_x = torch.randn(full_data.num_nodes, 8, device=args.device)

    train_data, val_data, test_data = full_data.split()
    train_dg = DGraph(train_data, device=args.device)
    val_dg = DGraph(val_data, device=args.device)
    test_dg = DGraph(test_data, device=args.device)

    print(f"  Nodes: {full_data.num_nodes}")
    print(f"  Train edges: {train_data.time.shape[0]}")
    print(f"  Val edges:   {val_data.time.shape[0]}")
    print(f"  Test edges:  {test_data.time.shape[0]}")

    methods = args.methods or ALL_METHODS

    # Accumulate per-run results for averaging across runs
    run_results: dict[str, list[dict]] = {m: [] for m in methods}

    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n====== Run {run}/{args.runs} (seed={args.seed + run - 1}) ======")
            set_seed(args.seed + run - 1)

        for method in methods:
            t0 = time.time()
            if method == "edgebank":
                res = run_edgebank(
                    args.dataset, train_data, val_data, test_data,
                    train_dg, val_dg, test_dg, args,
                )
            elif method == "tgat":
                res = run_tgat(
                    args.dataset, full_data, train_data, val_data, test_data,
                    train_dg, val_dg, test_dg, args,
                )
            elif method == "gcn":
                res = run_gcn(
                    args.dataset, full_data, train_data, val_data, test_data,
                    train_dg, val_dg, test_dg, args,
                )
            else:
                print(f"Unknown method: {method}, skipping.")
                continue
            res["time_seconds"] = round(time.time() - t0, 2)
            run_results[method].append(res)

    # Average results over runs
    all_results = {}
    for method, runs in run_results.items():
        if not runs:
            continue
        if len(runs) == 1:
            all_results[method] = runs[0]
        else:
            avg: dict = {}
            for key in runs[0]:
                vals = [r[key] for r in runs if isinstance(r[key], (int, float))]
                if vals:
                    avg[key] = float(np.mean(vals))
                    avg[f"{key}_std"] = float(np.std(vals))
            all_results[method] = avg

    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{args.dataset}_link_pred_results.json"
    with open(str(out_path), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    print("\n=== Summary ===")
    header = (
        f"  {'Method':12s}  {'Val MRR':>8}  {'Test MRR':>8}  "
        f"{'H@1':>6}  {'H@3':>6}  {'H@10':>6}  {'Time':>7}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        std_str = f"±{res.get('test_mrr_std', 0):.3f}" if "test_mrr_std" in res else ""
        print(
            f"  {method:12s}  {res.get('val_mrr', 0):8.4f}  "
            f"{res.get('test_mrr', 0):8.4f}{std_str:6s}  "
            f"{res.get('test_hits@1', 0):6.4f}  "
            f"{res.get('test_hits@3', 0):6.4f}  "
            f"{res.get('test_hits@10', 0):6.4f}  "
            f"{res.get('time_seconds', 0):6.1f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TGL methods on TGB datasets")
    parser.add_argument("--dataset", type=str, default="tgbl-subreddit")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bsize", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--methods", nargs="+", default=None, choices=ALL_METHODS,
        help=f"Methods to run (default: all). Choices: {ALL_METHODS}",
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed (each run increments by 1)")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of independent runs for mean±std reporting")
    args = parser.parse_args()
    main(args)
