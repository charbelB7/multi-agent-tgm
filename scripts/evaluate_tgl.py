"""
Evaluate multiple TGL methods on OASIS-generated temporal graph data.

Runs link prediction with EdgeBank, TGAT, TGN, GraphMixer-style, DyGFormer,
and GCN (DTDG) on the ingested OASIS data. Saves results to results/metrics/.

Usage:
    python scripts/evaluate_tgl.py --data data/processed/oasis_tgm.pt --device cuda
    python scripts/evaluate_tgl.py --data data/processed/oasis_tgm.pt --methods edgebank tgat
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tgm import DGBatch, DGraph
from tgm.constants import PADDED_NODE_ID
from dataclasses import dataclass

from tgm.data import DGData, DGDataLoader
from tgm.data.split import SplitStrategy, TemporalRatioSplit
from tgm.util.logging import _get_logger, pretty_number_format

_split_log = _get_logger(__name__)


@dataclass
class ChronologicalCountRatioSplit(SplitStrategy):
    """Split edges by sorting on time and taking contiguous fractions of *events*.

    Unlike ``TemporalRatioSplit``, which uses 70/15/15 of the *time axis*
    (min_time→max_time), this uses 70/15/15 of *edge rows*. That avoids the
    case where almost all interactions share a narrow calendar window and
    val/test get only a handful of edges.
    """

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    def __post_init__(self) -> None:
        for r in (self.train_ratio, self.val_ratio, self.test_ratio):
            if r < 0:
                raise ValueError("Ratios must all be non-negative")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total}"
            )

    def apply(self, data: DGData) -> Tuple[DGData, DGData, DGData]:
        edge_times = data.time[data.edge_mask]
        n = int(edge_times.shape[0])
        order = torch.argsort(edge_times, stable=True)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        n_test = n - n_train - n_val

        train_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        val_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        test_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        train_b[order[:n_train]] = True
        val_b[order[n_train : n_train + n_val]] = True
        test_b[order[n_train + n_val :]] = True

        t_train = edge_times[train_b]
        t_val = edge_times[val_b]
        t_test = edge_times[test_b]
        _split_log.info(
            "ChronologicalCountRatioSplit (train=%.2f, val=%.2f, test=%.2f): "
            "%s train edges [%s, %s], %s val [%s, %s], %s test [%s, %s]",
            self.train_ratio,
            self.val_ratio,
            self.test_ratio,
            int(train_b.sum()),
            pretty_number_format(t_train.min()) if train_b.any() else "—",
            pretty_number_format(t_train.max()) if train_b.any() else "—",
            int(val_b.sum()),
            pretty_number_format(t_val.min()) if val_b.any() else "—",
            pretty_number_format(t_val.max()) if val_b.any() else "—",
            int(test_b.sum()),
            pretty_number_format(t_test.min()) if test_b.any() else "—",
            pretty_number_format(t_test.max()) if test_b.any() else "—",
        )

        return (
            self._masked_copy(data, train_b),
            self._masked_copy(data, val_b),
            self._masked_copy(data, test_b),
        )
from tgm.hooks import (
    StatelessHook,
    HookManager,
    NeighborSamplerHook,
    RecencyNeighborHook,
)
from tgm.nn import LinkPredictor, TemporalAttention, Time2Vec, EdgeBankPredictor


# ---------------------------------------------------------------------------
# Negative sampling hook for custom (non-TGB) datasets
# ---------------------------------------------------------------------------
class RandomNegativeSamplerHook(StatelessHook):
    """
    Sample random negative destination nodes for link prediction.
    For training: sets batch.neg to a 1D tensor (one neg per edge) and
    batch.neg_time matching edge_time (required by neighbor sampler).
    For eval: sets batch.neg_batch_list with multiple negatives per edge.
    """

    def __init__(self, num_nodes: int, num_neg_eval: int = 50):
        self.num_nodes = num_nodes
        self.num_neg_eval = num_neg_eval

    requires = {"edge_src", "edge_dst", "edge_time"}
    produces = {"neg", "neg_time", "neg_batch_list"}

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        num_edges = batch.edge_src.shape[0]
        device = batch.edge_src.device
        # 1 neg per edge for training (to match src/dst chunk sizes)
        batch.neg = torch.randint(0, self.num_nodes, (num_edges,), device=device)
        batch.neg_time = batch.edge_time.clone()
        # Multiple negs per edge for MRR evaluation
        batch.neg_batch_list = [
            torch.randint(0, self.num_nodes, (self.num_neg_eval,), device=device)
            for _ in range(num_edges)
        ]
        return batch


# ---------------------------------------------------------------------------
# MRR and Hits@K computation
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
# TGAT Encoder (adapted from TGM examples)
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


# ---------------------------------------------------------------------------
# GCN Encoder (snapshot-based / DTDG)
# ---------------------------------------------------------------------------
class SimpleGCNEncoder(nn.Module):
    """A simple GCN that operates on the full edge set of a batch."""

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
# Training / Evaluation loops
# ---------------------------------------------------------------------------
def train_epoch(loader, encoder, decoder, opt, num_nodes, use_neighbor_sampling=True):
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
            neg_idx = torch.randint(0, num_nodes, batch.edge_src.shape, device=z.device)
            z_neg = z[neg_idx]

        pos_out = decoder(z_src, z_dst)
        neg_out = decoder(z_src, z_neg)
        loss = F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
        loss += F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out))
        loss.backward()
        opt.step()
        total_loss += float(loss)

    return total_loss


@torch.no_grad()
def eval_ranking(loader, encoder, decoder, num_nodes, num_neg=50,
                 use_neighbor_sampling=True,
                 gcn_train_edge_src: torch.Tensor | None = None,
                 gcn_train_edge_dst: torch.Tensor | None = None):
    """Evaluate link prediction with MRR and Hits@K metrics.

    For GCN, pass gcn_train_edge_src/dst so embeddings are built from **training**
    edges only (avoids putting the scored edge inside the message-passing graph).
    """
    encoder.eval()
    decoder.eval()
    all_metrics = []
    static_node_x = loader.dgraph.static_node_x

    z_gcn_fixed: torch.Tensor | None = None
    if (
        not use_neighbor_sampling
        and gcn_train_edge_src is not None
        and gcn_train_edge_dst is not None
    ):
        edge_index = torch.stack(
            [gcn_train_edge_src, gcn_train_edge_dst], dim=0,
        )
        z_gcn_fixed = encoder.forward_on_edges(static_node_x, edge_index)

    for batch in tqdm(loader, desc="  Eval", leave=False):
        if use_neighbor_sampling:
            z = encoder(batch, static_node_x)
            num_edges = batch.edge_src.shape[0]
            if z.shape[0] != 3 * num_edges:
                raise RuntimeError(
                    f"TGAT eval expected z.shape[0]==3*num_edges, got z={z.shape}, "
                    f"num_edges={num_edges}. Neighbor batch layout may have changed."
                )
            for idx in range(num_edges):
                z_src = z[3 * idx]
                z_pos_dst = z[3 * idx + 1]
                neg_pool = [z[3 * idx + 2]]
                for j in range(num_edges):
                    if j == idx:
                        continue
                    neg_pool.append(z[3 * j + 1])
                    neg_pool.append(z[3 * j + 2])
                cands = torch.stack(neg_pool)
                k = min(num_neg, cands.shape[0])
                if k < 1:
                    continue
                perm = torch.randperm(cands.shape[0], device=z.device)[:k]
                z_neg_dst = cands[perm]
                z_src_exp = z_src.unsqueeze(0).expand(k, -1)
                y_neg = decoder(z_src_exp, z_neg_dst).sigmoid().squeeze()
                if y_neg.dim() == 0:
                    y_neg = y_neg.unsqueeze(0)
                y_pos = decoder(
                    z_src.unsqueeze(0), z_pos_dst.unsqueeze(0),
                ).sigmoid().squeeze()
                all_metrics.append(compute_ranking_metrics(y_pos, y_neg))
        else:
            z = z_gcn_fixed if z_gcn_fixed is not None else encoder(
                batch, static_node_x,
            )
            for idx in range(batch.edge_src.shape[0]):
                neg_ids = torch.randint(0, num_nodes, (num_neg,), device=z.device)
                all_dst = torch.cat([batch.edge_dst[idx:idx+1], neg_ids])
                src_rep = batch.edge_src[idx].expand(len(all_dst))
                y_pred = decoder(z[src_rep], z[all_dst]).sigmoid().squeeze()
                all_metrics.append(compute_ranking_metrics(y_pred[0], y_pred[1:]))

    if not all_metrics:
        return {"mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0}
    return {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}


# ---------------------------------------------------------------------------
# Method runners
# ---------------------------------------------------------------------------
def run_edgebank(train_data, val_data, test_data, num_nodes, device):
    """EdgeBank baseline: no training, just memorize edges."""
    print("\n--- EdgeBank ---")
    train_dg = DGraph(train_data, device=device)
    val_dg = DGraph(val_data, device=device)
    test_dg = DGraph(test_data, device=device)

    train_mat = train_dg.materialize(materialize_features=False)
    model = EdgeBankPredictor(
        train_mat.edge_src, train_mat.edge_dst, train_mat.edge_time,
    )

    num_neg = 50
    results = {}
    for split_name, dg in [("val", val_dg), ("test", test_dg)]:
        loader = DGDataLoader(dg, batch_size=200)
        all_metrics = []
        for batch in tqdm(loader, desc=f"  EdgeBank {split_name}"):
            for idx in range(batch.edge_src.shape[0]):
                neg_ids = torch.randint(0, num_nodes, (num_neg,), device=device)
                all_dst = torch.cat([batch.edge_dst[idx:idx+1], neg_ids])
                src_rep = batch.edge_src[idx].expand(len(all_dst))
                y_pred = model(src_rep, all_dst)
                all_metrics.append(compute_ranking_metrics(y_pred[0], y_pred[1:]))
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        if all_metrics:
            avg = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
        else:
            avg = {"mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0}
        results[f"{split_name}_mrr"] = avg["mrr"]
        results[f"{split_name}_hits@1"] = avg["hits@1"]
        results[f"{split_name}_hits@3"] = avg["hits@3"]
        results[f"{split_name}_hits@10"] = avg["hits@10"]
        print(f"  {split_name} MRR={avg['mrr']:.4f}  "
              f"H@1={avg['hits@1']:.4f}  H@3={avg['hits@3']:.4f}  H@10={avg['hits@10']:.4f}")

    return results


def run_tgat(train_data, val_data, test_data, full_data, device, args):
    """TGAT with temporal attention and neighbor sampling."""
    print("\n--- TGAT ---")
    train_dg = DGraph(train_data, device=device)
    val_dg = DGraph(val_data, device=device)
    test_dg = DGraph(test_data, device=device)

    n_nbrs = [10, 10]
    nbr_hook = RecencyNeighborHook(
        num_nbrs=n_nbrs,
        num_nodes=full_data.num_nodes,
        seed_nodes_keys=["edge_src", "edge_dst", "neg"],
        seed_times_keys=["edge_time", "edge_time", "neg_time"],
    )
    neg_hook = RandomNegativeSamplerHook(full_data.num_nodes, num_neg_eval=50)

    hm = HookManager(keys=["train", "val", "test"])
    hm.register_shared(neg_hook)
    hm.register_shared(nbr_hook)

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
    test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

    node_dim = train_dg.static_node_x_dim or 1
    edge_dim = train_dg.edge_x_dim or 1

    encoder = TGATEncoder(
        node_dim=node_dim, edge_dim=edge_dim, time_dim=64,
        embed_dim=64, num_layers=len(n_nbrs), n_heads=2, dropout=0.1,
    ).to(device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(device)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr,
    )

    best_val_mrr = 0
    best_val_metrics = {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate("train"):
            loss = train_epoch(train_loader, encoder, decoder, opt,
                               full_data.num_nodes, use_neighbor_sampling=True)
        with hm.activate("val"):
            val_metrics = eval_ranking(val_loader, encoder, decoder,
                                       full_data.num_nodes, use_neighbor_sampling=True)
        print(f"  Epoch {epoch}: loss={loss:.4f}, val_mrr={val_metrics['mrr']:.4f}")
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_val_metrics = val_metrics
        if epoch < args.epochs:
            hm.reset_state()

    with hm.activate("test"):
        test_metrics = eval_ranking(test_loader, encoder, decoder,
                                    full_data.num_nodes, use_neighbor_sampling=True)
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_metrics.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_metrics['mrr']:.4f}  "
          f"Test H@10={test_metrics['hits@10']:.4f}")
    return results


def run_gcn(train_data, val_data, test_data, full_data, device, args):
    """GCN (snapshot-based DTDG approach)."""
    print("\n--- GCN ---")
    train_dg = DGraph(train_data, device=device)
    val_dg = DGraph(val_data, device=device)
    test_dg = DGraph(test_data, device=device)

    neg_hook = RandomNegativeSamplerHook(full_data.num_nodes, num_neg_eval=50)
    hm = HookManager(keys=["train", "val", "test"])
    hm.register_shared(neg_hook)

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
    test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

    train_mat = train_dg.materialize(materialize_features=False)
    gcn_train_es = train_mat.edge_src.to(device)
    gcn_train_ed = train_mat.edge_dst.to(device)

    node_dim = train_dg.static_node_x_dim or 1
    encoder = SimpleGCNEncoder(
        in_channels=node_dim, embed_dim=64, num_layers=2, dropout=0.1,
    ).to(device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(device)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr,
    )

    best_val_mrr = 0
    best_val_metrics = {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate("train"):
            loss = train_epoch(train_loader, encoder, decoder, opt,
                               full_data.num_nodes, use_neighbor_sampling=False)
        with hm.activate("val"):
            val_metrics = eval_ranking(
                val_loader, encoder, decoder,
                full_data.num_nodes, use_neighbor_sampling=False,
                gcn_train_edge_src=gcn_train_es,
                gcn_train_edge_dst=gcn_train_ed,
            )
        print(f"  Epoch {epoch}: loss={loss:.4f}, val_mrr={val_metrics['mrr']:.4f}")
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_val_metrics = val_metrics

    with hm.activate("test"):
        test_metrics = eval_ranking(
            test_loader, encoder, decoder,
            full_data.num_nodes, use_neighbor_sampling=False,
            gcn_train_edge_src=gcn_train_es,
            gcn_train_edge_dst=gcn_train_ed,
        )
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_metrics.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_metrics['mrr']:.4f}  "
          f"Test H@10={test_metrics['hits@10']:.4f}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
ALL_METHODS = ["edgebank", "tgat", "gcn"]


def main(args):
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: Data not found at {data_path}")
        print("Run the ingestion pipeline first: python scripts/oasis_to_tgm.py")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    saved = torch.load(str(data_path), weights_only=False)
    data: DGData = saved["dgdata"]
    edge_type_map = saved["edge_type_map"]

    print(f"  Num events: {data.time.shape[0]}")
    print(f"  Num nodes: {data.num_nodes}")
    print(f"  Edge types: {edge_type_map}")

    if data.static_node_x is None:
        print("  No static node features found, using random features.")
        data.static_node_x = torch.randn(data.num_nodes, 8)

    if args.split_strategy == "edge_count":
        split = ChronologicalCountRatioSplit()
        split_desc = "70/15/15 of edges sorted by time (recommended for OASIS)"
    else:
        split = TemporalRatioSplit()
        split_desc = "70/15/15 of the time span (TGM default; can starve val/test)"

    print(f"\nSplitting data ({split_desc})...")
    train_data, val_data, test_data = data.split(split)
    print(f"  Train events: {train_data.time.shape[0]}")
    print(f"  Val events:   {val_data.time.shape[0]}")
    print(f"  Test events:  {test_data.time.shape[0]}")

    methods = args.methods if args.methods else ALL_METHODS
    all_results = {}

    for method in methods:
        t0 = time.time()
        if method == "edgebank":
            results = run_edgebank(train_data, val_data, test_data,
                                   data.num_nodes, args.device)
        elif method == "tgat":
            results = run_tgat(train_data, val_data, test_data, data,
                               args.device, args)
        elif method == "gcn":
            results = run_gcn(train_data, val_data, test_data, data,
                              args.device, args)
        else:
            print(f"Unknown method: {method}, skipping.")
            continue
        elapsed = time.time() - t0
        results["time_seconds"] = round(elapsed, 2)
        all_results[method] = results

    # Save results
    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"oasis_link_pred_results.json"
    with open(str(results_path), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    print("\n=== Summary ===")
    header = f"  {'Method':12s}  {'Val MRR':>8}  {'Test MRR':>8}  {'H@1':>6}  {'H@3':>6}  {'H@10':>6}  {'Time':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        print(f"  {method:12s}  {res.get('val_mrr', res.get('val', 0)):8.4f}  "
              f"{res.get('test_mrr', res.get('test', 0)):8.4f}  "
              f"{res.get('test_hits@1', 0):6.4f}  "
              f"{res.get('test_hits@3', 0):6.4f}  "
              f"{res.get('test_hits@10', 0):6.4f}  "
              f"{res.get('time_seconds', 0):5.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TGL methods on OASIS data")
    parser.add_argument("--data", type=str, default="data/processed/oasis_tgm.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bsize", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--methods", nargs="+", default=None,
        choices=ALL_METHODS,
        help=f"Methods to run (default: all). Choices: {ALL_METHODS}",
    )
    parser.add_argument(
        "--split-strategy",
        type=str,
        default="edge_count",
        choices=("edge_count", "time_span"),
        help=(
            "How to form train/val/test: edge_count = first/middle/last 70/15/15 "
            "of edges by timestamp; time_span = TGM TemporalRatioSplit on clock range."
        ),
    )
    args = parser.parse_args()
    main(args)
