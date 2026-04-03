"""
Evaluate TGL methods on real-world TGB datasets for comparison with OASIS.

Uses the TGB-native pipeline (negative sampling, MRR evaluator) to run the
same methods on standard benchmarks like tgbl-wiki or tgbl-review.

Usage:
    python scripts/evaluate_tgl_tgb.py --dataset tgbl-wiki --device cuda
    python scripts/evaluate_tgl_tgb.py --dataset tgbl-wiki --methods edgebank tgat
"""

import argparse
import json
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


def compute_hits_at_k(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor, k: int) -> float:
    """Returns 1.0 if the positive prediction ranks in the top-K, else 0.0."""
    y_pred_all = torch.cat([y_pred_pos.unsqueeze(0), y_pred_neg])
    rank = (y_pred_all >= y_pred_pos).sum().item()
    return 1.0 if rank <= k else 0.0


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


def train_tgb(loader, encoder, decoder, opt):
    encoder.train()
    decoder.train()
    total_loss = 0
    static_node_x = loader.dgraph.static_node_x
    for batch in tqdm(loader, desc="  Train", leave=False):
        opt.zero_grad()
        z = encoder(batch, static_node_x)
        z_src, z_dst, z_neg = torch.chunk(z, 3)
        pos_out = decoder(z_src, z_dst)
        neg_out = decoder(z_src, z_neg)
        loss = F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
        loss += F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out))
        loss.backward()
        opt.step()
        total_loss += float(loss)
    return total_loss


@torch.no_grad()
def eval_tgb(loader, encoder, decoder, evaluator):
    """Evaluate with TGB evaluator (MRR) and also compute Hits@K."""
    encoder.eval()
    decoder.eval()
    perf_list = []
    hits_data = {"hits@1": [], "hits@3": [], "hits@10": []}
    static_node_x = loader.dgraph.static_node_x
    for batch in tqdm(loader, desc="  Eval", leave=False):
        z = encoder(batch, static_node_x)
        id_map = {nid.item(): i for i, nid in enumerate(batch.seed_nids[0])}
        for idx, neg_batch in enumerate(batch.neg_batch_list):
            dst_ids = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
            src_ids = batch.edge_src[idx].repeat(len(dst_ids))
            src_idx = torch.tensor([id_map.get(n.item(), 0) for n in src_ids], device=z.device)
            dst_idx = torch.tensor([id_map.get(n.item(), 0) for n in dst_ids], device=z.device)
            y_pred = decoder(z[src_idx], z[dst_idx]).sigmoid()
            input_dict = {
                "y_pred_pos": y_pred[0],
                "y_pred_neg": y_pred[1:],
                "eval_metric": [METRIC_TGB_LINKPROPPRED],
            }
            perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_LINKPROPPRED])
            for k in [1, 3, 10]:
                hits_data[f"hits@{k}"].append(
                    compute_hits_at_k(y_pred[0], y_pred[1:], k)
                )
    mrr = float(np.mean(perf_list)) if perf_list else 0.0
    hits = {k: float(np.mean(v)) if v else 0.0 for k, v in hits_data.items()}
    return {"mrr": mrr, **hits}


def run_edgebank_tgb(dataset, train_data, val_data, test_data, train_dg, val_dg, test_dg, args):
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
                    for k in [1, 3, 10]:
                        hits_data[f"hits@{k}"].append(
                            compute_hits_at_k(y_pred[0], y_pred[1:], k)
                        )
                model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        mrr = float(np.mean(perf_list)) if perf_list else 0.0
        hits = {k: float(np.mean(v)) if v else 0.0 for k, v in hits_data.items()}
        results[f"{split_name}_mrr"] = mrr
        for k, v in hits.items():
            results[f"{split_name}_{k}"] = v
        print(f"  {split_name} MRR={mrr:.4f}  H@1={hits['hits@1']:.4f}  "
              f"H@3={hits['hits@3']:.4f}  H@10={hits['hits@10']:.4f}")
    return results


def run_tgat_tgb(dataset, full_data, train_data, val_data, test_data,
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
            loss = train_tgb(train_loader, encoder, decoder, opt)
        with hm.activate(val_key):
            val_metrics = eval_tgb(val_loader, encoder, decoder, evaluator)
        print(f"  Epoch {epoch}: loss={loss:.4f}, val_mrr={val_metrics['mrr']:.4f}")
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_val_metrics = val_metrics
        if epoch < args.epochs:
            hm.reset_state()

    with hm.activate(test_key):
        test_metrics = eval_tgb(test_loader, encoder, decoder, evaluator)
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_metrics.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_metrics['mrr']:.4f}  "
          f"Test H@10={test_metrics['hits@10']:.4f}")
    return results


ALL_METHODS = ["edgebank", "tgat"]


def main(args):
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
    all_results = {}

    for method in methods:
        t0 = time.time()
        if method == "edgebank":
            res = run_edgebank_tgb(
                args.dataset, train_data, val_data, test_data,
                train_dg, val_dg, test_dg, args,
            )
        elif method == "tgat":
            res = run_tgat_tgb(
                args.dataset, full_data, train_data, val_data, test_data,
                train_dg, val_dg, test_dg, args,
            )
        else:
            print(f"Unknown method: {method}, skipping.")
            continue
        res["time_seconds"] = round(time.time() - t0, 2)
        all_results[method] = res

    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{args.dataset}_link_pred_results.json"
    with open(str(out_path), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {out_path}")
    print("\n=== Summary ===")
    header = f"  {'Method':12s}  {'Val MRR':>8}  {'Test MRR':>8}  {'H@1':>6}  {'H@3':>6}  {'H@10':>6}  {'Time':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        print(f"  {method:12s}  {res.get('val_mrr', 0):8.4f}  "
              f"{res.get('test_mrr', 0):8.4f}  "
              f"{res.get('test_hits@1', 0):6.4f}  "
              f"{res.get('test_hits@3', 0):6.4f}  "
              f"{res.get('test_hits@10', 0):6.4f}  "
              f"{res.get('time_seconds', 0):5.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TGL on TGB datasets")
    parser.add_argument("--dataset", type=str, default="tgbl-wiki")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bsize", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS)
    args = parser.parse_args()
    main(args)
