"""
Unified TGL evaluation script for the OASIS project.

Runs link prediction and node prediction on both OASIS-generated data and
real-world TGB benchmarks from a single entry point.

Subcommands
-----------
  link-pred   Link prediction (MRR, Hits@K) on OASIS or TGB (tgbl-*) datasets.
              This is the primary cross-dataset comparison in the paper.

  node-pred   Node classification on OASIS using ground-truth agent labels.
              Predicts fixed agent properties (behavior_type, MBTI, topic,
              activity) with accuracy + macro-F1.
              This is an OASIS-unique contribution — real datasets do not have
              ground-truth agent archetypes. It is not compared against TGB.

Usage
-----
  # OASIS link prediction
  python scripts/evaluate.py link-pred --source oasis --data data/processed/oasis_tgm.pt

  # TGB link prediction (defaults to tgbl-subreddit)
  python scripts/evaluate.py link-pred --source tgb --dataset tgbl-subreddit

  # Node prediction: recover behavior archetype from interaction patterns
  python scripts/evaluate.py node-pred --data data/processed/oasis_tgm.pt
  python scripts/evaluate.py node-pred --label-type mbti
  python scripts/evaluate.py node-pred --label-type activity

  # Multiple runs for mean±std
  python scripts/evaluate.py link-pred --source oasis --methods edgebank gcn --runs 3
  python scripts/evaluate.py node-pred --runs 3 --verbose
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# tgm uses TGB paper names (tgbl-subreddit); py-tgb uses short keys for URLs, metrics, and on-disk files.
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


def _patch_tgb_negative_hook_paths() -> None:
    """tgm looks for tgbl-*_val_ns.pkl under datasets/tgbl_*; py-tgb stores them under short-name folders."""
    from pathlib import Path

    from tgm.hooks import negatives as neg_module
    from tgm.hooks.negatives import TGBNegativeEdgeSamplerHook

    _orig = TGBNegativeEdgeSamplerHook.__init__

    def _wrapped(self, dataset_name: str, split_mode: str) -> None:
        if split_mode not in ("val", "test"):
            raise ValueError(f'split_mode must be "val" or "test", got: {split_mode}')

        try:
            from tgb.linkproppred.negative_sampler import NegativeEdgeSampler  # noqa: PLC0415
            from tgb.utils.info import PROJ_DIR  # noqa: PLC0415
        except ImportError as e:
            raise ImportError(
                f"TGB required for {self.__class__.__name__}, try `pip install py-tgb`"
            ) from e

        try:
            from tgb.utils.info import DATA_VERSION_DICT  # noqa: PLC0415
        except ImportError:
            DATA_VERSION_DICT = {}

        if not dataset_name.startswith("tgbl-"):
            raise ValueError(
                "TGBNegativeEdgeSamplerHook should only be registered for "
                f'"tgbl-xxx" datasets, but got: {dataset_name}'
            )

        neg_sampler = NegativeEdgeSampler(dataset_name=dataset_name)
        short = TGB_LINK_CANONICAL_TO_PYTGB.get(dataset_name)
        if short:
            root = Path(PROJ_DIR + "datasets") / short
            fname_prefix = short
        else:
            root = Path(PROJ_DIR + "datasets") / dataset_name.replace("-", "_")
            fname_prefix = dataset_name
        ver = DATA_VERSION_DICT.get(dataset_name, 1)
        version_suffix = f"_v{ver}" if ver > 1 else ""
        ns_fname = root / f"{fname_prefix}_{split_mode}_ns{version_suffix}.pkl"
        neg_module.logger.debug(
            "Loading %s split (neg_sampler.load_eval_set) for dataset: %s from file: %s",
            split_mode,
            dataset_name,
            ns_fname,
        )
        neg_sampler.load_eval_set(fname=str(ns_fname), split_mode=split_mode)
        self.neg_sampler = neg_sampler
        self.split_mode = split_mode

    TGBNegativeEdgeSamplerHook.__init__ = _wrapped  # type: ignore[method-assign]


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
_patch_tgb_negative_hook_paths()

from tgm import DGBatch, DGraph
from tgm.constants import PADDED_NODE_ID
from tgm.data import DGData, DGDataLoader
from tgm.data.split import SplitStrategy, TemporalRatioSplit
from tgm.hooks import HookManager, RecencyNeighborHook, StatelessHook
from tgm.nn import EdgeBankPredictor, LinkPredictor, TemporalAttention, Time2Vec
from tgm.util.logging import _get_logger, pretty_number_format

_log = _get_logger(__name__)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Custom train/val/test split (OASIS)
# ============================================================

@dataclass
class ChronologicalCountRatioSplit(SplitStrategy):
    """70/15/15 split on edge rows sorted by time (avoids starving val/test)."""

    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total}")

    def apply(self, data: DGData) -> Tuple[DGData, DGData, DGData]:
        edge_times = data.time[data.edge_mask]
        n = int(edge_times.shape[0])
        order = torch.argsort(edge_times, stable=True)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)

        train_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        val_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        test_b = torch.zeros(n, dtype=torch.bool, device=edge_times.device)
        train_b[order[:n_train]] = True
        val_b[order[n_train:n_train + n_val]] = True
        test_b[order[n_train + n_val:]] = True

        return (
            self._masked_copy(data, train_b),
            self._masked_copy(data, val_b),
            self._masked_copy(data, test_b),
        )


# ============================================================
# Shared metric helpers
# ============================================================

def compute_mrr(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor) -> float:
    y_pred_all = torch.cat([y_pred_pos.unsqueeze(0), y_pred_neg])
    ranks = (y_pred_all >= y_pred_pos).sum().item()
    return 1.0 / ranks if ranks > 0 else 0.0


def compute_hits_at_k(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor, k: int) -> float:
    y_pred_all = torch.cat([y_pred_pos.unsqueeze(0), y_pred_neg])
    rank = (y_pred_all >= y_pred_pos).sum().item()
    return 1.0 if rank <= k else 0.0


def compute_ranking_metrics(y_pred_pos: torch.Tensor, y_pred_neg: torch.Tensor) -> dict:
    return {
        "mrr": compute_mrr(y_pred_pos, y_pred_neg),
        "hits@1": compute_hits_at_k(y_pred_pos, y_pred_neg, 1),
        "hits@3": compute_hits_at_k(y_pred_pos, y_pred_neg, 3),
        "hits@10": compute_hits_at_k(y_pred_pos, y_pred_neg, 10),
    }


def average_ranking_metrics(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {"mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0}
    return {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}


# ============================================================
# Shared model components
# ============================================================

class MergeLayer(nn.Module):
    def __init__(self, in_dim1, in_dim2, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim1 + in_dim2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x1, x2):
        return self.fc2(F.relu(self.fc1(torch.cat([x1, x2], dim=1))))


class TGATEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, time_dim, embed_dim,
                 num_layers, n_heads=2, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        # Must match TemporalAttention edge_dim; neighbor tensors can be 0-wide when DGData has no edge_x.
        self.edge_dim = edge_dim
        self.time_encoder = Time2Vec(time_dim=time_dim)
        self.attn = nn.ModuleList()
        self.merge_layers = nn.ModuleList()
        for i in range(num_layers):
            self.attn.append(TemporalAttention(
                n_heads=n_heads,
                node_dim=node_dim if i == 0 else embed_dim,
                edge_dim=edge_dim,
                time_dim=time_dim,
                dropout=dropout,
            ))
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
                edge_feat = batch.nbr_edge_x[i]
                efd = edge_feat.shape[-1]
                if efd < self.edge_dim:
                    edge_feat = F.pad(edge_feat, (0, self.edge_dim - efd))
                elif efd > self.edge_dim:
                    edge_feat = edge_feat[..., : self.edge_dim]
                out = self.attn[j - 1](
                    node_feat=z[j - 1][i],
                    time_feat=self.time_encoder(torch.zeros(num_nodes, device=device)),
                    nbr_node_feat=z[j - 1][i + 1].reshape(num_nodes, num_nbr, -1),
                    edge_feat=edge_feat,
                    valid_nbr_mask=batch.nbr_nids[i] != PADDED_NODE_ID,
                    nbr_time_feat=self.time_encoder(
                        batch.seed_times[i][:, None] - batch.nbr_edge_time[i]
                    ),
                )
                z[j][i] = self.merge_layers[j - 1](out, z[0][i])
        return z[self.num_layers][0]


class SimpleGCNEncoder(nn.Module):
    """Snapshot-based GCN (DTDG approach) for link prediction."""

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

    def forward_on_edges(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)

    def forward(self, batch: DGBatch, node_feat: torch.Tensor):
        edge_index = torch.stack([batch.edge_src, batch.edge_dst], dim=0)
        return self.forward_on_edges(node_feat, edge_index)


# ============================================================
# Shared training / eval loops (link prediction)
# ============================================================

def _train_link_epoch(
    loader,
    encoder,
    decoder,
    opt,
    use_neighbor_sampling=True,
    max_batches: int | None = None,
):
    encoder.train()
    decoder.train()
    total_loss = 0.0
    node_x = loader.dgraph.static_node_x

    for bi, batch in enumerate(tqdm(loader, desc="  Train", leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        opt.zero_grad()
        if use_neighbor_sampling:
            z = encoder(batch, node_x)
            z_src, z_dst, z_neg = torch.chunk(z, 3)
        else:
            z = encoder(batch, node_x)
            z_src = z[batch.edge_src]
            z_dst = z[batch.edge_dst]
            neg_idx = torch.randint(0, node_x.shape[0], batch.edge_src.shape, device=z.device)
            z_neg = z[neg_idx]

        pos_logits = decoder(z_src, z_dst)
        neg_logits = decoder(z_src, z_neg)
        loss = F.binary_cross_entropy_with_logits(
            pos_logits, torch.ones_like(pos_logits)
        )
        loss += F.binary_cross_entropy_with_logits(
            neg_logits, torch.zeros_like(neg_logits)
        )
        loss.backward()
        opt.step()
        total_loss += float(loss)
    return total_loss


# ============================================================
# OASIS-specific negative sampler hook
# ============================================================

class RandomNegativeSamplerHook(StatelessHook):
    """Random negative destination sampling for non-TGB datasets."""

    def __init__(self, num_nodes: int, num_neg_eval: int = 50):
        self.num_nodes = num_nodes
        self.num_neg_eval = num_neg_eval

    requires = {"edge_src", "edge_dst", "edge_time"}
    produces = {"neg", "neg_time", "neg_batch_list"}

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        n = batch.edge_src.shape[0]
        dev = batch.edge_src.device
        batch.neg = torch.randint(0, self.num_nodes, (n,), device=dev)
        batch.neg_time = batch.edge_time.clone()
        batch.neg_batch_list = [
            torch.randint(0, self.num_nodes, (self.num_neg_eval,), device=dev)
            for _ in range(n)
        ]
        return batch


# ============================================================
# OASIS link prediction
# ============================================================

@torch.no_grad()
def _eval_oasis_ranking(loader, encoder, decoder, num_nodes,
                        num_neg=50, use_neighbor_sampling=True,
                        gcn_es=None, gcn_ed=None):
    encoder.eval()
    decoder.eval()
    all_metrics: list[dict] = []
    node_x = loader.dgraph.static_node_x

    z_fixed = None
    if not use_neighbor_sampling and gcn_es is not None:
        z_fixed = encoder.forward_on_edges(
            node_x, torch.stack([gcn_es, gcn_ed], dim=0)
        )

    for batch in tqdm(loader, desc="  Eval", leave=False):
        if use_neighbor_sampling:
            z = encoder(batch, node_x)
            n_edges = batch.edge_src.shape[0]
            for idx in range(n_edges):
                z_src = z[3 * idx]
                z_pos = z[3 * idx + 1]
                neg_pool = [z[3 * j + k] for j in range(n_edges) for k in [1, 2] if j != idx]
                if not neg_pool:
                    continue
                cands = torch.stack(neg_pool)
                k = min(num_neg, cands.shape[0])
                perm = torch.randperm(cands.shape[0], device=z.device)[:k]
                z_neg = cands[perm]
                y_pos = decoder(z_src.unsqueeze(0), z_pos.unsqueeze(0)).sigmoid().squeeze()
                y_neg = decoder(z_src.unsqueeze(0).expand(k, -1), z_neg).sigmoid().squeeze()
                if y_neg.dim() == 0:
                    y_neg = y_neg.unsqueeze(0)
                all_metrics.append(compute_ranking_metrics(y_pos, y_neg))
        else:
            z = z_fixed if z_fixed is not None else encoder(batch, node_x)
            for idx in range(batch.edge_src.shape[0]):
                neg_ids = torch.randint(0, num_nodes, (num_neg,), device=z.device)
                all_dst = torch.cat([batch.edge_dst[idx:idx + 1], neg_ids])
                src_rep = batch.edge_src[idx].expand(len(all_dst))
                y_pred = decoder(z[src_rep], z[all_dst]).sigmoid().squeeze()
                all_metrics.append(compute_ranking_metrics(y_pred[0], y_pred[1:]))

    return average_ranking_metrics(all_metrics)


def run_edgebank_oasis(train_data, val_data, test_data, num_nodes, device, bsize):
    print("\n--- EdgeBank (OASIS) ---")
    train_dg = DGraph(train_data, device=device)
    val_dg   = DGraph(val_data,   device=device)
    test_dg  = DGraph(test_data,  device=device)
    train_mat = train_dg.materialize(materialize_features=False)
    model = EdgeBankPredictor(train_mat.edge_src, train_mat.edge_dst, train_mat.edge_time)

    results = {}
    for split_name, dg in [("val", val_dg), ("test", test_dg)]:
        loader = DGDataLoader(dg, batch_size=bsize)
        all_metrics: list[dict] = []
        for batch in tqdm(loader, desc=f"  EdgeBank {split_name}"):
            for idx in range(batch.edge_src.shape[0]):
                neg_ids = torch.randint(0, num_nodes, (50,), device=device)
                all_dst = torch.cat([batch.edge_dst[idx:idx + 1], neg_ids])
                y_pred = model(batch.edge_src[idx].expand(len(all_dst)), all_dst)
                all_metrics.append(compute_ranking_metrics(y_pred[0], y_pred[1:]))
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        avg = average_ranking_metrics(all_metrics)
        for k, v in avg.items():
            results[f"{split_name}_{k}"] = v
        print(f"  {split_name} MRR={avg['mrr']:.4f}  H@1={avg['hits@1']:.4f}  "
              f"H@3={avg['hits@3']:.4f}  H@10={avg['hits@10']:.4f}")
    return results


def run_tgat_oasis(train_data, val_data, test_data, full_data, device, args):
    print("\n--- TGAT (OASIS) ---")
    train_dg = DGraph(train_data, device=device)
    val_dg   = DGraph(val_data,   device=device)
    test_dg  = DGraph(test_data,  device=device)

    n_nbrs = [10, 10]
    neg_hook = RandomNegativeSamplerHook(full_data.num_nodes)
    nbr_hook = RecencyNeighborHook(
        num_nbrs=n_nbrs, num_nodes=full_data.num_nodes,
        seed_nodes_keys=["edge_src", "edge_dst", "neg"],
        seed_times_keys=["edge_time", "edge_time", "neg_time"],
    )
    hm = HookManager(keys=["train", "val", "test"])
    hm.register_shared(neg_hook)
    hm.register_shared(nbr_hook)

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader   = DGDataLoader(val_dg,   args.bsize, hook_manager=hm)
    test_loader  = DGDataLoader(test_dg,  args.bsize, hook_manager=hm)

    node_dim = train_dg.static_node_x_dim or 1
    _ex = train_dg.edge_x_dim
    edge_dim = max(1, _ex if _ex is not None else 0)
    encoder = TGATEncoder(node_dim, edge_dim, 64, 64, len(n_nbrs)).to(device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)

    best_val_mrr, best_val_metrics = 0.0, {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate("train"):
            loss = _train_link_epoch(train_loader, encoder, decoder, opt, True)
        with hm.activate("val"):
            val_m = _eval_oasis_ranking(val_loader, encoder, decoder,
                                        full_data.num_nodes, use_neighbor_sampling=True)
        print(f"  Epoch {epoch}: loss={loss:.4f}  val_mrr={val_m['mrr']:.4f}")
        if val_m["mrr"] > best_val_mrr:
            best_val_mrr = val_m["mrr"]
            best_val_metrics = val_m
        if epoch < args.epochs:
            hm.reset_state()

    with hm.activate("test"):
        test_m = _eval_oasis_ranking(test_loader, encoder, decoder,
                                     full_data.num_nodes, use_neighbor_sampling=True)
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_m.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_m['mrr']:.4f}")
    return results


def run_gcn_oasis(train_data, val_data, test_data, full_data, device, args):
    print("\n--- GCN (OASIS) ---")
    train_dg = DGraph(train_data, device=device)
    val_dg   = DGraph(val_data,   device=device)
    test_dg  = DGraph(test_data,  device=device)

    neg_hook = RandomNegativeSamplerHook(full_data.num_nodes)
    hm = HookManager(keys=["train", "val", "test"])
    hm.register_shared(neg_hook)

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader   = DGDataLoader(val_dg,   args.bsize, hook_manager=hm)
    test_loader  = DGDataLoader(test_dg,  args.bsize, hook_manager=hm)

    train_mat = train_dg.materialize(materialize_features=False)
    gcn_es = train_mat.edge_src.to(device)
    gcn_ed = train_mat.edge_dst.to(device)

    node_dim = train_dg.static_node_x_dim or 1
    encoder = SimpleGCNEncoder(node_dim, 64).to(device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)

    best_val_mrr, best_val_metrics = 0.0, {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate("train"):
            loss = _train_link_epoch(train_loader, encoder, decoder, opt, False)
        with hm.activate("val"):
            val_m = _eval_oasis_ranking(val_loader, encoder, decoder,
                                        full_data.num_nodes, use_neighbor_sampling=False,
                                        gcn_es=gcn_es, gcn_ed=gcn_ed)
        print(f"  Epoch {epoch}: loss={loss:.4f}  val_mrr={val_m['mrr']:.4f}")
        if val_m["mrr"] > best_val_mrr:
            best_val_mrr = val_m["mrr"]
            best_val_metrics = val_m

    with hm.activate("test"):
        test_m = _eval_oasis_ranking(test_loader, encoder, decoder,
                                     full_data.num_nodes, use_neighbor_sampling=False,
                                     gcn_es=gcn_es, gcn_ed=gcn_ed)
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_m.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_m['mrr']:.4f}")
    return results


LINK_PRED_OASIS_METHODS = ["edgebank", "tgat", "gcn"]


def cmd_link_pred_oasis(args):
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: data not found at {data_path}")
        sys.exit(1)

    print(f"Loading OASIS data from: {data_path}")
    saved = torch.load(str(data_path), weights_only=False)
    data: DGData = saved["dgdata"]
    print(f"  Nodes: {data.num_nodes}  Events: {data.time.shape[0]}")
    print(f"  Edge types: {saved.get('edge_type_map', {})}")

    if data.static_node_x is None:
        print("  No static features — using random init.")
        data.static_node_x = torch.randn(data.num_nodes, 8)

    split = (ChronologicalCountRatioSplit() if args.split_strategy == "edge_count"
             else TemporalRatioSplit())
    train_data, val_data, test_data = data.split(split)
    print(f"  Train/Val/Test edges: "
          f"{train_data.time.shape[0]} / {val_data.time.shape[0]} / {test_data.time.shape[0]}")

    methods = args.methods or LINK_PRED_OASIS_METHODS
    run_results: dict[str, list[dict]] = defaultdict(list)

    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n====== Run {run}/{args.runs} (seed={args.seed + run - 1}) ======")
            set_seed(args.seed + run - 1)

        for method in methods:
            t0 = time.time()
            if method == "edgebank":
                res = run_edgebank_oasis(train_data, val_data, test_data,
                                         data.num_nodes, args.device, args.bsize)
            elif method == "tgat":
                res = run_tgat_oasis(train_data, val_data, test_data, data, args.device, args)
            elif method == "gcn":
                res = run_gcn_oasis(train_data, val_data, test_data, data, args.device, args)
            else:
                print(f"Unknown method: {method}")
                continue
            res["time_seconds"] = round(time.time() - t0, 2)
            run_results[method].append(res)

    all_results = _aggregate_runs(run_results)
    _save_link_pred_results(all_results, "oasis", args)
    _print_link_pred_summary(all_results)


# ============================================================
# TGB link prediction
# ============================================================

@torch.no_grad()
def _eval_tgb(
    loader,
    encoder,
    decoder,
    evaluator,
    use_neighbor_sampling=True,
    gcn_es=None,
    gcn_ed=None,
    max_batches: int | None = None,
):
    from tgm.constants import METRIC_TGB_LINKPROPPRED
    encoder.eval()
    decoder.eval()
    perf_list: list[float] = []
    hits_acc: dict[str, list[float]] = {"hits@1": [], "hits@3": [], "hits@10": []}
    node_x = loader.dgraph.static_node_x

    z_fixed = None
    if not use_neighbor_sampling and gcn_es is not None:
        z_fixed = encoder.forward_on_edges(node_x, torch.stack([gcn_es, gcn_ed], dim=0))

    for bi, batch in enumerate(tqdm(loader, desc="  Eval", leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        if use_neighbor_sampling:
            z = encoder(batch, node_x)
            id_map = {nid.item(): i for i, nid in enumerate(batch.seed_nids[0])}
        else:
            z = z_fixed if z_fixed is not None else encoder(batch, node_x)

        for idx, neg_batch in enumerate(batch.neg_batch_list):
            if use_neighbor_sampling:
                all_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
                src_ids = batch.edge_src[idx].repeat(len(all_dst))
                si = torch.tensor([id_map.get(n.item(), 0) for n in src_ids], device=z.device)
                di = torch.tensor([id_map.get(n.item(), 0) for n in all_dst], device=z.device)
                y_pred = decoder(z[si], z[di]).sigmoid()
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
            m = compute_ranking_metrics(y_pred[0], y_pred[1:])
            for k in [1, 3, 10]:
                hits_acc[f"hits@{k}"].append(m[f"hits@{k}"])

    mrr = float(np.mean(perf_list)) if perf_list else 0.0
    return {"mrr": mrr,
            **{k: float(np.mean(v)) if v else 0.0 for k, v in hits_acc.items()}}


def _cap_train_materialized(train_mat: Any, cap: int | None) -> Any:
    """Keep the first ``cap`` training edges (TGB train split is chronological)."""
    if cap is None or train_mat.edge_src.shape[0] <= cap:
        return train_mat
    cap = int(cap)
    kw = {
        "edge_src": train_mat.edge_src[:cap],
        "edge_dst": train_mat.edge_dst[:cap],
        "edge_time": train_mat.edge_time[:cap],
    }
    if train_mat.edge_x is not None:
        kw["edge_x"] = train_mat.edge_x[:cap]
    if train_mat.edge_type is not None:
        kw["edge_type"] = train_mat.edge_type[:cap]
    return replace(train_mat, **kw)


def _tgb_crop_train_dgdata(train_data: DGData, cap: int | None) -> DGData:
    """Shrink the train split to the first ``cap`` edges (chronological); link-only TGB data."""
    if cap is None:
        return train_data
    if train_data.node_x_mask is not None and train_data.node_x_mask.numel() > 0:
        print("  [tgb] WARNING: --tgb-max-train-edges ignored (train has dynamic node events).")
        return train_data
    if train_data.node_y_mask is not None and train_data.node_y_mask.numel() > 0:
        print("  [tgb] WARNING: --tgb-max-train-edges ignored (train has node label events).")
        return train_data

    dg = DGraph(train_data, device="cpu")
    # Include edge_x / edge_type in the materialized batch when present so the cropped
    # DGData stays consistent with val/test (RecencyNeighborHook sizes buffers from train_dg).
    mat = dg.materialize(materialize_features=(train_data.edge_x is not None))
    n0 = int(mat.edge_src.shape[0])
    mat = _cap_train_materialized(mat, cap)
    if int(mat.edge_src.shape[0]) == n0:
        return train_data
    ei = torch.stack([mat.edge_src, mat.edge_dst], dim=1)
    out = DGData.from_raw(
        time_delta=train_data.time_delta,
        edge_time=mat.edge_time,
        edge_index=ei,
        edge_x=mat.edge_x,
        static_node_x=train_data.static_node_x,
        edge_type=mat.edge_type,
        node_type=getattr(train_data, "node_type", None),
    )
    out._split_strategy = train_data._split_strategy
    print(
        f"  [tgb] Training split uses {mat.edge_src.shape[0]:,}/{n0:,} edges (--tgb-max-train-edges)."
    )
    return out


def _tgb_val_test_neg_hooks(dataset: str, train_dg: DGraph):
    """Official TGB precomputed negatives (*.pkl) or random fallback if files are missing."""
    from tgm.hooks import TGBNegativeEdgeSamplerHook

    try:
        return (
            TGBNegativeEdgeSamplerHook(dataset, split_mode="val"),
            TGBNegativeEdgeSamplerHook(dataset, split_mode="test"),
        )
    except FileNotFoundError as e:
        print(
            "\n  WARNING: TGB negative-sample pickles are missing (e.g. subreddits_val_ns.pkl). "
            "The default zip often includes only the edgelist; full NS files ship in the complete "
            "TGB release. Using random negative destinations — metrics are NOT comparable to the "
            f"official leaderboard.\n  ({e})\n"
        )
        rng = RandomNegativeSamplerHook(train_dg.num_nodes, num_neg_eval=50)
        return (rng, rng)


def _tgb_link_pred_recipe_hook_manager(
    dataset: str, train_dg: DGraph, nbr_hook: RecencyNeighborHook | None,
):
    """Same as tgm RecipeRegistry RECIPE_TGB_LINK_PRED, with random val/test negs if *.pkl missing."""
    from tgm.constants import RECIPE_TGB_LINK_PRED
    from tgm.hooks import HookManager, NegativeEdgeSamplerHook, RecipeRegistry

    try:
        hm = RecipeRegistry.build(RECIPE_TGB_LINK_PRED, dataset_name=dataset, train_dg=train_dg)
    except FileNotFoundError as e:
        print(
            "\n  WARNING: TGB negative-sample pickles missing; TGAT val/test use random negatives. "
            "Not comparable to official TGB benchmark.\n"
            f"  ({e})\n"
        )
        dst = train_dg.materialize(materialize_features=False).edge_dst
        lo, hi = int(dst.min()), int(dst.max()) + 1
        hm = HookManager(keys=["train", "val", "test"])
        hm.register("train", NegativeEdgeSamplerHook(low=lo, high=hi))
        rng = RandomNegativeSamplerHook(train_dg.num_nodes, num_neg_eval=50)
        hm.register("val", rng)
        hm.register("test", rng)
    if nbr_hook is not None:
        hm.register_shared(nbr_hook)
    return hm


def run_edgebank_tgb(dataset, train_dg, val_dg, test_dg, evaluator, args):
    print("\n--- EdgeBank (TGB) ---")
    print(
        "  (No training epochs: the bank is filled from train edges, then val/test run once. "
        "tgm's EdgeBank updates edges in a Python loop — large TGB splits are slow. "
        "Use --tgb-max-train-edges / --tgb-max-eval-batches for smoke tests.)"
    )
    # train_dg is already cropped when --tgb-max-train-edges is set (see cmd_link_pred_tgb).
    train_mat = train_dg.materialize(materialize_features=False)

    mem = args.edgebank_memory_mode
    wr = float(args.edgebank_window_ratio)
    model = EdgeBankPredictor(
        train_mat.edge_src,
        train_mat.edge_dst,
        train_mat.edge_time,
        memory_mode=mem,
        window_ratio=wr,
    )

    h_val, h_test = _tgb_val_test_neg_hooks(dataset, train_dg)
    hm = HookManager(keys=["val", "test"])
    hm.register("val", h_val)
    hm.register("test", h_test)

    max_batches = args.tgb_max_eval_batches
    results = {}
    for split_name, dg in [("val", val_dg), ("test", test_dg)]:
        loader = DGDataLoader(dg, args.bsize, hook_manager=hm)
        perf_list: list[float] = []
        hits_acc: dict[str, list[float]] = {"hits@1": [], "hits@3": [], "hits@10": []}
        with hm.activate(split_name):
            for batch_i, batch in enumerate(
                tqdm(loader, desc=f"  EdgeBank {split_name}")
            ):
                if max_batches is not None and batch_i >= max_batches:
                    print(
                        f"  [tgb] Stopped {split_name} after {max_batches} batches "
                        "(--tgb-max-eval-batches); metrics are partial."
                    )
                    break
                for idx, neg_batch in enumerate(batch.neg_batch_list):
                    q_src = batch.edge_src[idx].repeat(len(neg_batch) + 1)
                    q_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])
                    y_pred = model(q_src, q_dst)
                    from tgm.constants import METRIC_TGB_LINKPROPPRED
                    perf_list.append(evaluator.eval({
                        "y_pred_pos": y_pred[0], "y_pred_neg": y_pred[1:],
                        "eval_metric": [METRIC_TGB_LINKPROPPRED],
                    })[METRIC_TGB_LINKPROPPRED])
                    m = compute_ranking_metrics(y_pred[0], y_pred[1:])
                    for k in [1, 3, 10]:
                        hits_acc[f"hits@{k}"].append(m[f"hits@{k}"])
                model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        mrr = float(np.mean(perf_list)) if perf_list else 0.0
        results[f"{split_name}_mrr"] = mrr
        for k, v in hits_acc.items():
            results[f"{split_name}_{k}"] = float(np.mean(v)) if v else 0.0
        print(f"  {split_name} MRR={mrr:.4f}  "
              f"H@1={results[f'{split_name}_hits@1']:.4f}  "
              f"H@10={results[f'{split_name}_hits@10']:.4f}")
    return results


def run_tgat_tgb(dataset, full_data, train_dg, val_dg, test_dg, evaluator, args):
    print("\n--- TGAT (TGB) ---")
    n_nbrs = [10, 10]
    nbr_hook = RecencyNeighborHook(
        num_nbrs=n_nbrs, num_nodes=full_data.num_nodes,
        seed_nodes_keys=["edge_src", "edge_dst", "neg"],
        seed_times_keys=["edge_time", "edge_time", "neg_time"],
    )
    hm = _tgb_link_pred_recipe_hook_manager(dataset, train_dg, nbr_hook)
    train_key, val_key, test_key = hm.keys

    train_loader = DGDataLoader(train_dg, args.bsize, hook_manager=hm)
    val_loader   = DGDataLoader(val_dg,   args.bsize, hook_manager=hm)
    test_loader  = DGDataLoader(test_dg,  args.bsize, hook_manager=hm)

    node_dim = train_dg.static_node_x_dim or 1
    _ex = train_dg.edge_x_dim
    edge_dim = max(1, _ex if _ex is not None else 0)
    encoder = TGATEncoder(node_dim, edge_dim, 64, 64, len(n_nbrs)).to(args.device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(args.device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)

    best_val_mrr, best_val_metrics = 0.0, {}
    for epoch in range(1, args.epochs + 1):
        with hm.activate(train_key):
            loss = _train_link_epoch(
                train_loader, encoder, decoder, opt, True,
                max_batches=args.tgb_max_train_batches,
            )
        with hm.activate(val_key):
            val_m = _eval_tgb(
                val_loader, encoder, decoder, evaluator, True,
                max_batches=args.tgb_max_eval_batches,
            )
        print(f"  Epoch {epoch}: loss={loss:.4f}  val_mrr={val_m['mrr']:.4f}")
        if val_m["mrr"] > best_val_mrr:
            best_val_mrr = val_m["mrr"]
            best_val_metrics = val_m
        if epoch < args.epochs:
            hm.reset_state()

    with hm.activate(test_key):
        test_m = _eval_tgb(
            test_loader, encoder, decoder, evaluator, True,
            max_batches=args.tgb_max_eval_batches,
        )
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_m.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_m['mrr']:.4f}")
    return results


def run_gcn_tgb(dataset, full_data, train_dg, val_dg, test_dg, evaluator, args):
    print("\n--- GCN (TGB) ---")
    h_val, h_test = _tgb_val_test_neg_hooks(dataset, train_dg)
    hm = HookManager(keys=["val", "test"])
    hm.register("val", h_val)
    hm.register("test", h_test)

    train_loader = DGDataLoader(train_dg, args.bsize)
    val_loader   = DGDataLoader(val_dg,   args.bsize, hook_manager=hm)
    test_loader  = DGDataLoader(test_dg,  args.bsize, hook_manager=hm)

    train_mat = train_dg.materialize(materialize_features=False)
    gcn_es = train_mat.edge_src.to(args.device)
    gcn_ed = train_mat.edge_dst.to(args.device)

    node_dim = train_dg.static_node_x_dim or 1
    encoder = SimpleGCNEncoder(node_dim, 64).to(args.device)
    decoder = LinkPredictor(node_dim=64, hidden_dim=64).to(args.device)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=args.lr)

    best_val_mrr, best_val_metrics = 0.0, {}
    for epoch in range(1, args.epochs + 1):
        loss = _train_link_epoch(
            train_loader, encoder, decoder, opt, False,
            max_batches=args.tgb_max_train_batches,
        )
        with hm.activate("val"):
            val_m = _eval_tgb(
                val_loader, encoder, decoder, evaluator, False,
                gcn_es=gcn_es, gcn_ed=gcn_ed,
                max_batches=args.tgb_max_eval_batches,
            )
        print(f"  Epoch {epoch}: loss={loss:.4f}  val_mrr={val_m['mrr']:.4f}")
        if val_m["mrr"] > best_val_mrr:
            best_val_mrr = val_m["mrr"]
            best_val_metrics = val_m

    with hm.activate("test"):
        test_m = _eval_tgb(
            test_loader, encoder, decoder, evaluator, False,
            gcn_es=gcn_es, gcn_ed=gcn_ed,
            max_batches=args.tgb_max_eval_batches,
        )
    results = {f"val_{k}": v for k, v in best_val_metrics.items()}
    results.update({f"test_{k}": v for k, v in test_m.items()})
    print(f"  Best val MRR={best_val_mrr:.4f}  Test MRR={test_m['mrr']:.4f}")
    return results


LINK_PRED_TGB_METHODS = ["edgebank", "tgat", "gcn"]


def _tgb_evaluator_dataset_name(canonical: str) -> str:
    """tgb.Evaluator keys match py-tgb DATA_EVAL_METRIC_DICT (short names), not tgbl-* paper names."""
    try:
        from tgb.utils.info import DATA_EVAL_METRIC_DICT  # noqa: PLC0415
    except ImportError:
        return canonical
    if canonical in DATA_EVAL_METRIC_DICT:
        return canonical
    mapped = TGB_LINK_CANONICAL_TO_PYTGB.get(canonical)
    if mapped is not None and mapped in DATA_EVAL_METRIC_DICT:
        return mapped
    return canonical


def cmd_link_pred_tgb(args):
    from tgb.linkproppred.evaluate import Evaluator

    print(f"Loading TGB dataset: {args.dataset}")
    full_data = DGData.from_tgb(args.dataset)
    if full_data.static_node_x is None:
        full_data.static_node_x = torch.randn(full_data.num_nodes, 8, device=args.device)

    train_data, val_data, test_data = full_data.split()
    train_data = _tgb_crop_train_dgdata(train_data, args.tgb_max_train_edges)
    train_dg = DGraph(train_data, device=args.device)
    val_dg   = DGraph(val_data,   device=args.device)
    test_dg  = DGraph(test_data,  device=args.device)
    evaluator = Evaluator(name=_tgb_evaluator_dataset_name(args.dataset))

    print(f"  Nodes: {full_data.num_nodes}")
    print(f"  Train/Val/Test edges: "
          f"{train_data.time.shape[0]} / {val_data.time.shape[0]} / {test_data.time.shape[0]}")

    methods = args.methods or LINK_PRED_TGB_METHODS
    run_results: dict[str, list[dict]] = defaultdict(list)

    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n====== Run {run}/{args.runs} (seed={args.seed + run - 1}) ======")
            set_seed(args.seed + run - 1)

        for method in methods:
            t0 = time.time()
            if method == "edgebank":
                res = run_edgebank_tgb(args.dataset, train_dg, val_dg, test_dg, evaluator, args)
            elif method == "tgat":
                res = run_tgat_tgb(args.dataset, full_data, train_dg, val_dg, test_dg, evaluator, args)
            elif method == "gcn":
                res = run_gcn_tgb(args.dataset, full_data, train_dg, val_dg, test_dg, evaluator, args)
            else:
                print(f"Unknown method: {method}")
                continue
            res["time_seconds"] = round(time.time() - t0, 2)
            run_results[method].append(res)

    all_results = _aggregate_runs(run_results)
    _save_link_pred_results(all_results, args.dataset, args)
    _print_link_pred_summary(all_results)


# ============================================================
# Node prediction — OASIS only (accuracy + F1)
#
# Predicts fixed agent properties from accumulated interaction
# patterns. Ground-truth labels come from the simulation so
# this is impossible on real datasets. Framed in the paper as
# a unique capability of OASIS, not compared against TGB.
# ============================================================

NODE_PRED_METHODS = ["gcn", "sage", "mlp"]


def _build_snapshot(edge_time, edge_src, edge_dst, t_max, num_nodes, device):
    mask = edge_time <= t_max
    src, dst = edge_src[mask], edge_dst[mask]
    edge_index = torch.stack(
        [torch.cat([src, dst]), torch.cat([dst, src])], dim=0
    ).long().to(device)
    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[src] = True
    node_mask[dst] = True
    return edge_index, node_mask


class _GNNEncoder(nn.Module):
    def __init__(self, arch: str, in_channels: int, hidden: int, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        if arch == "gcn":
            from torch_geometric.nn import GCNConv
            self.conv1 = GCNConv(in_channels, hidden)
            self.conv2 = GCNConv(hidden, hidden)
        else:
            from torch_geometric.nn import SAGEConv
            self.conv1 = SAGEConv(in_channels, hidden)
            self.conv2 = SAGEConv(hidden, hidden)
        self.bn = nn.BatchNorm1d(hidden)

    def forward(self, x, edge_index):
        x = F.dropout(F.relu(self.bn(self.conv1(x, edge_index))),
                      p=self.dropout, training=self.training)
        return F.relu(self.conv2(x, edge_index))


class _MLPEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(),
        )

    def forward(self, x, edge_index):
        return self.net(x)


def _node_metrics(logits, labels, mask):
    preds = logits[mask].argmax(-1).cpu().numpy()
    true  = labels[mask].cpu().numpy()
    return {
        "accuracy":    float(accuracy_score(true, preds)),
        "f1_macro":    float(f1_score(true, preds, average="macro",    zero_division=0)),
        "f1_weighted": float(f1_score(true, preds, average="weighted", zero_division=0)),
    }


def run_node_method(method_name, node_x, labels, snapshots, num_classes, args):
    print(f"\n--- {method_name.upper()} ---")
    device = args.device
    train_ei, train_mask = snapshots["train"]
    val_ei,   val_mask   = snapshots["val"]
    test_ei,  test_mask  = snapshots["test"]

    encoder = (_MLPEncoder(node_x.shape[1], args.hidden, args.dropout)
               if method_name == "mlp"
               else _GNNEncoder(method_name, node_x.shape[1], args.hidden, args.dropout)
               ).to(device)
    head = nn.Linear(args.hidden, num_classes).to(device)
    opt  = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=args.wd
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val_f1, best_val_m = 0.0, {}
    best_enc_st, best_head_st = {}, {}
    for epoch in range(1, args.epochs + 1):
        encoder.train(); head.train()
        opt.zero_grad()
        loss = F.cross_entropy(head(encoder(node_x, train_ei))[train_mask], labels[train_mask])
        loss.backward(); opt.step(); sched.step()

        if epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            encoder.eval(); head.eval()
            with torch.no_grad():
                val_m = _node_metrics(head(encoder(node_x, val_ei)), labels, val_mask)
            if val_m["f1_macro"] >= best_val_f1:
                best_val_f1 = val_m["f1_macro"]
                best_val_m  = val_m
                best_enc_st  = {k: v.clone() for k, v in encoder.state_dict().items()}
                best_head_st = {k: v.clone() for k, v in head.state_dict().items()}
            if args.verbose:
                print(f"  Epoch {epoch:3d}: loss={loss.item():.4f}  "
                      f"val_acc={val_m['accuracy']:.4f}  val_f1={val_m['f1_macro']:.4f}")

    encoder.load_state_dict(best_enc_st); head.load_state_dict(best_head_st)
    encoder.eval(); head.eval()
    with torch.no_grad():
        test_m = _node_metrics(head(encoder(node_x, test_ei)), labels, test_mask)

    print(f"  Best val  acc={best_val_m.get('accuracy',0):.4f}  "
          f"F1-mac={best_val_m.get('f1_macro',0):.4f}  "
          f"F1-w={best_val_m.get('f1_weighted',0):.4f}")
    print(f"  Test      acc={test_m['accuracy']:.4f}  "
          f"F1-mac={test_m['f1_macro']:.4f}  "
          f"F1-w={test_m['f1_weighted']:.4f}")
    return {**{f"val_{k}": v for k, v in best_val_m.items()},
            **{f"test_{k}": v for k, v in test_m.items()}}


def cmd_node_pred(args):
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: data not found at {data_path}")
        sys.exit(1)

    saved  = torch.load(str(data_path), weights_only=False)
    dgdata = saved["dgdata"]
    nldict = saved.get("node_labels")
    if nldict is None:
        print("ERROR: node_labels not found. Re-run: python scripts/oasis_to_tgm.py")
        sys.exit(1)

    device = args.device
    ltype  = args.label_type
    labels = nldict[ltype].to(device)
    cnames = nldict.get(f"_{ltype}_names", [])
    n_cls  = int(labels.max().item()) + 1
    n_unique = int(labels.unique().numel())

    node_x = (dgdata.static_node_x if dgdata.static_node_x is not None
               else torch.zeros(dgdata.num_nodes, 8)).to(device)

    mask  = dgdata.edge_mask
    times = dgdata.time[mask].float().to(device)
    srcs  = dgdata.edge_index[:, 0].to(device)
    dsts  = dgdata.edge_index[:, 1].to(device)
    t_min, t_max_ = times.min().item(), times.max().item()
    t_span = t_max_ - t_min

    snapshots = {
        sp: _build_snapshot(times, srcs, dsts, t_min + fr * t_span, dgdata.num_nodes, device)
        for sp, fr in [("train", 0.70), ("val", 0.85), ("test", 1.0)]
    }

    print(f"\nLabel type : {ltype}   label range 0..{n_cls - 1}  distinct labels: {n_unique}")
    if cnames:
        cnts = torch.bincount(labels.cpu(), minlength=n_cls)
        for name, c in zip(cnames, cnts.tolist()):
            print(f"  '{name}': {c} nodes")
    for sp, (_, mask_) in snapshots.items():
        print(f"  {sp} snapshot: {mask_.sum().item()} nodes visible")

    if n_unique < 2:
        print(
            "\nERROR: Node classification needs at least two distinct labels. "
            "With a single class, accuracy/F1 are always perfect and loss is always zero.\n"
            "Common causes:\n"
            "  - behavior_type: every profile used the same value (or defaulted to 'lurker' in oasis_to_tgm.py).\n"
            "  - primary_topic: empty interested_topics everywhere.\n"
            "  - activity: all nodes have the same degree (rare).\n"
            "Try another --label-type, or enrich user JSON and re-run scripts/oasis_to_tgm.py.\n"
            "To force a run anyway (e.g. debugging), pass --allow-single-class.",
            file=sys.stderr,
        )
        if not args.allow_single_class:
            sys.exit(1)
        print("\nWARNING: --allow-single-class set; continuing with uninformative metrics.", file=sys.stderr)

    methods     = args.methods or NODE_PRED_METHODS
    run_results: dict[str, list[dict]] = defaultdict(list)
    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n====== Run {run}/{args.runs} (seed={args.seed + run - 1}) ======")
            set_seed(args.seed + run - 1)
        for method in methods:
            t0  = time.time()
            res = run_node_method(method, node_x, labels, snapshots, n_cls, args)
            res["time_seconds"] = round(time.time() - t0, 2)
            run_results[method].append(res)

    all_results = _aggregate_runs(run_results)

    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    slug = ltype.replace("_", "-")
    out_path = results_dir / f"oasis_node_pred_{slug}_results.json"
    with open(str(out_path), "w") as f:
        json.dump({"label_type": ltype, "class_names": cnames,
                   "num_classes": n_cls, "results": all_results}, f, indent=2)
    print(f"\nResults saved to: {out_path}")

    print(f"\n=== Summary: node prediction ({ltype}) ===")
    header = (f"  {'Method':8s}  {'Val Acc':>8}  {'Val F1-mac':>10}  "
              f"{'Test Acc':>8}  {'Test F1-mac':>10}  {'Time':>7}")
    print(header); print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        std = f"±{res.get('test_f1_macro_std',0):.3f}" if "test_f1_macro_std" in res else ""
        print(f"  {method:8s}  {res.get('val_accuracy',0):8.4f}  "
              f"{res.get('val_f1_macro',0):10.4f}  "
              f"{res.get('test_accuracy',0):8.4f}  "
              f"{res.get('test_f1_macro',0):10.4f}{std:8s}  "
              f"{res.get('time_seconds',0):6.1f}s")


# ============================================================
# Shared utilities
# ============================================================

def _aggregate_runs(run_results: dict) -> dict:
    all_results = {}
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
    return all_results


def _save_link_pred_results(all_results: dict, dataset_name: str, args) -> None:
    results_dir = PROJECT_ROOT / "results" / "metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{dataset_name}_link_pred_results.json"
    existing = {}
    if out_path.exists():
        with open(str(out_path)) as f:
            existing = json.load(f)
    existing.update(all_results)
    with open(str(out_path), "w") as f:
        json.dump(existing, f, indent=2)
    print(f"\nResults saved to: {out_path}")


def _print_link_pred_summary(all_results: dict) -> None:
    print("\n=== Summary ===")
    header = (f"  {'Method':12s}  {'Val MRR':>8}  {'Test MRR':>8}  "
              f"{'H@1':>6}  {'H@3':>6}  {'H@10':>6}  {'Time':>7}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for method, res in all_results.items():
        std = f"±{res.get('test_mrr_std',0):.3f}" if "test_mrr_std" in res else ""
        print(f"  {method:12s}  {res.get('val_mrr',0):8.4f}  "
              f"{res.get('test_mrr',0):8.4f}{std:6s}  "
              f"{res.get('test_hits@1',0):6.4f}  "
              f"{res.get('test_hits@3',0):6.4f}  "
              f"{res.get('test_hits@10',0):6.4f}  "
              f"{res.get('time_seconds',0):6.1f}s")


# ============================================================
# Argument parsing
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Unified TGL evaluation: link prediction and node classification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- Shared args ----
    def add_shared(p):
        p.add_argument("--device", type=str, default="cuda")
        p.add_argument("--epochs", type=int, default=10)
        p.add_argument("--bsize", type=int, default=200)
        p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--runs", type=int, default=1,
                       help="Independent runs for mean±std reporting")

    # ---- link-pred ----
    lp = sub.add_parser("link-pred", help="Link prediction (MRR, Hits@K)")
    lp.add_argument("--source", type=str, required=True, choices=["oasis", "tgb"],
                    help="Data source: oasis (custom) or tgb (benchmark)")
    lp.add_argument("--data", type=str, default="data/processed/oasis_tgm.pt",
                    help="[oasis] Path to OASIS .pt file")
    lp.add_argument(
        "--dataset",
        type=str,
        default="tgbl-subreddit",
        help=(
            "[tgb] Paper-style name (tgbl-*) is mapped to py-tgb storage names "
            "(e.g. tgbl-subreddit -> subreddits). Requires a compatible py-tgb build."
        ),
    )
    lp.add_argument("--methods", nargs="+", default=None,
                    choices=LINK_PRED_OASIS_METHODS,
                    help=f"Methods to run (default: all). Choices: {LINK_PRED_OASIS_METHODS}")
    lp.add_argument("--split-strategy", type=str, default="edge_count",
                    choices=["edge_count", "time_span"],
                    help="[oasis] How to split train/val/test")
    lp.add_argument(
        "--tgb-max-train-edges",
        type=int,
        default=None,
        help="[tgb] Use only the first N training edges (time order) for all methods: "
             "rebuilds a smaller train split (TGAT/GCN/EdgeBank). Smoke / dev only; not full-benchmark.",
    )
    lp.add_argument(
        "--tgb-max-train-batches",
        type=int,
        default=None,
        help="[tgb, TGAT/GCN] Stop each training epoch after this many mini-batches (partial epoch).",
    )
    lp.add_argument(
        "--tgb-max-eval-batches",
        type=int,
        default=None,
        help="[tgb] Stop each val/test pass after this many loader batches (EdgeBank, TGAT, GCN). "
             "Partial metrics.",
    )
    lp.add_argument(
        "--edgebank-memory-mode",
        type=str,
        default="unlimited",
        choices=["unlimited", "fixed"],
        help="[tgb, EdgeBank] unlimited keeps all past edges; fixed uses a sliding time window.",
    )
    lp.add_argument(
        "--edgebank-window-ratio",
        type=float,
        default=0.15,
        help="[tgb, EdgeBank] Window length as a fraction of the observed time span (fixed memory only).",
    )
    add_shared(lp)

    # ---- node-pred ----
    np_ = sub.add_parser(
        "node-pred",
        help="Node classification on OASIS using ground-truth agent labels "
             "(behavior_type, MBTI, topic, activity). Accuracy + F1. "
             "OASIS-unique; not compared against TGB.",
    )
    np_.add_argument("--data", type=str, default="data/processed/oasis_tgm.pt",
                     help="Path to OASIS .pt file")
    np_.add_argument("--label-type", type=str, default="behavior_type",
                     choices=["behavior_type", "mbti", "primary_topic", "activity"],
                     help="Which agent property to predict: "
                          "behavior_type (6-class), mbti (16-class), "
                          "primary_topic (15-class), activity (3-class)")
    np_.add_argument("--methods", nargs="+", default=None, choices=NODE_PRED_METHODS,
                     help=f"Models to run (default: all). Choices: {NODE_PRED_METHODS}")
    np_.add_argument("--hidden", type=int, default=64)
    np_.add_argument("--wd", type=float, default=5e-4, help="Weight decay")
    np_.add_argument("--dropout", type=float, default=0.3)
    np_.add_argument("--verbose", action="store_true")
    np_.add_argument(
        "--allow-single-class",
        action="store_true",
        help="Run even when all nodes share one label (metrics are meaningless).",
    )
    add_shared(np_)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    set_seed(args.seed)

    if args.command == "link-pred":
        if args.source == "oasis":
            cmd_link_pred_oasis(args)
        else:
            cmd_link_pred_tgb(args)
    elif args.command == "node-pred":
        cmd_node_pred(args)


if __name__ == "__main__":
    main()
