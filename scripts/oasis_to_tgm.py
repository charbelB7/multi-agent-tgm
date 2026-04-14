"""
Convert an OASIS SQLite database into a TGM-compatible DGData object.

Reads follow, like, comment, and repost events from the OASIS database,
maps them to temporal edges between users, and saves the result as a
TGM DGData pickle for downstream TGL evaluation.

Usage:
    python scripts/oasis_to_tgm.py --db-path data/oasis_simulation.db
    python scripts/oasis_to_tgm.py --db-path data/oasis_simulation.db --output data/processed/oasis_tgm.pt
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EDGE_TYPE_MAP = {"follow": 0, "like": 1, "comment": 2, "repost": 3}

BEHAVIOR_TYPE_MAP = {
    "lurker": 0,
    "engager": 1,
    "active_poster": 2,
    "curator": 3,
    "socializer": 4,
    "provocateur": 5,
}

MBTI_TYPES = [
    "ISTJ", "ISFJ", "INFJ", "INTJ", "ISTP", "ISFP", "INFP", "INTP",
    "ESTP", "ESFP", "ENFP", "ENTP", "ESTJ", "ESFJ", "ENFJ", "ENTJ",
]
MBTI_TO_IDX = {m: i for i, m in enumerate(MBTI_TYPES)}

# MBTI encoded as 4 independent binary axes (each letter is dim 0 vs 1)
#   E=1/I=0,  S=1/N=0,  T=1/F=0,  J=1/P=0
def mbti_to_dims(mbti: str) -> list[float]:
    if len(mbti) != 4:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        1.0 if mbti[0] == "E" else 0.0,
        1.0 if mbti[1] == "S" else 0.0,
        1.0 if mbti[2] == "T" else 0.0,
        1.0 if mbti[3] == "J" else 0.0,
    ]

TOPIC_CATEGORIES = [
    "Economics", "Business", "Information Technology",
    "Culture & Society", "Politics", "Fun", "General News",
]

# Feature layout (14 dims):
#   age, gender, E/I, S/N, T/F, J/P, country_hash,
#   topic_Economics, topic_Business, topic_IT,
#   topic_Culture&Society, topic_Politics, topic_Fun, topic_GeneralNews
NODE_FEAT_DIM = 7 + len(TOPIC_CATEGORIES)  # 14


def load_oasis_db(db_path: str) -> dict:
    """Extract all relevant tables from the OASIS SQLite database."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    tables = {}
    for table_name in ["user", "post", "follow", "like", "comment", "trace"]:
        try:
            df = pd.read_sql_query(f"SELECT * FROM '{table_name}'", conn)
            tables[table_name] = df
            print(f"  Loaded '{table_name}': {len(df)} rows")
        except Exception as e:
            print(f"  Warning: could not load '{table_name}': {e}")
            tables[table_name] = pd.DataFrame()

    conn.close()
    return tables


def parse_datetime_to_unix(series: pd.Series) -> np.ndarray:
    """Convert OASIS DATETIME strings to integer unix timestamps."""
    ts = pd.to_datetime(series, errors="coerce")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    unix = (ts.dt.tz_localize("UTC") - epoch).dt.total_seconds()
    return unix.fillna(0).astype(np.int64).values


def extract_edges(tables: dict) -> pd.DataFrame:
    """
    Extract temporal edge events from OASIS tables.

    Creates user-to-user edges for:
    - follow: follower -> followee
    - like: liker -> post author
    - comment: commenter -> post author
    - repost: reposter -> original post author
    """
    edges = []

    # --- Follow edges ---
    follow_df = tables.get("follow", pd.DataFrame())
    if not follow_df.empty and "created_at" in follow_df.columns:
        timestamps = parse_datetime_to_unix(follow_df["created_at"])
        for i, row in follow_df.iterrows():
            edges.append({
                "time": timestamps[i],
                "src": int(row["follower_id"]),
                "dst": int(row["followee_id"]),
                "edge_type": EDGE_TYPE_MAP["follow"],
            })

    # --- Like edges (user -> post author) ---
    like_df = tables.get("like", pd.DataFrame())
    post_df = tables.get("post", pd.DataFrame())
    if not like_df.empty and not post_df.empty and "created_at" in like_df.columns:
        post_author = dict(zip(post_df["post_id"], post_df["user_id"]))
        timestamps = parse_datetime_to_unix(like_df["created_at"])
        for i, row in like_df.iterrows():
            author = post_author.get(row["post_id"])
            if author is not None and int(row["user_id"]) != int(author):
                edges.append({
                    "time": timestamps[i],
                    "src": int(row["user_id"]),
                    "dst": int(author),
                    "edge_type": EDGE_TYPE_MAP["like"],
                })

    # --- Comment edges (commenter -> post author) ---
    comment_df = tables.get("comment", pd.DataFrame())
    if not comment_df.empty and not post_df.empty and "created_at" in comment_df.columns:
        post_author = dict(zip(post_df["post_id"], post_df["user_id"]))
        timestamps = parse_datetime_to_unix(comment_df["created_at"])
        for i, row in comment_df.iterrows():
            author = post_author.get(row["post_id"])
            if author is not None and int(row["user_id"]) != int(author):
                edges.append({
                    "time": timestamps[i],
                    "src": int(row["user_id"]),
                    "dst": int(author),
                    "edge_type": EDGE_TYPE_MAP["comment"],
                })

    # --- Repost edges (reposter -> original post author) ---
    if not post_df.empty and "original_post_id" in post_df.columns:
        reposts = post_df[post_df["original_post_id"].notna()].copy()
        if not reposts.empty:
            post_author = dict(zip(post_df["post_id"], post_df["user_id"]))
            timestamps = parse_datetime_to_unix(reposts["created_at"])
            for i, (_, row) in enumerate(reposts.iterrows()):
                orig_author = post_author.get(row["original_post_id"])
                if orig_author is not None and int(row["user_id"]) != int(orig_author):
                    edges.append({
                        "time": timestamps[i],
                        "src": int(row["user_id"]),
                        "dst": int(orig_author),
                        "edge_type": EDGE_TYPE_MAP["repost"],
                    })

    if not edges:
        print("WARNING: No edges extracted! The simulation may not have generated interactions.")
        return pd.DataFrame(columns=["time", "src", "dst", "edge_type"])

    edge_df = pd.DataFrame(edges)
    edge_df = edge_df.sort_values("time").reset_index(drop=True)
    return edge_df


def remap_node_ids(edge_df: pd.DataFrame) -> tuple:
    """Remap user IDs to contiguous 0-indexed node IDs."""
    all_nodes = sorted(set(edge_df["src"].tolist() + edge_df["dst"].tolist()))
    node_map = {old: new for new, old in enumerate(all_nodes)}
    edge_df["src"] = edge_df["src"].map(node_map)
    edge_df["dst"] = edge_df["dst"].map(node_map)
    return edge_df, node_map


def load_static_features(profile_path: str, node_map: dict) -> torch.Tensor | None:
    """
    Load user profiles from JSON and build static node feature vectors.

    Feature layout (NODE_FEAT_DIM = 14):
      [age, gender, E/I, S/N, T/F, J/P, country_hash,
       topic_Economics, topic_Business, topic_IT,
       topic_Culture&Society, topic_Politics, topic_Fun, topic_GeneralNews]

    MBTI is encoded as 4 independent binary axes rather than a single scalar
    index, which preserves the semantic distance between personality types.
    All 7 topic categories are included as separate binary features.
    """
    if not Path(profile_path).exists():
        return None

    with open(profile_path, "r", encoding="utf-8") as f:
        profiles = json.load(f)

    features = torch.zeros(len(node_map), NODE_FEAT_DIM)

    for i, profile in enumerate(profiles):
        oasis_id = i + 1  # OASIS user IDs are 1-indexed
        if oasis_id not in node_map:
            continue
        node_idx = node_map[oasis_id]

        age = profile.get("age", 25) / 100.0
        gender = 1.0 if profile.get("gender", "").lower() == "female" else 0.0
        mbti_dims = mbti_to_dims(profile.get("mbti", ""))
        country_hash = hash(profile.get("country", "")) % 100 / 100.0

        topics = set(profile.get("interested_topics", []))
        topic_vec = [1.0 if t in topics else 0.0 for t in TOPIC_CATEGORIES]

        features[node_idx] = torch.tensor(
            [age, gender] + mbti_dims + [country_hash] + topic_vec,
            dtype=torch.float32,
        )

    return features


def extract_node_labels(
    profile_path: str,
    node_map: dict,
    edge_df: pd.DataFrame,
) -> dict[str, torch.Tensor]:
    """
    Build integer node-label tensors for node-level prediction tasks.

    Returns a dict with keys:
      - "behavior_type"  : LongTensor[N]  0-5 agent archetype class
      - "mbti"           : LongTensor[N]  0-15 MBTI class
      - "primary_topic"  : LongTensor[N]  0-(T-1) index of first interested topic
      - "activity"       : LongTensor[N]  0=low / 1=mid / 2=high (tertile of degree)

    Nodes with no profile entry default to class 0 for profile-derived labels.
    Activity is always computable from edge_df.

    Label metadata (class-name lists) is also returned so evaluation scripts
    can display human-readable names.
    """
    num_nodes = len(node_map)

    behavior_labels = torch.zeros(num_nodes, dtype=torch.long)
    mbti_labels = torch.zeros(num_nodes, dtype=torch.long)
    topic_labels = torch.zeros(num_nodes, dtype=torch.long)

    all_topics: list[str] = []  # filled from profiles; order = first-seen

    if Path(profile_path).exists():
        with open(profile_path, "r", encoding="utf-8") as f:
            profiles = json.load(f)

        topic_to_idx: dict[str, int] = {}

        for i, profile in enumerate(profiles):
            oasis_id = i + 1  # OASIS user IDs are 1-indexed
            if oasis_id not in node_map:
                continue
            node_idx = node_map[oasis_id]

            # Behavior type
            bt = profile.get("behavior_type", "lurker")
            behavior_labels[node_idx] = BEHAVIOR_TYPE_MAP.get(bt, 0)

            # MBTI
            mbti = profile.get("mbti", "ISTJ")
            mbti_labels[node_idx] = MBTI_TO_IDX.get(mbti, 0)

            # Primary topic (first entry in interested_topics list)
            topics = profile.get("interested_topics", [])
            if topics:
                t = topics[0]
                if t not in topic_to_idx:
                    topic_to_idx[t] = len(topic_to_idx)
                    all_topics.append(t)
                topic_labels[node_idx] = topic_to_idx[t]
    else:
        print(f"  WARNING: profile path {profile_path} not found; using zero labels.")

    # Activity label: tertile split of node degree (in-degree + out-degree)
    degree = torch.zeros(num_nodes, dtype=torch.long)
    for node_id in edge_df["src"].tolist():
        degree[node_id] += 1
    for node_id in edge_df["dst"].tolist():
        degree[node_id] += 1

    sorted_deg = degree.sort().values
    t1 = sorted_deg[num_nodes // 3].item()
    t2 = sorted_deg[2 * num_nodes // 3].item()
    activity_labels = torch.where(
        degree <= t1,
        torch.zeros_like(degree),
        torch.where(degree <= t2, torch.ones_like(degree), torch.full_like(degree, 2)),
    )

    return {
        "behavior_type": behavior_labels,
        "mbti": mbti_labels,
        "primary_topic": topic_labels,
        "activity": activity_labels,
        # Metadata for display
        "_behavior_type_names": list(BEHAVIOR_TYPE_MAP.keys()),
        "_mbti_names": MBTI_TYPES,
        "_primary_topic_names": all_topics,
        "_activity_names": ["low", "mid", "high"],
    }


def build_dgdata(edge_df: pd.DataFrame, static_node_x: torch.Tensor | None):
    """Build a TGM DGData object from the edge DataFrame."""
    from tgm.data import DGData

    edge_time = torch.tensor(edge_df["time"].values, dtype=torch.int64)
    edge_index = torch.tensor(
        edge_df[["src", "dst"]].values, dtype=torch.int64
    )
    edge_type = torch.tensor(edge_df["edge_type"].values, dtype=torch.int64)

    # One-hot encode edge types as edge features
    num_edge_types = len(EDGE_TYPE_MAP)
    edge_x = torch.zeros(len(edge_df), num_edge_types, dtype=torch.float32)
    for i, et in enumerate(edge_df["edge_type"].values):
        edge_x[i, et] = 1.0

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        edge_x=edge_x,
        edge_type=edge_type,
        static_node_x=static_node_x,
    )
    return data


def main(args):
    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"ERROR: Database not found at {db_path}")
        print("Run the simulation first: python scripts/run_oasis_simulation.py")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading OASIS database: {db_path}")
    tables = load_oasis_db(str(db_path))

    print("\nExtracting temporal edges...")
    edge_df = extract_edges(tables)
    print(f"  Total edges: {len(edge_df)}")

    if edge_df.empty:
        print("No edges found. Cannot build TGM data.")
        sys.exit(1)

    for etype, eidx in EDGE_TYPE_MAP.items():
        count = (edge_df["edge_type"] == eidx).sum()
        print(f"    {etype}: {count}")

    print("\nRemapping node IDs...")
    edge_df, node_map = remap_node_ids(edge_df)
    print(f"  Num nodes: {len(node_map)}")

    profile_path = args.profile_path or str(PROJECT_ROOT / "data" / "reddit" / "user_data_36.json")
    print(f"\nLoading static node features from: {profile_path}")
    static_node_x = load_static_features(profile_path, node_map)
    if static_node_x is not None:
        print(f"  Feature shape: {static_node_x.shape}")

    print("\nBuilding TGM DGData...")
    data = build_dgdata(edge_df, static_node_x)
    print(f"  DGData built successfully")
    print(f"  Num events: {data.time.shape[0]}")
    print(f"  Num nodes: {data.num_nodes}")

    print("\nExtracting node labels...")
    node_labels = extract_node_labels(profile_path, node_map, edge_df)
    bt_counts = torch.bincount(node_labels["behavior_type"], minlength=len(BEHAVIOR_TYPE_MAP))
    for name, count in zip(BEHAVIOR_TYPE_MAP.keys(), bt_counts.tolist()):
        print(f"  behavior_type '{name}': {count} nodes")
    act_counts = torch.bincount(node_labels["activity"], minlength=3)
    for name, count in zip(["low", "mid", "high"], act_counts.tolist()):
        print(f"  activity '{name}': {count} nodes")

    torch.save({
        "dgdata": data,
        "node_map": node_map,
        "edge_type_map": EDGE_TYPE_MAP,
        "node_labels": node_labels,
    }, str(output_path))
    print(f"\nSaved to: {output_path}")

    # Also save the edge DataFrame as CSV for inspection
    csv_path = output_path.with_suffix(".csv")
    edge_df.to_csv(str(csv_path), index=False)
    print(f"Edge CSV saved to: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert OASIS DB to TGM DGData")
    parser.add_argument(
        "--db-path", type=str, default="data/oasis_simulation.db",
        help="Path to OASIS SQLite database",
    )
    parser.add_argument(
        "--output", type=str, default="data/processed/oasis_tgm.pt",
        help="Output path for TGM data",
    )
    parser.add_argument(
        "--profile-path", type=str, default=None,
        help="Path to user profile JSON (default: data/reddit/user_data_36.json)",
    )
    args = parser.parse_args()
    main(args)
