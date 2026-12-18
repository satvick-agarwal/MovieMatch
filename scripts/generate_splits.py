"""
scripts/generate_splits.py
==========================
MovieMatch -- Phase 3: Generate evaluation splits A and B.

Outputs to data/splits/:
  split_a_train.csv      -- training interactions (574 users, all but last 10)
  split_a_query.csv      -- query interactions (574 users, last 10 per user)
  split_b_train.csv      -- train-user interactions (80%)
  split_b_val_support.csv / val_query.csv  -- val user support/query (10%)
  split_b_test_support.csv / test_query.csv -- test user support/query (10%)
  split_metadata.json    -- counts and parameters

Run: python scripts/generate_splits.py
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT  = Path(__file__).resolve().parent.parent
MAPPING    = REPO_ROOT / "data" / "processed" / "movielens_catalog_mapping.csv"
ML_RATINGS = REPO_ROOT / "data" / "raw" / "ml-latest-small" / "ratings.csv"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

SEED             = 42
MIN_INTERACTIONS = 20   # Split A: exclude users below this
QUERY_SIZE       = 10   # Split A: last N interactions are query
TRAIN_RATIO      = 0.80 # Split B
VAL_RATIO        = 0.10
MIN_EVAL_ITEMS   = 4    # Split B: discard val/test users with fewer items


def load_mapped_ratings():
    mapping = pd.read_csv(MAPPING)
    mapped_ids = set(mapping["ml_movie_id"].tolist())
    r = pd.read_csv(ML_RATINGS)
    r = r[r["movieId"].isin(mapped_ids)].copy()
    r = r.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    return r, mapping


def make_split_a(r):
    user_counts = r.groupby("userId").size()
    eligible = user_counts[user_counts >= MIN_INTERACTIONS].index
    ra = r[r["userId"].isin(eligible)].copy()

    # rank from end (0 = last interaction)
    ra["_rfe"] = ra.groupby("userId").cumcount(ascending=False)
    query = ra[ra["_rfe"] < QUERY_SIZE].drop(columns=["_rfe"])
    train = ra[ra["_rfe"] >= QUERY_SIZE].drop(columns=["_rfe"])

    # Verify no leakage: every query timestamp > every train timestamp (per user)
    q_min = query.groupby("userId")["timestamp"].min()
    t_max = train.groupby("userId")["timestamp"].max()
    common = q_min.index.intersection(t_max.index)
    leaks = (q_min[common] <= t_max[common]).sum()
    if leaks > 0:
        print("  WARNING: %d users have query timestamp <= train timestamp (tied timestamps)" % leaks)

    return train, query, eligible.tolist()


def split_by_time(df):
    df = df.sort_values("timestamp").reset_index(drop=True)
    mid = max(1, len(df) // 2)
    return df.iloc[:mid].copy(), df.iloc[mid:].copy()


def make_split_b(r):
    rng = np.random.default_rng(SEED)
    users = sorted(r["userId"].unique().tolist())
    perm = rng.permutation(users).tolist()
    n = len(perm)
    n_train = int(TRAIN_RATIO * n)
    n_val   = int(VAL_RATIO * n)

    train_users = set(perm[:n_train])
    val_users   = set(perm[n_train:n_train + n_val])
    test_users  = set(perm[n_train + n_val:])

    train = r[r["userId"].isin(train_users)].copy()

    def gather(users):
        sups, qrys = [], []
        for uid in sorted(users):
            udf = r[r["userId"] == uid]
            if len(udf) >= MIN_EVAL_ITEMS:
                sup, qry = split_by_time(udf)
                sups.append(sup)
                qrys.append(qry)
        return (pd.concat(sups).reset_index(drop=True) if sups else pd.DataFrame(),
                pd.concat(qrys).reset_index(drop=True) if qrys else pd.DataFrame())

    val_sup,  val_qry  = gather(val_users)
    test_sup, test_qry = gather(test_users)

    return train, val_sup, val_qry, test_sup, test_qry, train_users, val_users, test_users


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    print("MovieMatch -- Generating evaluation splits")
    print("==========================================")

    r, mapping = load_mapped_ratings()
    print("Mapped ratings: %d  |  users: %d  |  movies: %d" % (
        len(r), r["userId"].nunique(), r["movieId"].nunique()))

    # --- Split A ---
    print("\n[Split A] Temporal leave-last-%d-out" % QUERY_SIZE)
    a_train, a_query, a_users = make_split_a(r)
    print("  Eligible users (>=%d interactions): %d" % (MIN_INTERACTIONS, len(a_users)))
    print("  Train interactions : %d" % len(a_train))
    print("  Query interactions : %d" % len(a_query))
    q_pos = (a_query["rating"] >= 4.0).sum()
    print("  Query positives (>=4.0): %d  (%.1f%%)" % (q_pos, 100*q_pos/len(a_query)))

    # --- Split B ---
    print("\n[Split B] User-disjoint 80/10/10  (seed=%d)" % SEED)
    b_train, b_vs, b_vq, b_ts, b_tq, b_tu, b_vu, b_eu = make_split_b(r)
    print("  Train  users: %d  |  interactions: %d" % (len(b_tu), len(b_train)))
    print("  Val    users: %d  |  evaluated: %d  |  query: %d" % (
        len(b_vu), b_vq["userId"].nunique() if len(b_vq) else 0, len(b_vq)))
    print("  Test   users: %d  |  evaluated: %d  |  query: %d" % (
        len(b_eu), b_tq["userId"].nunique() if len(b_tq) else 0, len(b_tq)))

    # Save
    a_train.to_csv(SPLITS_DIR / "split_a_train.csv", index=False)
    a_query.to_csv(SPLITS_DIR / "split_a_query.csv", index=False)
    b_train.to_csv(SPLITS_DIR / "split_b_train.csv", index=False)
    b_vs.to_csv(SPLITS_DIR / "split_b_val_support.csv", index=False)
    b_vq.to_csv(SPLITS_DIR / "split_b_val_query.csv", index=False)
    b_ts.to_csv(SPLITS_DIR / "split_b_test_support.csv", index=False)
    b_tq.to_csv(SPLITS_DIR / "split_b_test_query.csv", index=False)

    meta = {
        "seed": SEED,
        "positive_threshold": 4.0,
        "candidate_pool_size": 100,
        "n_negatives": 99,
        "split_a": {
            "min_interactions": MIN_INTERACTIONS,
            "query_size": QUERY_SIZE,
            "users": len(a_users),
            "train_interactions": len(a_train),
            "query_interactions": len(a_query),
            "query_positives": int(q_pos),
        },
        "split_b": {
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "min_eval_items": MIN_EVAL_ITEMS,
            "train_users": len(b_tu),
            "val_users_total": len(b_vu),
            "val_users_evaluated": int(b_vq["userId"].nunique()) if len(b_vq) else 0,
            "test_users_total": len(b_eu),
            "test_users_evaluated": int(b_tq["userId"].nunique()) if len(b_tq) else 0,
            "train_interactions": len(b_train),
            "val_query_interactions": len(b_vq),
            "test_query_interactions": len(b_tq),
        },
    }
    with open(SPLITS_DIR / "split_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved to %s" % SPLITS_DIR)


if __name__ == "__main__":
    main()
