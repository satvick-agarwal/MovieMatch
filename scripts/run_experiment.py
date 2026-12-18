"""
scripts/run_experiment.py
=========================
MovieMatch -- Phase 3: Train and evaluate all models.

Models:
  1. Random baseline
  2. Popularity baseline (by training interaction count)
  3. IMDb-score baseline
  4. Content-based baseline (sentence-transformer embedding cosine similarity)
  5. Regularized Matrix Factorization (MF) -- torch, BCE + L2 reg
  6. Neural Collaborative Filtering (NeuMF) -- torch, GMF + MLP

Evaluation:
  - Split A: historical-user temporal hold-out (574 users)
  - Split B: user-disjoint new-user hold-out (61 val + 61 test users)
  - Metrics: HR@5, HR@10, NDCG@5, NDCG@10
  - Candidate pool: 1 positive + 99 sampled negatives

Artifacts saved to: artifacts/dev/

Usage:
  python scripts/run_experiment.py [--quick]  # --quick runs fewer epochs
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SPLITS_DIR = REPO_ROOT / "data" / "splits"
PROC_DIR   = REPO_ROOT / "data" / "processed"
ART_DIR    = REPO_ROOT / "artifacts" / "dev"
EMB_PATH   = REPO_ROOT / "data" / "movie_embeddings.npy"
MAPPING    = PROC_DIR / "movielens_catalog_mapping.csv"
ENRICHED   = PROC_DIR / "movies_enriched.csv"

SEED = 42
POS_THRESHOLD = 4.0
N_NEG_EVAL = 99
K_LIST = [5, 10]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================================
# Data Loading
# ============================================================================

def load_all():
    mapping  = pd.read_csv(MAPPING)
    enriched = pd.read_csv(ENRICHED)
    embeddings = np.load(EMB_PATH).astype(np.float32)

    a_train = pd.read_csv(SPLITS_DIR / "split_a_train.csv")
    a_query = pd.read_csv(SPLITS_DIR / "split_a_query.csv")
    b_train = pd.read_csv(SPLITS_DIR / "split_b_train.csv")
    b_val_sup = pd.read_csv(SPLITS_DIR / "split_b_val_support.csv")
    b_val_qry = pd.read_csv(SPLITS_DIR / "split_b_val_query.csv")
    b_tst_sup = pd.read_csv(SPLITS_DIR / "split_b_test_support.csv")
    b_tst_qry = pd.read_csv(SPLITS_DIR / "split_b_test_query.csv")

    # ml_movie_id -> catalog_row_idx (= embedding row)
    ml_to_row = dict(zip(mapping["ml_movie_id"], mapping["catalog_row_idx"]))
    # ml_movie_id -> tmdb_id
    ml_to_tmdb = dict(zip(mapping["ml_movie_id"], mapping["tmdb_id"]))
    # tmdb_id -> imdb_rating
    tmdb_to_imdb = dict(zip(enriched["id"], enriched["imdb_rating"]))

    item_pool = set(mapping["ml_movie_id"].tolist())

    return {
        "mapping": mapping,
        "enriched": enriched,
        "embeddings": embeddings,
        "ml_to_row": ml_to_row,
        "ml_to_tmdb": ml_to_tmdb,
        "tmdb_to_imdb": tmdb_to_imdb,
        "item_pool": item_pool,
        "a_train": a_train,
        "a_query": a_query,
        "b_train": b_train,
        "b_val_sup": b_val_sup,
        "b_val_qry": b_val_qry,
        "b_tst_sup": b_tst_sup,
        "b_tst_qry": b_tst_qry,
    }


# ============================================================================
# Evaluation utilities
# ============================================================================

def dcg_at_k(rank_of_positive, k):
    if rank_of_positive <= k:
        return 1.0 / math.log2(rank_of_positive + 1)
    return 0.0


def evaluate_scoring_fn(score_fn, query_df, full_history_df, item_pool,
                        seed=SEED, n_neg=N_NEG_EVAL, k_list=K_LIST,
                        support_df=None):
    """
    score_fn(user_id, item_ids, support_items) -> np.array of scores
      support_items: list of ml_movie_ids from user's support set (for cold-start)
    """
    rng = np.random.default_rng(seed)
    metrics = {f"HR@{k}": [] for k in k_list}
    metrics.update({f"NDCG@{k}": [] for k in k_list})

    # Build full history per user (train + query, for neg exclusion)
    all_hist = full_history_df.groupby("userId")["movieId"].apply(set).to_dict()
    query_hist = query_df.groupby("userId")["movieId"].apply(set).to_dict()

    # Support per user if provided
    support_map = {}
    if support_df is not None and len(support_df):
        support_map = support_df.groupby("userId")["movieId"].apply(list).to_dict()

    avail_neg_pool = list(item_pool)

    for user_id, uq in query_df.groupby("userId"):
        pos_items = uq[uq["rating"] >= POS_THRESHOLD]["movieId"].tolist()
        if not pos_items:
            continue

        # Items to exclude from negatives (all seen by this user)
        exclude = all_hist.get(user_id, set()) | query_hist.get(user_id, set())
        neg_pool = [i for i in avail_neg_pool if i not in exclude]

        if len(neg_pool) < n_neg:
            continue

        support_items = support_map.get(user_id, [])

        for pos_item in pos_items:
            neg_sample = rng.choice(neg_pool, size=n_neg, replace=False).tolist()
            candidates = [pos_item] + neg_sample

            scores = score_fn(user_id, candidates, support_items)
            ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
            ranked_items = [item for item, _ in ranked]

            for k in k_list:
                if pos_item in ranked_items[:k]:
                    rank = ranked_items.index(pos_item) + 1
                    metrics[f"HR@{k}"].append(1.0)
                    metrics[f"NDCG@{k}"].append(dcg_at_k(rank, k))
                else:
                    metrics[f"HR@{k}"].append(0.0)
                    metrics[f"NDCG@{k}"].append(0.0)

    return {k: (float(np.mean(v)) if v else 0.0) for k, v in metrics.items()}


# ============================================================================
# Baseline Models
# ============================================================================

class RandomBaseline:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)

    def score(self, user_id, item_ids, support_items=None):
        return self.rng.random(len(item_ids))


class PopularityBaseline:
    def __init__(self, train_df):
        counts = train_df.groupby("movieId").size()
        self.pop = counts.to_dict()
        self.max_pop = max(counts.values) if len(counts) else 1

    def score(self, user_id, item_ids, support_items=None):
        return np.array([self.pop.get(i, 0) / self.max_pop for i in item_ids])


class ImdbBaseline:
    def __init__(self, ml_to_tmdb, tmdb_to_imdb):
        self.ml_to_tmdb = ml_to_tmdb
        self.tmdb_to_imdb = tmdb_to_imdb

    def score(self, user_id, item_ids, support_items=None):
        scores = []
        for i in item_ids:
            tmdb = self.ml_to_tmdb.get(i, -1)
            scores.append(self.tmdb_to_imdb.get(tmdb, 0.0))
        return np.array(scores, dtype=np.float32)


class ContentBaseline:
    """
    User profile = mean of embeddings of support/training interactions.
    Score = cosine similarity with candidate item embeddings.
    """
    def __init__(self, train_df, ml_to_row, embeddings):
        self.ml_to_row = ml_to_row
        self.emb = embeddings  # (30000, 384) float32, already L2-normalized

        # Precompute user profiles from training interactions
        self.profiles = {}
        for uid, grp in train_df.groupby("userId"):
            rows = [ml_to_row[m] for m in grp["movieId"].tolist() if m in ml_to_row]
            if rows:
                vec = self.emb[rows].mean(axis=0)
                norm = np.linalg.norm(vec)
                self.profiles[uid] = vec / norm if norm > 0 else vec

    def _user_vec(self, user_id, support_items):
        # Use precomputed profile, or compute from support for cold-start
        if user_id in self.profiles:
            return self.profiles[user_id]
        if support_items:
            rows = [self.ml_to_row[m] for m in support_items if m in self.ml_to_row]
            if rows:
                vec = self.emb[rows].mean(axis=0)
                norm = np.linalg.norm(vec)
                return vec / norm if norm > 0 else vec
        return None

    def score(self, user_id, item_ids, support_items=None):
        u_vec = self._user_vec(user_id, support_items or [])
        if u_vec is None:
            return np.zeros(len(item_ids))
        rows = np.array([self.ml_to_row.get(i, 0) for i in item_ids])
        item_vecs = self.emb[rows]  # (N, 384)
        return item_vecs @ u_vec   # cosine sim since both are L2-normalized


# ============================================================================
# ID Encoder (maps original IDs to consecutive integers)
# ============================================================================

class IDEncoder:
    def __init__(self, ids):
        unique = sorted(set(ids))
        self.enc = {v: i for i, v in enumerate(unique)}
        self.n = len(unique)

    def encode(self, ids):
        return [self.enc.get(i, 0) for i in ids]


# ============================================================================
# Matrix Factorization Model
# ============================================================================

class MFModel(nn.Module):
    def __init__(self, n_users, n_items, n_factors=32):
        super().__init__()
        self.u_emb = nn.Embedding(n_users, n_factors)
        self.v_emb = nn.Embedding(n_items, n_factors)
        self.u_bias = nn.Embedding(n_users, 1)
        self.v_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.u_emb.weight, std=0.01)
        nn.init.normal_(self.v_emb.weight, std=0.01)
        nn.init.zeros_(self.u_bias.weight)
        nn.init.zeros_(self.v_bias.weight)

    def forward(self, u_ids, v_ids):
        u = self.u_emb(u_ids)
        v = self.v_emb(v_ids)
        ub = self.u_bias(u_ids).squeeze(1)
        vb = self.v_bias(v_ids).squeeze(1)
        return (u * v).sum(dim=1) + ub + vb

    def reg_loss(self, u_ids, v_ids):
        return (self.u_emb(u_ids).pow(2).mean() +
                self.v_emb(v_ids).pow(2).mean())


def build_training_tensors(train_df, user_enc, item_enc, n_neg_train=4):
    """Fully vectorised: positive + negative pairs, no Python-level for loop."""
    rng = np.random.default_rng(SEED)
    n_items = item_enc.n

    pos_u = np.array([user_enc.enc.get(u, 0) for u in train_df["userId"]], dtype=np.int64)
    pos_v = np.array([item_enc.enc.get(v, 0) for v in train_df["movieId"]], dtype=np.int64)
    n_pos = len(pos_u)

    # Build per-user seen-item boolean mask shape=(n_users, n_items) as dict of arrays
    # Use a compact set per user — only used for collision detection, not full mask.
    user_seen = {}
    for uid_enc, vid_enc in zip(pos_u.tolist(), pos_v.tolist()):
        user_seen.setdefault(uid_enc, set()).add(vid_enc)

    # Draw all negatives at once
    neg_u = np.repeat(pos_u, n_neg_train)
    neg_v = rng.integers(0, n_items, size=n_pos * n_neg_train, dtype=np.int64)

    # Vectorised collision detection and batch re-draw (two passes is enough;
    # expected collision rate = mean(|seen_u|) / n_items ≈ 133/5058 ≈ 2.6%)
    for _pass in range(3):
        # Build a boolean mask of collisions without Python loop
        # Vectorised: for each (neg_u[i], neg_v[i]), is neg_v[i] in user_seen[neg_u[i]]?
        # Since user_seen is a dict of sets, we must iterate but only over COLLISION rows.
        collision = np.zeros(len(neg_u), dtype=bool)
        for uid_enc, seen in user_seen.items():
            if not seen:
                continue
            rows = (neg_u == uid_enc)
            seen_arr = np.array(list(seen), dtype=np.int64)
            # Check if neg_v[rows] is in seen_arr
            collision[rows] = np.isin(neg_v[rows], seen_arr)
        n_collisions = collision.sum()
        if n_collisions == 0:
            break
        neg_v[collision] = rng.integers(0, n_items, size=n_collisions, dtype=np.int64)

    users  = np.concatenate([pos_u, neg_u])
    items  = np.concatenate([pos_v, neg_v])
    labels = np.concatenate([np.ones(n_pos, dtype=np.float32),
                              np.zeros(n_pos * n_neg_train, dtype=np.float32)])
    perm = rng.permutation(len(users))
    return (torch.from_numpy(users[perm]),
            torch.from_numpy(items[perm]),
            torch.from_numpy(labels[perm]))


def train_mf(train_df, user_enc, item_enc, n_factors=32, reg=0.01,
             lr=0.001, n_epochs=15, batch_size=512, verbose=True):
    model = MFModel(user_enc.n, item_enc.n, n_factors)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.BCEWithLogitsLoss()

    u_t, v_t, y_t = build_training_tensors(train_df, user_enc, item_enc)
    ds = TensorDataset(u_t, v_t, y_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        for u_b, v_b, y_b in dl:
            opt.zero_grad()
            logits = model(u_b, v_b)
            loss = criterion(logits, y_b) + reg * model.reg_loss(u_b, v_b)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if verbose and (epoch + 1) % 5 == 0:
            print("    epoch %2d/%d  loss=%.4f" % (epoch+1, n_epochs, total_loss/len(dl)))

    return model


class MFScorer:
    def __init__(self, model, user_enc, item_enc, ml_to_row, embeddings):
        self.model = model
        self.user_enc = user_enc
        self.item_enc = item_enc
        self.ml_to_row = ml_to_row
        self.emb = embeddings  # for cold-start fallback

    def score(self, user_id, item_ids, support_items=None):
        self.model.eval()
        with torch.no_grad():
            u_enc = self.user_enc.enc.get(user_id)
            if u_enc is None:
                # Cold-start: use content-based from support items
                return self._cold_start(item_ids, support_items or [])

            u_t = torch.LongTensor([u_enc] * len(item_ids))
            v_t = torch.LongTensor([self.item_enc.enc.get(i, 0) for i in item_ids])
            logits = self.model(u_t, v_t)
            return logits.numpy()

    def _cold_start(self, item_ids, support_items):
        rows = [self.ml_to_row[m] for m in support_items if m in self.ml_to_row]
        if not rows:
            return np.zeros(len(item_ids))
        u_vec = self.emb[rows].mean(axis=0)
        norm = np.linalg.norm(u_vec)
        if norm > 0:
            u_vec /= norm
        item_rows = np.array([self.ml_to_row.get(i, 0) for i in item_ids])
        return self.emb[item_rows] @ u_vec


# ============================================================================
# NeuMF Model
# ============================================================================

class NeuMF(nn.Module):
    def __init__(self, n_users, n_items, embed_dim=32, mlp_dims=(64, 32, 16)):
        super().__init__()
        # GMF
        self.gmf_u = nn.Embedding(n_users, embed_dim)
        self.gmf_v = nn.Embedding(n_items, embed_dim)
        # MLP
        self.mlp_u = nn.Embedding(n_users, embed_dim)
        self.mlp_v = nn.Embedding(n_items, embed_dim)

        layers = []
        in_d = embed_dim * 2
        for out_d in mlp_dims:
            layers += [nn.Linear(in_d, out_d), nn.ReLU(), nn.Dropout(0.1)]
            in_d = out_d
        self.mlp_layers = nn.Sequential(*layers)

        self.out = nn.Linear(embed_dim + mlp_dims[-1], 1)

        for emb in [self.gmf_u, self.gmf_v, self.mlp_u, self.mlp_v]:
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, u_ids, v_ids):
        gmf_out = self.gmf_u(u_ids) * self.gmf_v(v_ids)
        mlp_in  = torch.cat([self.mlp_u(u_ids), self.mlp_v(v_ids)], dim=1)
        mlp_out = self.mlp_layers(mlp_in)
        combined = torch.cat([gmf_out, mlp_out], dim=1)
        return self.out(combined).squeeze(1)

    def reg_loss(self, u_ids, v_ids):
        return (self.gmf_u(u_ids).pow(2).mean() + self.gmf_v(v_ids).pow(2).mean() +
                self.mlp_u(u_ids).pow(2).mean() + self.mlp_v(v_ids).pow(2).mean())


def train_ncf(train_df, user_enc, item_enc, embed_dim=32, mlp_dims=(64,32,16),
              reg=0.01, lr=0.001, n_epochs=15, batch_size=512, verbose=True):
    model = NeuMF(user_enc.n, item_enc.n, embed_dim, mlp_dims)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.BCEWithLogitsLoss()

    u_t, v_t, y_t = build_training_tensors(train_df, user_enc, item_enc)
    ds = TensorDataset(u_t, v_t, y_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        for u_b, v_b, y_b in dl:
            opt.zero_grad()
            logits = model(u_b, v_b)
            loss = criterion(logits, y_b) + reg * model.reg_loss(u_b, v_b)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if verbose and (epoch + 1) % 5 == 0:
            print("    epoch %2d/%d  loss=%.4f" % (epoch+1, n_epochs, total_loss/len(dl)))

    return model


class NCFScorer:
    def __init__(self, model, user_enc, item_enc, ml_to_row, embeddings):
        self.model = model
        self.user_enc = user_enc
        self.item_enc = item_enc
        self.ml_to_row = ml_to_row
        self.emb = embeddings

    def score(self, user_id, item_ids, support_items=None):
        self.model.eval()
        with torch.no_grad():
            u_enc = self.user_enc.enc.get(user_id)
            if u_enc is None:
                return self._cold_start(item_ids, support_items or [])
            u_t = torch.LongTensor([u_enc] * len(item_ids))
            v_t = torch.LongTensor([self.item_enc.enc.get(i, 0) for i in item_ids])
            return self.model(u_t, v_t).numpy()

    def _cold_start(self, item_ids, support_items):
        rows = [self.ml_to_row[m] for m in support_items if m in self.ml_to_row]
        if not rows:
            return np.zeros(len(item_ids))
        u_vec = self.emb[rows].mean(axis=0)
        norm = np.linalg.norm(u_vec)
        if norm > 0:
            u_vec /= norm
        item_rows = np.array([self.ml_to_row.get(i, 0) for i in item_ids])
        return self.emb[item_rows] @ u_vec


# ============================================================================
# Hyperparameter search (using Split B val)
# ============================================================================

def tune_mf(b_train, b_val_sup, b_val_qry, item_pool, ml_to_row, embeddings,
            n_epochs=12, batch_size=512, quick=False):
    configs = [(16, 0.1, 0.001), (32, 0.01, 0.001), (32, 0.1, 0.001)]
    if quick:
        configs = [(32, 0.01, 0.001)]
        n_epochs = 5

    all_users = sorted(
        set(b_train["userId"]) | set(b_val_sup["userId"]) | set(b_val_qry["userId"])
    )
    user_enc = IDEncoder(all_users)
    all_items = sorted(set(b_train["movieId"]) |
                       set(b_val_qry["movieId"]) | set(b_val_sup["movieId"]))
    item_enc = IDEncoder(all_items)

    best_hr10, best_cfg, best_model = -1, None, None

    full_history = pd.concat([b_train, b_val_sup, b_val_qry], ignore_index=True)

    for factors, reg, lr in configs:
        print("  MF factors=%d reg=%.3f lr=%.4f" % (factors, reg, lr))
        model = train_mf(b_train, user_enc, item_enc,
                         n_factors=factors, reg=reg, lr=lr,
                         n_epochs=n_epochs, batch_size=batch_size, verbose=False)
        scorer = MFScorer(model, user_enc, item_enc, ml_to_row, embeddings)
        res = evaluate_scoring_fn(
            scorer.score, b_val_qry, full_history, item_pool,
            support_df=b_val_sup
        )
        hr10 = res["HR@10"]
        print("    val HR@10=%.4f  NDCG@10=%.4f" % (hr10, res["NDCG@10"]))
        if hr10 > best_hr10:
            best_hr10, best_cfg, best_model = hr10, (factors, reg, lr), model

    print("  Best MF config: factors=%d reg=%.3f lr=%.4f" % best_cfg)
    return best_cfg, user_enc, item_enc


def tune_ncf(b_train, b_val_sup, b_val_qry, item_pool, ml_to_row, embeddings,
             n_epochs=12, batch_size=512, quick=False):
    configs = [(32, (64,32,16), 0.01, 0.001), (32, (64,32,16), 0.001, 0.001)]
    if quick:
        configs = [(32, (64,32,16), 0.01, 0.001)]
        n_epochs = 5

    all_users = sorted(
        set(b_train["userId"]) | set(b_val_sup["userId"]) | set(b_val_qry["userId"])
    )
    user_enc = IDEncoder(all_users)
    all_items = sorted(set(b_train["movieId"]) |
                       set(b_val_qry["movieId"]) | set(b_val_sup["movieId"]))
    item_enc = IDEncoder(all_items)

    best_hr10, best_cfg = -1, None
    full_history = pd.concat([b_train, b_val_sup, b_val_qry], ignore_index=True)

    for embed_dim, mlp_dims, reg, lr in configs:
        print("  NCF embed=%d mlp=%s reg=%.3f" % (embed_dim, str(mlp_dims), reg))
        model = train_ncf(b_train, user_enc, item_enc,
                          embed_dim=embed_dim, mlp_dims=mlp_dims,
                          reg=reg, lr=lr, n_epochs=n_epochs,
                          batch_size=batch_size, verbose=False)
        scorer = NCFScorer(model, user_enc, item_enc, ml_to_row, embeddings)
        res = evaluate_scoring_fn(
            scorer.score, b_val_qry, full_history, item_pool,
            support_df=b_val_sup
        )
        hr10 = res["HR@10"]
        print("    val HR@10=%.4f  NDCG@10=%.4f" % (hr10, res["NDCG@10"]))
        if hr10 > best_hr10:
            best_hr10, best_cfg = hr10, (embed_dim, mlp_dims, reg, lr)

    print("  Best NCF config: embed=%d mlp=%s reg=%.3f" % (best_cfg[0], str(best_cfg[1]), best_cfg[2]))
    return best_cfg, user_enc, item_enc


# ============================================================================
# Main
# ============================================================================

def fmt(results, k_list=K_LIST):
    parts = []
    for k in k_list:
        parts.append("HR@%d=%.4f" % (k, results.get("HR@%d" % k, 0)))
        parts.append("NDCG@%d=%.4f" % (k, results.get("NDCG@%d" % k, 0)))
    return "  ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Fewer epochs for faster testing")
    args = parser.parse_args()

    n_epochs_main  = 5 if args.quick else 20
    n_epochs_tune  = 3 if args.quick else 12
    batch_size = 512

    print("MovieMatch -- Phase 3 Experiment")
    print("=" * 60)
    print("Mode: %s" % ("QUICK" if args.quick else "FULL"))

    data = load_all()
    item_pool    = data["item_pool"]
    ml_to_row    = data["ml_to_row"]
    ml_to_tmdb   = data["ml_to_tmdb"]
    tmdb_to_imdb = data["tmdb_to_imdb"]
    embeddings   = data["embeddings"]
    a_train      = data["a_train"]
    a_query      = data["a_query"]
    b_train      = data["b_train"]
    b_val_sup    = data["b_val_sup"]
    b_val_qry    = data["b_val_qry"]
    b_tst_sup    = data["b_tst_sup"]
    b_tst_qry    = data["b_tst_qry"]

    results_all = {}

    # Full history for negative sampling exclusion
    a_full_hist = pd.concat([a_train, a_query], ignore_index=True)
    b_full_hist = pd.concat([b_train, b_val_sup, b_val_qry,
                              b_tst_sup, b_tst_qry], ignore_index=True)

    # ==================================================================
    # BASELINES
    # ==================================================================
    print("\n[Baselines]")

    # 1. Random
    print("  Evaluating: Random...")
    rand = RandomBaseline()
    res_a = evaluate_scoring_fn(rand.score, a_query, a_full_hist, item_pool)
    res_b = evaluate_scoring_fn(rand.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    results_all["Random"] = {"split_a": res_a, "split_b_test": res_b}
    print("    Split A: %s" % fmt(res_a))
    print("    Split B: %s" % fmt(res_b))

    # 2. Popularity
    print("  Evaluating: Popularity...")
    pop = PopularityBaseline(a_train)
    res_a = evaluate_scoring_fn(pop.score, a_query, a_full_hist, item_pool)
    pop_b = PopularityBaseline(b_train)
    res_b = evaluate_scoring_fn(pop_b.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    results_all["Popularity"] = {"split_a": res_a, "split_b_test": res_b}
    print("    Split A: %s" % fmt(res_a))
    print("    Split B: %s" % fmt(res_b))

    # 3. IMDb score
    print("  Evaluating: IMDb-score...")
    imdb_m = ImdbBaseline(ml_to_tmdb, tmdb_to_imdb)
    res_a = evaluate_scoring_fn(imdb_m.score, a_query, a_full_hist, item_pool)
    res_b = evaluate_scoring_fn(imdb_m.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    results_all["IMDb"] = {"split_a": res_a, "split_b_test": res_b}
    print("    Split A: %s" % fmt(res_a))
    print("    Split B: %s" % fmt(res_b))

    # 4. Content-based
    print("  Building Content-based profiles (Split A)...")
    cb_a = ContentBaseline(a_train, ml_to_row, embeddings)
    res_a = evaluate_scoring_fn(cb_a.score, a_query, a_full_hist, item_pool)
    print("  Building Content-based profiles (Split B)...")
    cb_b = ContentBaseline(b_train, ml_to_row, embeddings)
    res_b = evaluate_scoring_fn(cb_b.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    results_all["Content"] = {"split_a": res_a, "split_b_test": res_b}
    print("    Split A: %s" % fmt(res_a))
    print("    Split B: %s" % fmt(res_b))

    # ==================================================================
    # MATRIX FACTORIZATION
    # ==================================================================
    print("\n[Matrix Factorization -- hyperparameter search on Split B val]")
    t0 = time.time()
    best_mf_cfg, mf_user_enc_val, mf_item_enc_val = tune_mf(
        b_train, b_val_sup, b_val_qry, item_pool, ml_to_row, embeddings,
        n_epochs=n_epochs_tune, batch_size=batch_size, quick=args.quick
    )
    mf_factors, mf_reg, mf_lr = best_mf_cfg

    # Train final MF on Split A training data
    print("  Training final MF on Split A train (factors=%d reg=%.3f)..." % (
        mf_factors, mf_reg))
    a_user_enc = IDEncoder(sorted(set(a_train["userId"]) | set(a_query["userId"])))
    a_item_enc = IDEncoder(sorted(set(a_train["movieId"]) | set(a_query["movieId"])))
    mf_a = train_mf(a_train, a_user_enc, a_item_enc,
                    n_factors=mf_factors, reg=mf_reg, lr=mf_lr,
                    n_epochs=n_epochs_main, batch_size=batch_size, verbose=True)
    mf_a_scorer = MFScorer(mf_a, a_user_enc, a_item_enc, ml_to_row, embeddings)
    res_a = evaluate_scoring_fn(mf_a_scorer.score, a_query, a_full_hist, item_pool)
    print("  Split A: %s" % fmt(res_a))

    # Train final MF on Split B training data
    print("  Training final MF on Split B train...")
    b_user_enc = IDEncoder(sorted(set(b_train["userId"]) |
                                   set(b_tst_sup["userId"]) | set(b_tst_qry["userId"])))
    b_item_enc = IDEncoder(sorted(set(b_train["movieId"]) |
                                   set(b_tst_sup["movieId"]) | set(b_tst_qry["movieId"])))
    mf_b = train_mf(b_train, b_user_enc, b_item_enc,
                    n_factors=mf_factors, reg=mf_reg, lr=mf_lr,
                    n_epochs=n_epochs_main, batch_size=batch_size, verbose=True)
    mf_b_scorer = MFScorer(mf_b, b_user_enc, b_item_enc, ml_to_row, embeddings)
    res_b = evaluate_scoring_fn(mf_b_scorer.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    print("  Split B: %s" % fmt(res_b))
    results_all["MF"] = {"split_a": res_a, "split_b_test": res_b,
                          "config": {"factors": mf_factors, "reg": mf_reg, "lr": mf_lr,
                                     "epochs_tune": n_epochs_tune, "epochs_final": n_epochs_main}}
    print("  MF total time: %.1fs" % (time.time() - t0))

    # Save MF checkpoints + item maps (required by promote_production.py)
    torch.save(mf_a.state_dict(), ART_DIR / "mf" / "mf_split_a.pt")
    torch.save(mf_b.state_dict(), ART_DIR / "mf" / "mf_split_b.pt")
    n_users_a = a_user_enc.n
    n_items_a = a_item_enc.n
    n_users_b = b_user_enc.n
    n_items_b = b_item_enc.n
    mf_config_full = {"n_factors": mf_factors, "reg": mf_reg, "lr": mf_lr,
                      "epochs_final": n_epochs_main, "n_users": n_users_a, "n_items": n_items_a}
    with open(ART_DIR / "mf" / "item_map_split_a.json", "w") as _f:
        json.dump({"item_to_enc": {str(k): v for k, v in a_item_enc.enc.items()},
                   "config": mf_config_full}, _f)
    mf_config_b = {**mf_config_full, "n_users": n_users_b, "n_items": n_items_b}
    with open(ART_DIR / "mf" / "item_map_split_b.json", "w") as _f:
        json.dump({"item_to_enc": {str(k): v for k, v in b_item_enc.enc.items()},
                   "config": mf_config_b}, _f)

    # ==================================================================
    # NEURAL COLLABORATIVE FILTERING (NeuMF)
    # ==================================================================
    print("\n[NeuMF -- hyperparameter search on Split B val]")
    t0 = time.time()
    best_ncf_cfg, ncf_user_enc_val, ncf_item_enc_val = tune_ncf(
        b_train, b_val_sup, b_val_qry, item_pool, ml_to_row, embeddings,
        n_epochs=n_epochs_tune, batch_size=batch_size, quick=args.quick
    )
    ncf_embed, ncf_mlp, ncf_reg, ncf_lr = best_ncf_cfg

    # Train final NCF on Split A
    print("  Training final NeuMF on Split A train...")
    ncf_a = train_ncf(a_train, a_user_enc, a_item_enc,
                      embed_dim=ncf_embed, mlp_dims=ncf_mlp,
                      reg=ncf_reg, lr=ncf_lr,
                      n_epochs=n_epochs_main, batch_size=batch_size, verbose=True)
    ncf_a_scorer = NCFScorer(ncf_a, a_user_enc, a_item_enc, ml_to_row, embeddings)
    res_a = evaluate_scoring_fn(ncf_a_scorer.score, a_query, a_full_hist, item_pool)
    print("  Split A: %s" % fmt(res_a))

    # Train final NCF on Split B
    print("  Training final NeuMF on Split B train...")
    ncf_b = train_ncf(b_train, b_user_enc, b_item_enc,
                      embed_dim=ncf_embed, mlp_dims=ncf_mlp,
                      reg=ncf_reg, lr=ncf_lr,
                      n_epochs=n_epochs_main, batch_size=batch_size, verbose=True)
    ncf_b_scorer = NCFScorer(ncf_b, b_user_enc, b_item_enc, ml_to_row, embeddings)
    res_b = evaluate_scoring_fn(ncf_b_scorer.score, b_tst_qry, b_full_hist, item_pool,
                                support_df=b_tst_sup)
    print("  Split B: %s" % fmt(res_b))
    results_all["NeuMF"] = {"split_a": res_a, "split_b_test": res_b,
                             "config": {"embed_dim": ncf_embed, "mlp_dims": list(ncf_mlp),
                                        "reg": ncf_reg, "lr": ncf_lr,
                                        "epochs_tune": n_epochs_tune, "epochs_final": n_epochs_main}}
    print("  NCF total time: %.1fs" % (time.time() - t0))

    # Save NCF checkpoints + item maps
    torch.save(ncf_a.state_dict(), ART_DIR / "ncf" / "ncf_split_a.pt")
    torch.save(ncf_b.state_dict(), ART_DIR / "ncf" / "ncf_split_b.pt")
    ncf_config_full = {"embed_dim": ncf_embed, "mlp_dims": list(ncf_mlp),
                       "reg": ncf_reg, "lr": ncf_lr, "epochs_final": n_epochs_main,
                       "n_users": n_users_a, "n_items": n_items_a}
    with open(ART_DIR / "ncf" / "item_map_split_a.json", "w") as _f:
        json.dump({"item_to_enc": {str(k): v for k, v in a_item_enc.enc.items()},
                   "config": ncf_config_full}, _f)
    ncf_config_b = {**ncf_config_full, "n_users": n_users_b, "n_items": n_items_b}
    with open(ART_DIR / "ncf" / "item_map_split_b.json", "w") as _f:
        json.dump({"item_to_enc": {str(k): v for k, v in b_item_enc.enc.items()},
                   "config": ncf_config_b}, _f)

    # ==================================================================
    # RESULTS TABLE
    # ==================================================================
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)
    hdr = "%-12s  %8s  %9s  %8s  %9s  %8s  %9s  %8s  %9s"
    print(hdr % ("Model",
                 "A HR@5", "A NDC@5", "A HR@10", "A NDC@10",
                 "B HR@5", "B NDC@5", "B HR@10", "B NDC@10"))
    print("-" * 72)

    row_fmt = "%-12s  %8.4f  %9.4f  %8.4f  %9.4f  %8.4f  %9.4f  %8.4f  %9.4f"
    for name, rdict in results_all.items():
        ra = rdict["split_a"]
        rb = rdict["split_b_test"]
        print(row_fmt % (
            name,
            ra.get("HR@5", 0), ra.get("NDCG@5", 0),
            ra.get("HR@10", 0), ra.get("NDCG@10", 0),
            rb.get("HR@5", 0), rb.get("NDCG@5", 0),
            rb.get("HR@10", 0), rb.get("NDCG@10", 0),
        ))

    print("=" * 72)
    print("Positive threshold: rating >= %.1f (MovieLens 0.5-5.0 scale)" % POS_THRESHOLD)
    print("Candidate pool: 1 positive + %d sampled negatives" % N_NEG_EVAL)
    print("Seed: %d" % SEED)

    # Save full results JSON
    out = {
        "seed": SEED,
        "positive_threshold": POS_THRESHOLD,
        "n_neg_eval": N_NEG_EVAL,
        "k_list": K_LIST,
        "models": results_all,
    }
    with open(ART_DIR / "results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nResults saved to artifacts/dev/results.json")


if __name__ == "__main__":
    main()
