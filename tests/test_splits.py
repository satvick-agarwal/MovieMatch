"""
tests/test_splits.py
====================
MovieMatch -- Tests for evaluation split validity.
Run: python -m pytest tests/test_splits.py -v

Prerequisites: run scripts/generate_splits.py first.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT  = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / "data" / "splits"
MAPPING    = REPO_ROOT / "data" / "processed" / "movielens_catalog_mapping.csv"

SEED              = 42
MIN_INTERACTIONS  = 20
QUERY_SIZE        = 10
POS_THRESHOLD     = 4.0


@pytest.fixture(scope="session")
def splits():
    if not (SPLITS_DIR / "split_a_train.csv").exists():
        pytest.skip("Run scripts/generate_splits.py first")
    return {
        "a_train":    pd.read_csv(SPLITS_DIR / "split_a_train.csv"),
        "a_query":    pd.read_csv(SPLITS_DIR / "split_a_query.csv"),
        "b_train":    pd.read_csv(SPLITS_DIR / "split_b_train.csv"),
        "b_val_sup":  pd.read_csv(SPLITS_DIR / "split_b_val_support.csv"),
        "b_val_qry":  pd.read_csv(SPLITS_DIR / "split_b_val_query.csv"),
        "b_tst_sup":  pd.read_csv(SPLITS_DIR / "split_b_test_support.csv"),
        "b_tst_qry":  pd.read_csv(SPLITS_DIR / "split_b_test_query.csv"),
    }


@pytest.fixture(scope="session")
def meta():
    path = SPLITS_DIR / "split_metadata.json"
    if not path.exists():
        pytest.skip("split_metadata.json missing")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def mapping():
    if not MAPPING.exists():
        pytest.skip("Run scripts/prepare_data.py first")
    return pd.read_csv(MAPPING)


# ---------------------------------------------------------------------------
# Split A tests
# ---------------------------------------------------------------------------

class TestSplitA:
    def test_user_count(self, splits, meta):
        n_users = splits["a_query"]["userId"].nunique()
        assert n_users == meta["split_a"]["users"], \
            "Query user count %d != metadata %d" % (n_users, meta["split_a"]["users"])

    def test_query_size_per_user(self, splits):
        """Every user in Split A must have exactly QUERY_SIZE query interactions."""
        counts = splits["a_query"].groupby("userId").size()
        assert (counts == QUERY_SIZE).all(), \
            "Some users do not have exactly %d query interactions" % QUERY_SIZE

    def test_no_user_overlap(self, splits):
        """Split A train and query users are the same set (not disjoint)."""
        train_users = set(splits["a_train"]["userId"])
        query_users = set(splits["a_query"]["userId"])
        # Same users; just different time periods
        assert train_users == query_users, \
            "Split A train and query have different user sets"

    def test_train_plus_query_interaction_count(self, splits, meta):
        total = len(splits["a_train"]) + len(splits["a_query"])
        # Each of N users has all their interactions
        # train = total - QUERY_SIZE per user, query = QUERY_SIZE per user
        n_users = meta["split_a"]["users"]
        assert meta["split_a"]["train_interactions"] + \
               meta["split_a"]["query_interactions"] == total

    def test_minimum_interactions_per_user(self, splits):
        """All Split A users must have >= MIN_INTERACTIONS total."""
        all_a = pd.concat([splits["a_train"], splits["a_query"]])
        counts = all_a.groupby("userId").size()
        assert (counts >= MIN_INTERACTIONS).all(), \
            "Some Split A users have < %d interactions" % MIN_INTERACTIONS

    def test_temporal_ordering(self, splits):
        """For each user, all train timestamps should be <= min query timestamp.
        Allow equality (tied timestamps exist in MovieLens)."""
        a_train = splits["a_train"]
        a_query = splits["a_query"]
        train_max_ts = a_train.groupby("userId")["timestamp"].max()
        query_min_ts = a_query.groupby("userId")["timestamp"].min()
        common = train_max_ts.index.intersection(query_min_ts.index)
        violations = (train_max_ts[common] > query_min_ts[common]).sum()
        assert violations == 0, \
            "%d users have train timestamps strictly greater than query timestamps" % violations

    def test_no_item_leakage_between_train_and_query(self, splits):
        """Same (userId, movieId) pair must not appear in both train and query."""
        a_train = splits["a_train"].set_index(["userId", "movieId"])
        a_query = splits["a_query"].set_index(["userId", "movieId"])
        overlap = a_train.index.intersection(a_query.index)
        assert len(overlap) == 0, \
            "%d (user, item) pairs appear in both Split A train and query" % len(overlap)

    def test_all_items_are_mapped(self, splits, mapping):
        mapped_ids = set(mapping["ml_movie_id"].tolist())
        for name in ["a_train", "a_query"]:
            items = set(splits[name]["movieId"])
            unmapped = items - mapped_ids
            assert len(unmapped) == 0, \
                "%s contains %d unmapped movie ids" % (name, len(unmapped))

    def test_positives_exist(self, splits):
        positives = (splits["a_query"]["rating"] >= POS_THRESHOLD).sum()
        assert positives > 0, "No positive ratings in Split A query"

    def test_rating_scale_preserved(self, splits):
        valid = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}
        for name in ["a_train", "a_query"]:
            bad = ~splits[name]["rating"].isin(valid)
            assert bad.sum() == 0, \
                "%s has %d ratings outside 0.5-5.0 half-star scale" % (name, bad.sum())


# ---------------------------------------------------------------------------
# Split B tests
# ---------------------------------------------------------------------------

class TestSplitB:
    def test_user_disjoint(self, splits):
        """Train, val, and test users must be mutually disjoint."""
        train_u = set(splits["b_train"]["userId"])
        val_u   = set(splits["b_val_qry"]["userId"])
        test_u  = set(splits["b_tst_qry"]["userId"])
        assert train_u.isdisjoint(val_u),  "Train and val users overlap"
        assert train_u.isdisjoint(test_u), "Train and test users overlap"
        assert val_u.isdisjoint(test_u),   "Val and test users overlap"

    def test_split_ratios(self, splits, meta):
        """80/10/10 split: verify approximate user counts."""
        n_train = meta["split_b"]["train_users"]
        n_val   = meta["split_b"]["val_users_total"]
        n_test  = meta["split_b"]["test_users_total"]
        total   = n_train + n_val + n_test
        assert abs(n_train / total - 0.80) < 0.02
        assert abs(n_val   / total - 0.10) < 0.02
        assert abs(n_test  / total - 0.10) < 0.02

    def test_val_support_query_disjoint_by_user(self, splits):
        """For each val user, support and query movieIds must not overlap."""
        for uid in splits["b_val_qry"]["userId"].unique():
            sup_items = set(splits["b_val_sup"][splits["b_val_sup"]["userId"] == uid]["movieId"])
            qry_items = set(splits["b_val_qry"][splits["b_val_qry"]["userId"] == uid]["movieId"])
            overlap = sup_items & qry_items
            assert len(overlap) == 0, \
                "Val user %d has %d items in both support and query" % (uid, len(overlap))

    def test_val_temporal_ordering(self, splits):
        """Support timestamps must be <= query timestamps for each val user."""
        for uid in splits["b_val_qry"]["userId"].unique():
            sup_max = splits["b_val_sup"][splits["b_val_sup"]["userId"] == uid]["timestamp"].max()
            qry_min = splits["b_val_qry"][splits["b_val_qry"]["userId"] == uid]["timestamp"].min()
            assert sup_max <= qry_min, \
                "Val user %d: support max ts %d > query min ts %d" % (uid, sup_max, qry_min)

    def test_all_items_are_mapped(self, splits, mapping):
        mapped_ids = set(mapping["ml_movie_id"].tolist())
        for name in ["b_train", "b_val_sup", "b_val_qry", "b_tst_sup", "b_tst_qry"]:
            items = set(splits[name]["movieId"])
            unmapped = items - mapped_ids
            assert len(unmapped) == 0, \
                "%s has %d unmapped movie ids" % (name, len(unmapped))

    def test_positives_in_query(self, splits):
        for name in ["b_val_qry", "b_tst_qry"]:
            pos = (splits[name]["rating"] >= POS_THRESHOLD).sum()
            assert pos > 0, "No positives in %s" % name

    def test_rating_scale_preserved(self, splits):
        valid = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}
        for name in ["b_train", "b_val_qry", "b_tst_qry"]:
            bad = ~splits[name]["rating"].isin(valid)
            assert bad.sum() == 0, \
                "%s has %d ratings outside 0.5-5.0 half-star scale" % (name, bad.sum())

    def test_train_interaction_count(self, splits, meta):
        assert len(splits["b_train"]) == meta["split_b"]["train_interactions"]

    def test_no_train_data_in_eval(self, splits):
        """No (userId, movieId) pair should appear in both b_train and b_tst_qry."""
        train_pairs = set(zip(splits["b_train"]["userId"], splits["b_train"]["movieId"]))
        test_pairs  = set(zip(splits["b_tst_qry"]["userId"], splits["b_tst_qry"]["movieId"]))
        # Since users are disjoint, this should be empty by construction
        overlap = train_pairs & test_pairs
        assert len(overlap) == 0, \
            "%d (user,item) pairs leak from train to test query" % len(overlap)


# ---------------------------------------------------------------------------
# Metadata consistency
# ---------------------------------------------------------------------------

class TestMetadata:
    def test_seed(self, meta):
        assert meta["seed"] == SEED

    def test_positive_threshold(self, meta):
        assert meta["positive_threshold"] == POS_THRESHOLD

    def test_split_a_counts_match_files(self, splits, meta):
        assert len(splits["a_train"]) == meta["split_a"]["train_interactions"]
        assert len(splits["a_query"]) == meta["split_a"]["query_interactions"]

    def test_split_b_train_count(self, splits, meta):
        assert len(splits["b_train"]) == meta["split_b"]["train_interactions"]
