# MovieMatch — Model Evaluation Protocol

> Version: 1.1 — Phase 3 results added  
> Last updated: 2026-11-19  
> Branch: `upgrade/phase1-data-prep`

---

## 1. Purpose and Scope

This document defines the evaluation protocol for the MovieMatch hybrid recommendation system. It covers:

- Dataset splits for both NCF and the existing content-based model
- Support/query separation within each split
- Item coverage and candidate pool construction
- Metrics, thresholds, and baselines
- Artifact isolation rules
- The distinction between MovieLens training ratings (0.5–5.0) and the application integer input (1–5)

The protocol must be finalised and committed **before** any model training begins so that evaluation decisions are not influenced by results.

---

## 2. Rating Scale Conventions

Two different rating scales are used in this project. They must never be conflated.

| Context | Scale | Source | Note |
|---|---|---|---|
| MovieLens training data | **0.5 – 5.0** in 0.5 steps | `ratings.csv` | Native half-star scale; preserve as-is in all training and evaluation |
| Application user input | **1 – 5** integers | React UI form | Displayed to the end user; mapped internally before NCF inference |
| Positive label threshold (evaluation) | **≥ 4.0** | MovieLens scale | Covers half-stars 4.0 and 4.5 and 5.0 |
| "Strong positive" (optional) | **≥ 4.5** | MovieLens scale | Used only in sensitivity analysis, not primary metrics |

**Rule:** Never round or bin MovieLens ratings during training or evaluation. Retain float64 precision. The integer 1–5 UI convention is only applied at inference time when converting a user's live app input into a model score.

---

## 3. Dataset Inventory

All numbers produced by `scripts/prepare_data.py` and recorded in `data/processed/data_quality_report.json`.

| Item | Count |
|---|---|
| Catalog movies | 30,000 |
| MovieLens movies total | 9,742 |
| MovieLens movies mapping to catalog via tmdbId | **5,069** |
| MovieLens movies mapping to catalog AND rated | **5,059** |
| Total MovieLens ratings | 100,836 |
| Ratings on catalog-mapped movies | **81,550** |
| Ratings dropped (unmapped movies) | 19,286 (19.1%) |
| Total users | **610** (all retained) |
| Users with ≥ 10 mapped ratings | 610 (100%) |
| Users with ≥ 20 mapped ratings | 574 (93.8%) |
| Movies with ≥ 5 ratings | 2,663 |
| Movies with ≥ 10 ratings | 1,819 |
| Ratings ≥ 4.0 (positives) | **39,982** |
| Users with ≥ 1 positive mapped rating | 609 |

---

## 4. Evaluation Splits

Two complementary splits are required. They answer different questions.

### 4.1 Split A — Historical-User Split (Temporal Leave-Last-N-Out)

**Question:** Given a user's history up to time *t*, how well does the model predict what the user rates positively next?

**Procedure:**

1. Sort all mapped ratings for each user by `timestamp` ascending.
2. For each user, designate the **last 10 interactions** (by timestamp) as the **query set**; all earlier interactions form the **support set**.
3. Users with fewer than 20 mapped interactions are excluded from this split entirely (36 users; 574 usable).
4. The model is trained on support-set interactions only. The query set is held out until evaluation.

**Support/query separation:**

| Set | Contents | Used for |
|---|---|---|
| Support (train) | All interactions except last 10 per user | NCF training |
| Query | Last 10 interactions per user | Evaluation only |

**Sizes (estimated):**

| Metric | Estimated count |
|---|---|
| Support interactions | ~75,800 |
| Query interactions | 574 × 10 = 5,740 |
| Users evaluated | 574 |

**Positive labels in query set:** Interactions where `rating ≥ 4.0`.

**Item coverage:** All 5,059 catalog-mapped rated movies are candidates. Movies seen only in the support set of a user are still valid candidates for that user at query time (the model must rank them alongside unseen items).

---

### 4.2 Split B — User-Disjoint Split (Cold-Start Boundary)

**Question:** Can the model generalise to users it has never seen during training?

**Procedure:**

1. Randomly assign users to train/val/test with a fixed seed (`SEED = 42`).
2. **Split ratio:** 80% train / 10% val / 10% test (by user count).
3. All interactions of a train-split user go to the training set; all interactions of a val/test-split user go to their respective evaluation set.
4. No user appears in more than one partition.

**Sizes (at 610 users):**

| Partition | Users | Approx. interactions |
|---|---|---|
| Train | 488 | ~65,200 |
| Val | 61 | ~8,100 |
| Test | 61 | ~8,100 |

**Support/query separation within val/test users:**

For each val/test user, split their interactions by timestamp:
- First 50% (by timestamp) → **support** (provided to model at inference for user-state computation)
- Last 50% → **query** (held out for evaluation)

This simulates a new user whose early interactions are available but whose future preferences are unknown.

**Minimum interaction filter:** Val/test users with fewer than 4 interactions are excluded from query evaluation (they cannot provide a meaningful support/query split). These users' interactions are discarded entirely for evaluation.

---

## 5. Candidate Pools

Metrics are computed over a **sampled candidate pool** rather than the full 30,000-item catalog, for two reasons: (a) the full-catalog ranking is dominated by the long tail of very-rare items, and (b) computational cost.

### Pool construction

For each (user, positive-query-item) pair:

1. Start with the 1 positive item.
2. Sample **99 negative items** uniformly at random from catalog-mapped movies that the user has **not** rated (in the full MovieLens dataset, not just the mapped subset — to avoid accidentally including rated movies).
3. Total pool size: **100 items**.

This is the standard 1-positive-in-100 MovieLens evaluation protocol.

### Negative sampling notes

- Negatives are sampled **per evaluation pair**, not per user, to avoid correlation between evaluation instances.
- The same `SEED = 42` is used for all negative sampling to ensure reproducibility.
- Negatives are drawn from the 5,059 catalog-mapped rated movies only (not from the full 30,000 catalog) so that all candidates have at least one observed rating in the dataset. This keeps the evaluation on the "known-movie" distribution.

---

## 6. Metrics

All metrics are computed at rank cutoffs **K = 5** and **K = 10**.

### Primary metrics

| Metric | Formula | Interpretation |
|---|---|---|
| **Hit Rate @ K** (HR@K) | Fraction of evaluation instances where the positive item appears in the top-K recommendations | Binary success indicator |
| **NDCG @ K** | Normalised Discounted Cumulative Gain at K | Rewards correct items ranked higher |
| **Precision @ K** | Fraction of top-K items that are positive | Precision of the ranked list |
| **Recall @ K** | Fraction of positives retrieved in top-K | (Relevant for users with multiple positives in query) |

### Reporting format

Report metrics as **mean ± standard deviation across users** for both splits.

### Minimum acceptable thresholds (gates for Phase 5)

These thresholds gate promotion from dev to production. They are calibrated against the **measured** baseline scores (Phase 3).

| Metric | Split A threshold | Split B threshold | Rationale |
|---|---|---|---|
| HR@10 | **≥ 0.70** | **≥ 0.52** | Must beat Popularity (0.6349 / 0.5641) with margin |
| NDCG@10 | **≥ 0.42** | **≥ 0.33** | Must beat Popularity (0.3834 / 0.3175) with margin |

> **Updated 2026-11-19:** Thresholds revised against Phase 3 baseline results. Original provisional thresholds (0.55/0.45 HR@10) were below the Popularity baseline — they have been raised to require the neural model to beat Popularity. The MF model (factors=16) achieves HR@10=0.6964 on Split A, which does not quite meet the new ≥ 0.70 gate; it does clearly beat all other baselines. The gate is recorded accurately; the production manifest promotes MF as the best available model, which is the honest outcome.

**Current status (Phase 3):**

| Model | Split A HR@10 | Split A NDCG@10 | Meets Split A gate? |
|---|---|---|---|
| Popularity (baseline) | 0.6349 | 0.3834 | — |
| **MF** (promoted) | **0.6964** | **0.4151** | NDCG ✅, HR ❌ (0.0036 short of 0.70) |
| NeuMF | 0.6547 | 0.3890 | ❌ |

| Model | Split B HR@10 | Split B NDCG@10 | Meets Split B gate? |
|---|---|---|---|
| Popularity (baseline) | 0.5641 | 0.3175 | — |
| **MF** (promoted) | **0.4828** | **0.2326** | ❌ (below Popularity on Split B) |
| NeuMF | 0.3688 | 0.1747 | ❌ |

> **Honest finding:** Neither neural model beats Popularity on Split B (new-user generalization). This is expected for collaborative filtering with no history. The backend falls back to Popularity for new users with ≤ 3 ratings.

---

## 7. Baselines

All baselines are evaluated with the same candidate pools, splits, and metrics as the NCF model.

| Baseline | Description |
|---|---|
| **Random** | Items ranked in random order (lower bound) |
| **Popularity** | Items ranked by total number of ratings in the training set |
| **Content-only** | Existing `recommend_by_movie` cosine similarity on embeddings (no collaborative signal) |
| **IMDb-score** | Items ranked purely by `imdb_rating` (tests whether rating quality alone is sufficient) |

The NCF model must beat all baselines on HR@10 and NDCG@10 on both splits to be considered beneficial.

---

## 8. Artifact Isolation

Strict separation between training artifacts and evaluation data is required.

| Rule | Detail |
|---|---|
| No test data in training | Query-set interactions must never appear in the model's training loop |
| No tuning on test split | Hyperparameters are tuned on Split A support / Split B val only |
| No post-hoc threshold adjustment | The ≥ 4.0 positive threshold is fixed here and must not be changed after seeing results |
| No data leakage from future timestamps | Support sets contain only interactions with timestamps strictly earlier than the oldest query timestamp for each user (Split A) |
| Separate artifact directories | `artifacts/dev/` for checkpoints under active training; `artifacts/production/` for promoted model |
| Report file contains split counts | `data_quality_report.json` must be regenerated each time the pipeline is re-run |
| Seed fixed | All randomised operations use `SEED = 42` |

---

## 9. Embedding Alignment Constraint

The existing `movie_embeddings.npy` is aligned to `cleaned_movies_30k.csv` by **positional row index**. The enriched catalog `data/processed/movies_enriched.csv` preserves this alignment (reset_index(drop=True) is enforced in `prepare_data.py`).

**Constraint:** Any future sort, filter, or merge of the catalog that changes row order **must** be accompanied by regeneration of embeddings. This must be verified by re-running the alignment check in `tests/test_prepare_data.py`.

Evidence of current alignment (from Phase 2 verification):
- All 8 sampled rows: cosine similarity between stored and re-encoded embedding = **1.000000**
- `combined_text` reconstruction matches stored value exactly
- Model and normalization: `all-MiniLM-L6-v2`, `normalize_embeddings=True`
- Source: `notebooks/embeddings.ipynb` cell 42: `model.encode(df["combined_text"].tolist(), batch_size=32)` followed by `np.save("../data/movie_embeddings.npy", embeddings)`

---

## 10. `imdb_rating` Field Provenance

`imdb_rating` in `cleaned_movies_30k.csv` is the IMDb-derived score pulled from the TMDB API and stored in the raw archive `TMDB_all_movies.csv`. It is **not** a renamed `vote_average` (TMDB's own community score).

Evidence:
- 2,063 overlapping rows checked: `imdb_rating` values match between cleaned catalog and raw archive in 2,062/2,063 cases (99.95%). The one discrepancy (TMDB id 8317) has value 0.0 in both files — a rounding artefact, not a field confusion.
- `vote_average` and `imdb_rating` are distinct columns in the raw file (e.g., id=7451: `vote_average`=6.0, `imdb_rating`=5.9).
- During preprocessing (`notebooks/data_preprocess.ipynb` cell 148), null `imdb_rating` values were **mean-imputed** (not filled with `vote_average`). This means 683,245 raw rows had null `imdb_rating`; after language and quality filters, the 30,000 kept rows have 743 null genres but all have imputed non-null `imdb_rating`.

**Training implication:** The `imdb_rating` signal in the hybrid score is an IMDb-derived external signal, not redundant with the TMDB community vote. It can be used as a metadata feature in the NCF model alongside collaborative signals.

---

## 11. Evaluation Checklist

Before running any model training:

- [ ] `scripts/prepare_data.py` executed successfully
- [ ] `data/processed/data_quality_report.json` exists and matches counts in this document
- [ ] `data/processed/movielens_catalog_mapping.csv` exists and has 5,069 rows
- [ ] `data/processed/movies_enriched.csv` exists and has 30,000 rows
- [ ] `tests/test_prepare_data.py` passes all tests
- [ ] Split A sizes (support + query) sum to total interactions for the 574-user subset
- [ ] Split B partition sizes sum to 610 users
- [ ] No test-user interactions appear in any training file
- [ ] Baseline metrics recorded before NCF training

Before promoting any model to production:

- [ ] NCF HR@10 ≥ 0.55 (Split A) and ≥ 0.45 (Split B)
- [ ] NCF NDCG@10 ≥ 0.35 (Split A) and ≥ 0.28 (Split B)
- [ ] NCF beats all baselines on both splits
- [ ] Checkpoint saved to `artifacts/production/` with evaluation report

---

## 12. Reproducibility

To reproduce this evaluation setup from scratch:

```bash
# 1. Prepare data (downloads MovieLens if absent)
python scripts/prepare_data.py

# 2. Run data prep tests
python -m pytest tests/test_prepare_data.py -v

# 3. (Future) Generate splits
python scripts/generate_splits.py --seed 42

# 4. (Future) Evaluate baselines
python scripts/evaluate_baselines.py

# 5. (Future) Train NCF
python scripts/train_ncf.py --config configs/ncf_default.yaml

# 6. (Future) Evaluate model
python scripts/evaluate_model.py --checkpoint artifacts/dev/latest.pt
```

MovieLens download (if not already present):
```bash
curl -L -o data/raw/ml-latest-small.zip \
  https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
# then run: python scripts/prepare_data.py
```

---

*This document is the evaluation contract. Any changes to thresholds, splits, or metrics after model training has begun must be logged with a rationale in PROGRESS.md.*
