# MovieMatch — Architecture

## 1. Overview

MovieMatch is a full-stack movie recommendation system with a FastAPI backend, a React frontend, and a trained PyTorch recommendation model. It supports five distinct recommendation modes from pure content-based similarity to neural collaborative filtering to hybrid scoring.

```
Browser (React/Vite)
        │  HTTP (fetch)
        ▼
FastAPI Backend (Uvicorn)
   ├── CatalogService          ← movie catalog + sentence-transformer embeddings
   ├── ContentService          ← modes A, B, C  (cosine similarity)
   ├── NeuralService           ← mode D  (new-user adaptation)
   ├── HybridService           ← mode E  (collaborative + content)
   └── API routers             ← /api/...
        │
        ├── data/cleaned_movies_30k.csv
        ├── data/movie_embeddings.npy
        ├── data/processed/movielens_catalog_mapping.csv
        └── artifacts/dev/production_manifest.json → model checkpoint + item map
```

---

## 2. Recommendation Modes

| Mode | Endpoint | Signals used |
|------|----------|--------------|
| A — Discover by Movie | `POST /api/recommendations/by-movie` | Cosine similarity to reference movie embedding + IMDb |
| B — Discover by Mood | `POST /api/recommendations/by-mood` | Cosine similarity to mood text embedding + IMDb |
| C — Movie + Mood | `POST /api/recommendations/by-movie-and-mood` | Weighted combination of A and B signals |
| D — Personalized | `POST /api/recommendations/personalized` | New-user embedding adaptation (or content fallback) |
| E — Hybrid | `POST /api/recommendations/hybrid` | Neural collaborative + content semantic + IMDb |

---

## 3. Request Lifecycle

```
React frontend
  → POST /api/recommendations/<mode>
  → FastAPI router validates request with Pydantic schema
  → Appropriate service called (ContentService / NeuralService / HybridService)
  → Exclusion rules applied (disliked movies, reference movie, support movies)
  → Results ranked and deduplicated
  → RecommendationResponse returned as JSON
  → React renders movie cards with score components
```

---

## 4. Data Flow

### 4.1 Catalog loading (startup, once)

```
data/cleaned_movies_30k.csv          → CatalogService._df (30,000 rows)
data/movie_embeddings.npy            → CatalogService._embeddings (30,000 × 384)
data/processed/movielens_catalog_mapping.csv → ml_movie_id ↔ tmdb_id ↔ row mappings
```

### 4.2 Content-based recommendations (Modes A, B, C)

```
Reference movie tmdb_id
  → catalog.embedding_for_tmdb(tmdb_id)   → 384-dim vector
  → cosine_similarity(query_vec, all_embeddings)  → similarity scores
  → weighted sum with IMDb norm
  → exclusion filter
  → top-N results
```

Mood text path:
```
"I want something funny and heartwarming"
  → SentenceTransformer.encode(text)   → 384-dim vector
  → cosine_similarity(mood_vec, all_embeddings)
  → weighted sum with IMDb norm
  → exclusion filter → top-N
```

### 4.3 New-user personalization (Mode D)

```
User's rated movies (1–5 scale)
  → map tmdb_id → ml_movie_id → item_enc
  → initialize user vector from mean of item embeddings (warm start)
  → Adam optimiser: minimise MSE(sigmoid(u·v), norm_rating) + L2 reg (50 steps)
  → score all candidate items: u_adapted · item_emb
  → exclusion filter → top-N results
```

Fallback when no neural coverage:
```
Ratings → semantic preference profile (avg positive embeddings − avg negative)
  → cosine scores → exclusion filter → top-N results
```

### 4.4 Hybrid recommendations (Mode E)

Score combination (documented):
```
hybrid_score = w_neural * norm(neural_scores)
             + w_content * norm(content_scores)
             + w_imdb * norm(imdb_scores)

Default weights: w_neural=0.50, w_content=0.35, w_imdb=0.15
(provisional — to be tuned with validation data)
```

Content signal priority (when no reference movie or mood):
- Build semantic profile from positive/negative/neutral ratings
- Positive (4–5): average their embeddings → positive direction
- Negative (1–2): average their embeddings → penalty
- Neutral (3): ignored for semantic signal

---

## 5. Module Responsibilities

| Module | Path | Responsibility |
|--------|------|----------------|
| `CatalogService` | `backend/app/services/catalog.py` | Load and serve movie catalog, embeddings, ID mappings |
| `ContentService` | `backend/app/services/content.py` | Modes A/B/C: cosine-similarity recommendations |
| `NeuralService` | `backend/app/services/neural.py` | Load checkpoint, adapt new-user embedding, score items |
| `HybridService` | `backend/app/services/hybrid.py` | Combine neural + content + IMDb signals |
| API routers | `backend/app/api/` | Request validation, exclusion enforcement, response serialisation |
| Pydantic schemas | `backend/app/schemas/` | Type-safe request/response contracts |

---

## 6. Model Artifact Management (§9.F compliance)

```
scripts/run_experiment.py
  → trains MF + NeuMF on Split A and Split B
  → saves:
      artifacts/dev/mf/mf_split_a.pt
      artifacts/dev/mf/item_map_split_a.json
      artifacts/dev/ncf/ncf_split_a.pt
      artifacts/dev/ncf/item_map_split_a.json
      artifacts/dev/results.json

scripts/promote_production.py --model mf --split a --version 1.0.0
  → writes artifacts/dev/production_manifest.json
  → records checkpoint path, item map path, SHA-256 fingerprint, version

Backend startup
  → reads production_manifest.json explicitly
  → validates checkpoint + item map existence
  → loads MFModel or NeuMF with declared config
  → NEVER auto-discovers checkpoints by recency or filename glob
```

---

## 7. Shared Exclusion Rules

Applied in every recommendation mode before returning results:

1. **Reference movie** excluded from its own recommendations (Modes A, C, E)
2. **Explicitly disliked movies** (rating 1–2) excluded from all modes
3. **Support/rated movies** excluded from personalized and hybrid results (Modes D, E)
4. **Duplicate movies** deduplicated by `tmdb_id` before returning

Exclusions are enforced server-side by the API layer. The frontend transmits the user's current rating context with every request; exclusions are not enforced client-side.

---

## 8. Environment and Dependencies

| Component | Version |
|-----------|---------|
| Python | 3.11 |
| FastAPI | ≥ 0.115 |
| Uvicorn | ≥ 0.30 |
| Pydantic | v2 (≥ 2.0) |
| PyTorch | ≥ 2.0 (CPU) |
| sentence-transformers | ≥ 2.6.1 |
| scikit-learn | ≥ 1.3 |
| React | 18+ |
| TypeScript | 5+ |
| Vite | 5+ |

---

## 9. Local Development

```bash
# Backend
cd backend
uvicorn app.main:app --reload --port 8000
# API docs: http://localhost:8000/api/docs

# Frontend (once created)
cd frontend
npm install
npm run dev
# App: http://localhost:5173
```

Prerequisite: trained model artifacts in `artifacts/dev/` and production manifest created via `scripts/promote_production.py`.

