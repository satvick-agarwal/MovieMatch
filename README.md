# MovieMatch

A neural hybrid movie recommendation system built as a college placement project.

Upgraded from a Streamlit content-based app into a full-stack system with a trained Matrix Factorization model, FastAPI backend, and React/TypeScript frontend.

> **Scope boundary:** This project (MovieMatch) is a recommendation engine only. A separate conversational assistant project (CineMind) may build on top of it in the future.

---

## Architecture

```
frontend/          React 18 + TypeScript + Vite (port 5173)
    └── src/
        ├── pages/      Home, ByMovie, ByMood, ByMovieAndMood, Personalized, Hybrid, About
        ├── components/ Shared UI: MovieCard, StarRating, MovieSearchInput, ...
        ├── services/   api.ts — typed fetch wrappers for all 9 endpoints
        ├── hooks/      useRatings.ts — localStorage rating state
        └── types/      TypeScript types matching backend Pydantic schemas

backend/           FastAPI + Pydantic v2 (port 8000)
    └── app/
        ├── api/        health, movies, recommendations, models endpoints
        ├── services/   CatalogService, ContentService, NeuralService, HybridService
        └── schemas/    MovieSummary, MovieDetail, RecommendationResponse, ...

scripts/           Data pipeline and training scripts
    ├── prepare_data.py      Catalog enrichment + embedding alignment verification
    ├── generate_splits.py   Split A (temporal) and Split B (user-disjoint) CSVs
    ├── run_experiment.py    All baselines + MF + NeuMF training and evaluation
    └── promote_production.py Update production_manifest.json

data/
    ├── cleaned_movies_30k.csv          TMDB 30k movie catalog
    ├── movie_embeddings.npy            384-dim sentence embeddings (all-MiniLM-L6-v2)
    └── raw/ml-latest-small/           MovieLens dataset (download separately)

artifacts/dev/     Experiment checkpoints and results (not committed)
docs/              Architecture, model evaluation protocol
tests/             pytest — 113 passed, 1 skipped
```

No database. No auth. No paid services. Catalog loaded from CSV at startup; ratings in browser `localStorage`.

---

## Dataset Attribution

- **MovieLens ml-latest-small** — F. Maxwell Harper and Joseph A. Konstan (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), 19:1–19:19. https://doi.org/10.1145/2827872. Retrieved from https://grouplens.org/datasets/movielens/
- **TMDB** — 30,000-movie catalog. Used under TMDB's non-commercial terms. https://www.themoviedb.org/terms-of-use
- **sentence-transformers/all-MiniLM-L6-v2** — Content embeddings. Apache 2.0 license.

---

## Results (Actual Measured Values)

Evaluated on MovieLens ml-latest-small with seed=42. These are honest results — not curated.

### Split A — Historical Users (temporal leave-last-10)

| Model | HR@10 | NDCG@10 |
|-------|-------|---------|
| Random | 0.0980 | 0.0464 |
| Popularity | 0.6349 | 0.3834 |
| IMDb score | 0.4709 | 0.2982 |
| Content-based | 0.1320 | 0.0631 |
| **MF** (promoted, factors=16) | **0.6964** | **0.4151** |
| NeuMF (embed=32, mlp=64/32/16) | 0.6547 | 0.3890 |

### Split B — New Users (user-disjoint)

| Model | HR@10 | NDCG@10 |
|-------|-------|---------|
| Popularity | 0.5641 | 0.3175 |
| **MF** (cold-start adapt) | 0.4828 | 0.2326 |
| NeuMF (cold-start adapt) | 0.3688 | 0.1747 |

**Honest finding:** MF beats all baselines on Split A. On Split B (truly new users), Popularity outperforms both neural models. This is expected and reported without spin. The backend falls back to Popularity for new users with ≤ 3 ratings.

---

## Installation (Windows)

### Prerequisites
- Python 3.11.9
- Node.js v20+ (tested with v24.12.0)

### Python environment

```powershell
cd d:\path\to\MovieMatch
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers numpy pandas scikit-learn scipy pytest
```

### Download MovieLens data

```powershell
# Download ml-latest-small.zip from https://grouplens.org/datasets/movielens/latest/
# Place in data/raw/ and run:
python scripts/prepare_data.py
```

### Run data pipeline + training

```powershell
python scripts/prepare_data.py          # Enrich catalog, verify alignment
python scripts/generate_splits.py       # Generate Split A and Split B
python scripts/run_experiment.py        # Train + evaluate all models (~10 min CPU)
python scripts/promote_production.py --model mf --split a --version 1.0.0
```

### Run tests

```powershell
python -m pytest tests/ backend/tests/ -q
# Expected: 113 passed, 1 skipped
```

### Start backend

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

### Start frontend

```powershell
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

## Recommendation Modes

| Mode | Endpoint | Signal |
|------|----------|--------|
| A — By Movie | `POST /api/recommendations/by-movie` | Content cosine similarity |
| B — By Mood | `POST /api/recommendations/by-mood` | Semantic text query |
| C — Movie + Mood | `POST /api/recommendations/by-movie-and-mood` | Content + semantic |
| D — Personalized | `POST /api/recommendations/personalized` | Neural MF (your ratings) |
| E — Hybrid | `POST /api/recommendations/hybrid` | Neural + content + IMDb |

---

## Known Limitations

- Neural model covers only 5,069 / 30,000 catalog movies (those in MovieLens)
- Cold-start (new users) falls back to Popularity
- Hybrid weights (neural 50 · content 35 · IMDb 15) are provisional — not tuned on validation data
- Ratings stored in `localStorage` only — not persisted server-side
- `TestHTTPSmoke` tests are skipped due to Starlette TestClient + PyTorch threading deadlock on Windows; verify HTTP layer manually with `uvicorn`

---

## Original Project

The original Streamlit app (`app.py`, `recommender.py`) provided content-based recommendations over `data/cleaned_movies_30k.csv` using three functions: `recommend_by_movie`, `recommend_by_mood`, `recommend_hybrid`. It is preserved for reference in the git history.
