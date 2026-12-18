"""
backend/app/services/catalog.py
================================
Loads and serves the movie catalog and embeddings.
Singleton — loaded once at startup, reused across requests.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent  # backend/app/services/ → MovieMatch/
DATA_DIR  = REPO_ROOT / "data"
PROC_DIR  = DATA_DIR / "processed"
ART_DIR   = REPO_ROOT / "artifacts" / "dev"

CATALOG_CSV  = DATA_DIR / "cleaned_movies_30k.csv"
EMBEDDINGS_NPY = DATA_DIR / "movie_embeddings.npy"
MAPPING_CSV  = PROC_DIR / "movielens_catalog_mapping.csv"
ENRICHED_CSV = PROC_DIR / "movies_enriched.csv"


class CatalogService:
    """
    Holds the movie catalog DataFrame and sentence-transformer embeddings.

    Columns used from cleaned_movies_30k.csv:
      id (tmdb_id), title, genres, imdb_rating, poster_path,
      release_date, overview, original_language, popularity, vote_count
    """

    def __init__(self) -> None:
        self._df: Optional[pd.DataFrame] = None
        self._embeddings: Optional[np.ndarray] = None
        self._tmdb_to_row: dict[int, int] = {}
        self._mapping: Optional[pd.DataFrame] = None          # ml_movie_id <-> tmdb_id <-> row
        self._ml_to_row: dict[int, int] = {}
        self._ml_to_tmdb: dict[int, int] = {}
        self._tmdb_to_ml: dict[int, int] = {}
        self._enriched: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load catalog, embeddings, and mapping. Call once at startup."""
        logger.info("Loading catalog from %s", CATALOG_CSV)
        df = pd.read_csv(CATALOG_CSV)

        # Normalise column names — the CSV uses 'id' for tmdb_id
        if "id" in df.columns and "tmdb_id" not in df.columns:
            df = df.rename(columns={"id": "tmdb_id"})

        df["tmdb_id"] = df["tmdb_id"].astype(int)
        df = df.reset_index(drop=True)
        self._df = df
        self._tmdb_to_row = {int(row.tmdb_id): int(idx) for idx, row in df.iterrows()}

        logger.info("Loading embeddings from %s", EMBEDDINGS_NPY)
        emb = np.load(EMBEDDINGS_NPY).astype(np.float32)
        assert emb.shape[0] == len(df), (
            f"Embedding rows ({emb.shape[0]}) != catalog rows ({len(df)})"
        )
        self._embeddings = emb
        logger.info("Catalog: %d movies, embeddings: %s", len(df), emb.shape)

        # Mapping (MovieLens ↔ catalog)
        if MAPPING_CSV.exists():
            mapping = pd.read_csv(MAPPING_CSV)
            self._mapping = mapping
            self._ml_to_row  = dict(zip(mapping["ml_movie_id"].astype(int),
                                        mapping["catalog_row_idx"].astype(int)))
            self._ml_to_tmdb = dict(zip(mapping["ml_movie_id"].astype(int),
                                        mapping["tmdb_id"].astype(int)))
            self._tmdb_to_ml = {v: k for k, v in self._ml_to_tmdb.items()}
            logger.info("Mapping loaded: %d entries", len(mapping))

        if ENRICHED_CSV.exists():
            self._enriched = pd.read_csv(ENRICHED_CSV)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def df(self) -> pd.DataFrame:
        assert self._df is not None, "CatalogService not loaded"
        return self._df

    @property
    def embeddings(self) -> np.ndarray:
        assert self._embeddings is not None, "CatalogService not loaded"
        return self._embeddings

    # ------------------------------------------------------------------
    # Look-up helpers
    # ------------------------------------------------------------------

    def row_for_tmdb(self, tmdb_id: int) -> Optional[int]:
        return self._tmdb_to_row.get(tmdb_id)

    def tmdb_for_ml(self, ml_id: int) -> Optional[int]:
        return self._ml_to_tmdb.get(ml_id)

    def ml_for_tmdb(self, tmdb_id: int) -> Optional[int]:
        return self._tmdb_to_ml.get(tmdb_id)

    def row_for_ml(self, ml_id: int) -> Optional[int]:
        return self._ml_to_row.get(ml_id)

    def movie_by_tmdb(self, tmdb_id: int) -> Optional[dict]:
        row = self.row_for_tmdb(tmdb_id)
        if row is None:
            return None
        return self._row_to_dict(row)

    def _row_to_dict(self, row_idx: int) -> dict:
        row = self._df.iloc[row_idx]
        return {
            "tmdb_id": int(row.get("tmdb_id", 0)),
            "title":   str(row.get("title", "")),
            "genres":  str(row["genres"]) if pd.notna(row.get("genres")) else None,
            "imdb_rating": float(row["imdb_rating"]) if pd.notna(row.get("imdb_rating")) else None,
            "poster_path": str(row["poster_path"]) if pd.notna(row.get("poster_path")) else None,
            "release_date": str(row["release_date"]) if pd.notna(row.get("release_date")) else None,
            "overview": str(row["overview"]) if pd.notna(row.get("overview")) else None,
            "original_language": str(row.get("original_language", "")) or None,
            "popularity": float(row["popularity"]) if pd.notna(row.get("popularity")) else None,
            "vote_count": int(row["vote_count"]) if pd.notna(row.get("vote_count")) else None,
            "catalog_row_idx": row_idx,
            "ml_movie_id": self._tmdb_to_ml.get(int(row.get("tmdb_id", 0))),
        }

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Case-insensitive substring search on title."""
        q = query.strip().lower()
        mask = self._df["title"].str.lower().str.contains(q, na=False, regex=False)
        hits = self._df[mask].head(limit)
        return [self._row_to_dict(int(i)) for i in hits.index]

    # ------------------------------------------------------------------
    # Embedding utilities
    # ------------------------------------------------------------------

    def embedding_for_tmdb(self, tmdb_id: int) -> Optional[np.ndarray]:
        row = self.row_for_tmdb(tmdb_id)
        if row is None:
            return None
        return self._embeddings[row]

    def cosine_scores(self, query_vec: np.ndarray) -> np.ndarray:
        """Return cosine similarity of query_vec (1-D) against all catalog rows."""
        return cosine_similarity(query_vec.reshape(1, -1), self._embeddings)[0]


# Module-level singleton — imported by all services and routes
catalog = CatalogService()

