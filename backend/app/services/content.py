"""
backend/app/services/content.py
================================
Content-based recommendation logic ported and extended from recommender.py.

Modes supported:
  A. By movie        — cosine similarity to a reference movie's embedding
  B. By mood text    — cosine similarity to a free-text mood query embedding
  C. By movie + mood — weighted combination of A and B
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Mood presets (from original recommender.py — extended)
MOOD_MAP: dict[str, str] = {
    "happy":     "uplifting feel-good light hearted comedy joyful",
    "romantic":  "romantic love emotional relationships heartfelt",
    "sad":       "emotional sad touching tearjerker",
    "thriller":  "thrilling suspense mystery intense",
    "action":    "action packed adventure fast paced exciting",
    "horror":    "terrifying horror scary supernatural",
    "sci-fi":    "science fiction space futuristic technology",
    "fantasy":   "magical fantasy adventure epic world building",
    "comedy":    "funny comedy humour witty laugh",
    "drama":     "character driven drama emotional realistic",
}


class ContentService:
    """
    Handles all content-based recommendation tasks.
    Relies on CatalogService for embeddings; call set_catalog() at startup.
    """

    def __init__(self) -> None:
        self._catalog = None
        self._encoder = None          # sentence_transformers SentenceTransformer

    def set_catalog(self, catalog) -> None:
        self._catalog = catalog

    def _load_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer encoder…")
            self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._encoder

    # ------------------------------------------------------------------
    # Core scoring helpers
    # ------------------------------------------------------------------

    def _movie_scores(self, tmdb_id: int) -> Optional[np.ndarray]:
        """Cosine similarity to reference movie embedding. None if not found."""
        emb = self._catalog.embedding_for_tmdb(tmdb_id)
        if emb is None:
            return None
        return self._catalog.cosine_scores(emb)

    def _text_scores(self, text: str) -> np.ndarray:
        """Cosine similarity to free-text query embedding."""
        enc = self._load_encoder()
        vec = enc.encode(text, normalize_embeddings=True).astype(np.float32)
        return self._catalog.cosine_scores(vec)

    def _imdb_norm(self) -> np.ndarray:
        """IMDb rating normalised to [0, 1]."""
        return (self._catalog.df["imdb_rating"].fillna(0.0) / 10.0).values

    # ------------------------------------------------------------------
    # Exclusion helper
    # ------------------------------------------------------------------

    @staticmethod
    def _exclusion_set(
        user_ratings: list[dict],
        ref_tmdb_id: Optional[int] = None,
    ) -> set[int]:
        """
        Returns the set of tmdb_ids that must never appear in results:
          - rated with 1 or 2 (explicit dislike)
          - the reference movie itself
          - movies in the user's support set (always excluded from personalized/hybrid)
        """
        excluded: set[int] = set()
        if ref_tmdb_id is not None:
            excluded.add(ref_tmdb_id)
        for r in user_ratings:
            if r["rating"] <= 2:
                excluded.add(r["tmdb_id"])
        return excluded

    # ------------------------------------------------------------------
    # Public recommendation methods
    # ------------------------------------------------------------------

    def by_movie(
        self,
        tmdb_id: int,
        top_n: int,
        user_ratings: list[dict],
        alpha: float = 0.7,
    ) -> tuple[list[dict], str | None]:
        """
        Recommend movies similar to the reference movie.

        Returns (results, warning).
        """
        scores = self._movie_scores(tmdb_id)
        if scores is None:
            return [], f"Movie tmdb_id={tmdb_id} not found in catalog."

        imdb = self._imdb_norm()
        final = alpha * scores + (1 - alpha) * imdb

        excluded = self._exclusion_set(user_ratings, ref_tmdb_id=tmdb_id)
        return self._top_n(final, top_n, excluded, mode="content"), None

    def by_mood(
        self,
        mood_text: str,
        top_n: int,
        user_ratings: list[dict],
        alpha: float = 0.7,
    ) -> tuple[list[dict], str | None]:
        """Recommend based on a mood/free-text query."""
        # Expand preset keywords
        query = MOOD_MAP.get(mood_text.lower().strip(), mood_text)
        scores = self._text_scores(query)
        imdb   = self._imdb_norm()
        final  = alpha * scores + (1 - alpha) * imdb

        excluded = self._exclusion_set(user_ratings)
        return self._top_n(final, top_n, excluded, mode="content"), None

    def by_movie_and_mood(
        self,
        tmdb_id: int,
        mood_text: str,
        top_n: int,
        user_ratings: list[dict],
        w_movie: float = 0.4,
        w_mood:  float = 0.4,
        w_imdb:  float = 0.2,
    ) -> tuple[list[dict], str | None]:
        """
        Combined movie + mood recommendation (original hybrid mode C).
        Distinct from the neural hybrid mode E.
        """
        final = np.zeros(len(self._catalog.df), dtype=np.float32)
        warning = None

        movie_scores = self._movie_scores(tmdb_id)
        if movie_scores is not None:
            final += w_movie * movie_scores
        else:
            warning = f"Reference movie tmdb_id={tmdb_id} not found; using mood only."
            w_movie = 0.0
            # Renormalise mood + imdb weights
            w_mood  = 0.6
            w_imdb  = 0.4

        query = MOOD_MAP.get(mood_text.lower().strip(), mood_text)
        final += w_mood * self._text_scores(query)
        final += w_imdb * self._imdb_norm()

        excluded = self._exclusion_set(user_ratings, ref_tmdb_id=tmdb_id if movie_scores is not None else None)
        return self._top_n(final, top_n, excluded, mode="content"), warning

    def semantic_profile_scores(
        self,
        user_ratings: list[dict],
    ) -> tuple[np.ndarray | None, str | None]:
        """
        Build a semantic preference profile from the user's ratings.

        Positive (4–5): average their embeddings → semantic preference.
        Negative (1–2): average their embeddings → penalty signal.
        Neutral (3):    ignored for directional signal.

        Returns (scores, warning). scores is None if no directional ratings.
        """
        pos_embs, neg_embs = [], []
        for r in user_ratings:
            emb = self._catalog.embedding_for_tmdb(r["tmdb_id"])
            if emb is None:
                continue
            if r["rating"] >= 4:
                pos_embs.append(emb)
            elif r["rating"] <= 2:
                neg_embs.append(emb)
            # rating == 3 → neutral, skip

        if not pos_embs and not neg_embs:
            return None, (
                "All submitted ratings are neutral (3/5) or for movies not in the catalog. "
                "No directional semantic preference signal is available."
            )

        scores = np.zeros(len(self._catalog.df), dtype=np.float32)
        if pos_embs:
            pos_vec = np.stack(pos_embs).mean(axis=0)
            scores += self._catalog.cosine_scores(pos_vec)
        if neg_embs:
            neg_vec = np.stack(neg_embs).mean(axis=0)
            scores -= self._catalog.cosine_scores(neg_vec)

        warning = None
        if not pos_embs:
            warning = "Only negative ratings provided; semantic signal is penalty-only."
        if not neg_embs and all(r["rating"] == 3 for r in user_ratings if self._catalog.row_for_tmdb(r["tmdb_id"]) is not None):
            warning = "Only neutral ratings; no directional semantic preference available."

        return scores, warning

    # ------------------------------------------------------------------
    # Internal ranking helper
    # ------------------------------------------------------------------

    def _top_n(
        self,
        scores: np.ndarray,
        n: int,
        excluded_tmdb_ids: set[int],
        mode: str = "content",
    ) -> list[dict]:
        df = self._catalog.df
        order = np.argsort(-scores)
        results = []
        for idx in order:
            if len(results) >= n:
                break
            row = df.iloc[int(idx)]
            tid = int(row.get("tmdb_id", 0))
            if tid in excluded_tmdb_ids:
                continue
            d = self._catalog._row_to_dict(int(idx))
            d["score"] = float(scores[int(idx)])
            d["recommendation_type"] = mode
            results.append(d)
        return results


# Module-level singleton
content_service = ContentService()

