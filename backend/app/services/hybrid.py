"""
backend/app/services/hybrid.py
================================
Hybrid recommendation service (Mode E):
  Combines neural collaborative scores + content-based semantic scores.

Scoring formula (documented):
  hybrid_score = w_neural * norm(neural) + w_content * norm(content) + w_imdb * norm(imdb)

where:
  - norm() is min-max normalisation within the candidate set
  - w_* weights are validation-selected (defaults from §9.D of PROJECT_SPEC.md)
  - Missing components are handled gracefully with documented fallbacks

Weights are configurable; the defaults below are provisional until
validation data produces tuned values via scripts/tune_hybrid.py.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default hybrid weights (provisional — set using validation data)
W_NEURAL  = 0.50
W_CONTENT = 0.35
W_IMDB    = 0.15


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]. Returns zeros if range is zero."""
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


class HybridService:
    """
    Combines neural + content signals to produce hybrid recommendations.

    Depends on ContentService and NeuralService; call set_services() at startup.
    """

    def __init__(
        self,
        w_neural: float = W_NEURAL,
        w_content: float = W_CONTENT,
        w_imdb: float = W_IMDB,
    ) -> None:
        self._w_neural  = w_neural
        self._w_content = w_content
        self._w_imdb    = w_imdb
        self._content   = None
        self._neural    = None
        self._catalog   = None

    def set_services(self, catalog, content, neural) -> None:
        self._catalog = catalog
        self._content = content
        self._neural  = neural

    # ------------------------------------------------------------------
    # Exclusion
    # ------------------------------------------------------------------

    @staticmethod
    def _excluded_tmdb_ids(
        user_ratings: list[dict],
        ref_tmdb_id: Optional[int],
    ) -> set[int]:
        excluded = set()
        if ref_tmdb_id is not None:
            excluded.add(ref_tmdb_id)
        for r in user_ratings:
            # Dislike (1–2) → exclude; rated support movies → exclude
            if r.get("rating", 3) <= 2:
                excluded.add(r["tmdb_id"])
            # Support movies excluded by default from personalized results
            excluded.add(r["tmdb_id"])
        return excluded

    # ------------------------------------------------------------------
    # Main hybrid recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        user_ratings: list[dict],
        ref_tmdb_id: Optional[int],
        mood_text: Optional[str],
        top_n: int,
    ) -> tuple[list[dict], str, str | None]:
        """
        Produce hybrid recommendations.

        Returns (results, active_components_description, warning).

        Score combination (documented):
          hybrid_score = w_neural * norm(neural_scores)
                       + w_content * norm(content_scores)
                       + w_imdb * norm(imdb_norm)

        Missing components:
          - No neural model: skip neural term, redistribute weights to content.
          - No reference movie / mood: build content profile from ratings.
          - Only neutral ratings + no reference/mood: semantic component omitted.
        """
        df = self._catalog.df
        n  = len(df)

        excluded = self._excluded_tmdb_ids(user_ratings, ref_tmdb_id)
        all_tmdb_ids = df["tmdb_id"].astype(int).tolist()
        candidate_tmdb_ids = [tid for tid in all_tmdb_ids if tid not in excluded]

        warnings: list[str] = []
        active: list[str]   = []

        # --- 1. Neural scores ---
        neural_scores_full = np.zeros(n, dtype=np.float32)
        neural_method = "unavailable"
        if self._neural.is_loaded:
            sc, neural_method = self._neural.score_for_new_user(
                user_ratings, candidate_tmdb_ids
            )
            # Map back to full catalog positions
            for i, tid in enumerate(candidate_tmdb_ids):
                row = self._catalog.row_for_tmdb(tid)
                if row is not None:
                    neural_scores_full[row] = sc[i]
            if neural_method == "neural":
                active.append("neural-collaborative")
            elif neural_method == "content_fallback":
                warnings.append(
                    "None of your rated movies are in the neural model's vocabulary. "
                    "Neural component replaced by content-based fallback."
                )
        else:
            warnings.append(self._neural.coverage_note)

        # --- 2. Content / semantic scores ---
        content_scores_full = np.zeros(n, dtype=np.float32)
        content_note = ""
        if ref_tmdb_id is not None:
            # Reference-movie semantic signal
            movie_emb = self._catalog.embedding_for_tmdb(ref_tmdb_id)
            if movie_emb is not None:
                content_scores_full = self._catalog.cosine_scores(movie_emb)
                active.append("movie-similarity")
            else:
                warnings.append(f"Reference movie tmdb_id={ref_tmdb_id} not in catalog.")
        elif mood_text:
            # Mood text semantic signal
            content_scores_full = self._content._text_scores(mood_text)
            active.append("mood-text")
        else:
            # Build from rated movies (spec §3 hybrid fallback)
            sem_scores, sem_warn = self._content.semantic_profile_scores(user_ratings)
            if sem_scores is not None:
                content_scores_full = sem_scores
                active.append("rating-semantic-profile")
            elif sem_warn:
                warnings.append(sem_warn)

        # --- 3. IMDb score ---
        imdb_full = (df["imdb_rating"].fillna(0.0) / 10.0).values.astype(np.float32)
        active.append("imdb-rating")

        # --- 4. Restrict to candidates, normalise, combine ---
        candidate_rows = []
        for tid in candidate_tmdb_ids:
            r = self._catalog.row_for_tmdb(tid)
            if r is not None:
                candidate_rows.append(r)

        if not candidate_rows:
            return [], "no-candidates", "No eligible candidates after exclusions."

        idx = np.array(candidate_rows, dtype=np.int32)
        n_cand = len(neural_scores_full[idx])
        n_norm  = _minmax_norm(neural_scores_full[idx])
        c_norm  = _minmax_norm(content_scores_full[idx])
        i_norm  = _minmax_norm(imdb_full[idx])

        # Adjust weights if neural unavailable
        w_n = self._w_neural  if self._neural.is_loaded and neural_method == "neural" else 0.0
        extra = self._w_neural - w_n
        w_c = self._w_content + extra * 0.70
        w_i = self._w_imdb    + extra * 0.30

        combined = w_n * n_norm + w_c * c_norm + w_i * i_norm

        # Sort by combined score
        order = np.argsort(-combined)
        results = []
        for rank_idx in order:
            if len(results) >= top_n:
                break
            row  = int(idx[rank_idx])
            tid  = int(df.iloc[row]["tmdb_id"])
            if tid in excluded:
                continue
            d = self._catalog._row_to_dict(row)
            d["score"] = float(combined[rank_idx])
            d["score_components"] = {
                "neural":  float(n_norm[rank_idx]),
                "content": float(c_norm[rank_idx]),
                "imdb":    float(i_norm[rank_idx]),
            }
            d["recommendation_type"] = "hybrid" if neural_method == "neural" else "content"
            results.append(d)

        active_str = " + ".join(active) if active else "imdb-only"
        warning_str = "; ".join(warnings) if warnings else None

        return results, active_str, warning_str


# Module-level singleton
hybrid_service = HybridService()

