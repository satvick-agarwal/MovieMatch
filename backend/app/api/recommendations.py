"""
backend/app/api/recommendations.py
=====================================
All five recommendation mode endpoints.

Modes:
  A. POST /recommendations/by-movie
  B. POST /recommendations/by-mood
  C. POST /recommendations/by-movie-and-mood
  D. POST /recommendations/personalized
  E. POST /recommendations/hybrid

Shared exclusion logic:
  - Explicitly disliked (rating 1–2) movies are excluded from every result.
  - Reference movie is excluded from its own recommendations.
  - Previously rated support movies are excluded from personalized/hybrid results.
  - Duplicate movies never appear twice.
  - Exclusions are applied server-side before returning results.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException

from ..schemas.recommendations import (
    ByMovieRequest,
    ByMoodRequest,
    ByMovieAndMoodRequest,
    HybridRequest,
    PersonalizedRequest,
    RecommendationResponse,
    RecommendedMovie,
)
from ..services import catalog, content_service, neural_service, hybrid_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/recommendations", tags=["Recommendations"])


# ---------------------------------------------------------------------------
# Shared helper: convert raw dicts to RecommendedMovie, deduplicate
# ---------------------------------------------------------------------------

def _to_response(
    raw: list[dict],
    mode: str,
    model_version: Optional[str] = None,
    coverage_note: Optional[str] = None,
    excluded_count: int = 0,
    warning: Optional[str] = None,
) -> RecommendationResponse:
    seen_ids: set[int] = set()
    items: list[RecommendedMovie] = []
    for d in raw:
        tid = d.get("tmdb_id")
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        items.append(RecommendedMovie(**d))

    return RecommendationResponse(
        recommendations=items,
        mode=mode,
        model_version=model_version,
        coverage_note=coverage_note,
        excluded_count=excluded_count,
        warning=warning,
    )


def _ratings_as_dicts(user_ratings) -> list[dict]:
    return [{"tmdb_id": r.tmdb_id, "rating": r.rating} for r in user_ratings]


# ---------------------------------------------------------------------------
# Mode A: By Movie
# ---------------------------------------------------------------------------

@router.post("/by-movie", response_model=RecommendationResponse)
async def recommend_by_movie(body: ByMovieRequest):
    """
    Discover movies similar to a chosen reference film (content-based, Mode A).
    Excludes the reference movie, any explicitly disliked (1–2) movies, and duplicates.
    """
    user_ratings = _ratings_as_dicts(body.user_ratings)
    results, warning = content_service.by_movie(
        tmdb_id=body.tmdb_id,
        top_n=body.top_n,
        user_ratings=user_ratings,
    )
    if not results and warning:
        raise HTTPException(status_code=404, detail=warning)

    return _to_response(results, mode="by-movie", warning=warning)


# ---------------------------------------------------------------------------
# Mode B: By Mood
# ---------------------------------------------------------------------------

@router.post("/by-mood", response_model=RecommendationResponse)
async def recommend_by_mood(body: ByMoodRequest):
    """
    Discover movies matching a mood or free-text description (content-based, Mode B).
    Accepts mood keywords (happy, romantic, action, …) or any free text.
    """
    user_ratings = _ratings_as_dicts(body.user_ratings)
    results, warning = content_service.by_mood(
        mood_text=body.mood_text,
        top_n=body.top_n,
        user_ratings=user_ratings,
    )
    return _to_response(results, mode="by-mood", warning=warning)


# ---------------------------------------------------------------------------
# Mode C: By Movie + Mood
# ---------------------------------------------------------------------------

@router.post("/by-movie-and-mood", response_model=RecommendationResponse)
async def recommend_by_movie_and_mood(body: ByMovieAndMoodRequest):
    """
    Combine a reference movie and a mood/text description (content-based, Mode C).
    This is a distinct mode from the neural hybrid (Mode E).
    """
    user_ratings = _ratings_as_dicts(body.user_ratings)
    results, warning = content_service.by_movie_and_mood(
        tmdb_id=body.tmdb_id,
        mood_text=body.mood_text,
        top_n=body.top_n,
        user_ratings=user_ratings,
    )
    return _to_response(results, mode="by-movie-and-mood", warning=warning)


# ---------------------------------------------------------------------------
# Mode D: Personalized (new-user adaptation)
# ---------------------------------------------------------------------------

@router.post("/personalized", response_model=RecommendationResponse)
async def recommend_personalized(body: PersonalizedRequest):
    """
    New-user personalization via temporary embedding adaptation (Mode D).

    The user submits 1–5 ratings for movies they know.
    The backend adapts a temporary user representation and ranks unseen movies.

    Coverage behaviour:
      - If no rated movies are in the neural model's vocabulary → content fallback.
      - If some rated movies are outside neural coverage → noted in coverage_note.
      - Explicitly disliked (1–2) movies are excluded from results.
      - Previously rated (support) movies are excluded from results.
    """
    user_ratings = _ratings_as_dicts(body.user_ratings)
    rated_tmdb_ids = {r["tmdb_id"] for r in user_ratings}

    # Candidate pool: full catalog minus exclusions
    disliked = {r["tmdb_id"] for r in user_ratings if r["rating"] <= 2}
    excluded = rated_tmdb_ids | disliked

    all_tmdb_ids = catalog.df["tmdb_id"].astype(int).tolist()
    candidates   = [tid for tid in all_tmdb_ids if tid not in excluded]

    # Neural coverage check
    covered, uncovered = neural_service.neural_coverage_for(
        [r["tmdb_id"] for r in user_ratings]
    )

    coverage_parts: list[str] = []
    if uncovered:
        coverage_parts.append(
            f"{len(uncovered)}/{len(user_ratings)} rated movies outside neural coverage "
            "(used as content signals where available)."
        )

    warning: Optional[str] = None
    if len(body.user_ratings) <= 2:
        warning = (
            f"Only {len(body.user_ratings)} rating(s) provided. "
            "More ratings typically yield a more informative profile."
        )

    if not neural_service.is_loaded:
        # Full content fallback
        sem_scores, sem_warn = content_service.semantic_profile_scores(user_ratings)
        if sem_scores is None:
            return _to_response(
                [], mode="personalized",
                coverage_note=neural_service.coverage_note + (f" {sem_warn}" if sem_warn else ""),
                warning=warning or sem_warn,
            )
        results = content_service._top_n(sem_scores, body.top_n, excluded, mode="fallback")
        return _to_response(
            results, mode="personalized",
            coverage_note="Neural model unavailable; using content-based fallback.",
            warning=warning,
        )

    # Neural personalization
    neural_scores, method = neural_service.score_for_new_user(user_ratings, candidates)

    if method == "content_fallback":
        coverage_parts.append("No rated movies found in neural vocabulary; using content-based fallback.")
        sem_scores, sem_warn = content_service.semantic_profile_scores(user_ratings)
        if sem_scores is None:
            return _to_response(
                [], mode="personalized",
                coverage_note=" ".join(coverage_parts),
                warning=warning or sem_warn,
            )
        results = content_service._top_n(sem_scores, body.top_n, excluded, mode="fallback")
        return _to_response(
            results, mode="personalized",
            coverage_note=" ".join(coverage_parts),
            warning=warning,
        )

    # Rank candidates by neural score
    scored = sorted(
        zip(candidates, neural_scores.tolist()),
        key=lambda x: x[1], reverse=True
    )
    raw_results = []
    for tid, score in scored:
        if len(raw_results) >= body.top_n:
            break
        movie = catalog.movie_by_tmdb(tid)
        if movie is None:
            continue
        movie["score"] = score
        movie["recommendation_type"] = "neural"
        raw_results.append(movie)

    return _to_response(
        raw_results,
        mode="personalized",
        model_version=neural_service.model_version,
        coverage_note=" ".join(coverage_parts) or neural_service.coverage_note,
        excluded_count=len(excluded),
        warning=warning,
    )


# ---------------------------------------------------------------------------
# Mode E: Hybrid
# ---------------------------------------------------------------------------

@router.post("/hybrid", response_model=RecommendationResponse)
async def recommend_hybrid(body: HybridRequest):
    """
    Hybrid recommendation combining collaborative + content signals (Mode E).

    Accepts:
      - user_ratings (required, ≥1)
      - tmdb_id (optional reference movie)
      - mood_text (optional mood / free-text)

    Signal combination:
      hybrid_score = w_neural * norm(neural) + w_content * norm(content) + w_imdb * norm(imdb)

    Missing signals are handled transparently:
      - No neural model → content + imdb only.
      - No reference / mood → semantic profile from ratings.
      - Neutral-only profile without reference/mood → content omitted, explained.

    Exclusions:
      - Rated support movies excluded.
      - Explicitly disliked (1–2) excluded.
      - Reference movie excluded.
      - Duplicates never appear.
    """
    user_ratings = _ratings_as_dicts(body.user_ratings)

    results, active_components, warning = hybrid_service.recommend(
        user_ratings=user_ratings,
        ref_tmdb_id=body.tmdb_id,
        mood_text=body.mood_text,
        top_n=body.top_n,
    )

    if not results:
        return _to_response(
            [], mode="hybrid",
            warning=warning or "No eligible candidates returned.",
        )

    return _to_response(
        results,
        mode=f"hybrid ({active_components})",
        model_version=neural_service.model_version if neural_service.is_loaded else None,
        coverage_note=neural_service.coverage_note,
        excluded_count=len({r["tmdb_id"] for r in user_ratings}),
        warning=warning,
    )

