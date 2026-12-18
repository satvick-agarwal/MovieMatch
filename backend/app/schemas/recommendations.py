"""
backend/app/schemas/recommendations.py
=======================================
Pydantic v2 request/response schemas for all recommendation endpoints.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator

from .movies import MovieSummary


# ---------------------------------------------------------------------------
# Shared input building block
# ---------------------------------------------------------------------------

class RatedMovie(BaseModel):
    """A single user-provided movie rating (1–5 integer scale)."""
    tmdb_id: int
    rating: int = Field(..., ge=1, le=5, description="User rating 1 (dislike) – 5 (love)")

    @field_validator("rating")
    @classmethod
    def rating_in_range(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("Rating must be between 1 and 5")
        return v


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class ByMovieRequest(BaseModel):
    tmdb_id: int
    top_n: int = Field(10, ge=1, le=50)
    user_ratings: list[RatedMovie] = Field(
        default_factory=list,
        description="Current user ratings (used to enforce exclusions)",
    )


class ByMoodRequest(BaseModel):
    mood_text: str = Field(..., min_length=1, max_length=500)
    top_n: int = Field(10, ge=1, le=50)
    user_ratings: list[RatedMovie] = Field(default_factory=list)


class ByMovieAndMoodRequest(BaseModel):
    tmdb_id: int
    mood_text: str = Field(..., min_length=1, max_length=500)
    top_n: int = Field(10, ge=1, le=50)
    user_ratings: list[RatedMovie] = Field(default_factory=list)


class PersonalizedRequest(BaseModel):
    """
    New-user personalization via temporary profile adaptation.
    Requires at least 1 rated movie.
    """
    user_ratings: list[RatedMovie] = Field(
        ...,
        min_length=1,
        description="Movies rated by this user (1–5 scale). At least 1 required.",
    )
    top_n: int = Field(10, ge=1, le=50)

    @field_validator("user_ratings")
    @classmethod
    def no_duplicate_movies(cls, v: list[RatedMovie]) -> list[RatedMovie]:
        seen = set()
        for r in v:
            if r.tmdb_id in seen:
                raise ValueError(f"Duplicate tmdb_id in ratings: {r.tmdb_id}")
            seen.add(r.tmdb_id)
        return v


class HybridRequest(BaseModel):
    """
    Hybrid recommendation combining collaborative + content signals.
    At least user_ratings must be non-empty.
    Optional: reference movie and/or mood text.
    """
    user_ratings: list[RatedMovie] = Field(
        ...,
        min_length=1,
        description="User's rated movies (1–5). At least 1 required.",
    )
    tmdb_id: Optional[int] = Field(None, description="Optional reference movie")
    mood_text: Optional[str] = Field(None, min_length=1, max_length=500)
    top_n: int = Field(10, ge=1, le=50)

    @field_validator("user_ratings")
    @classmethod
    def no_duplicate_movies(cls, v: list[RatedMovie]) -> list[RatedMovie]:
        seen = set()
        for r in v:
            if r.tmdb_id in seen:
                raise ValueError(f"Duplicate tmdb_id in ratings: {r.tmdb_id}")
            seen.add(r.tmdb_id)
        return v


# ---------------------------------------------------------------------------
# Response bodies
# ---------------------------------------------------------------------------

class RecommendedMovie(MovieSummary):
    """A single recommended movie with its score and explanation."""
    score: Optional[float] = None
    score_components: Optional[dict[str, float]] = None
    recommendation_type: str = "content"      # content | neural | hybrid | fallback


class RecommendationResponse(BaseModel):
    """Standard envelope for all recommendation endpoints."""
    recommendations: list[RecommendedMovie]
    mode: str
    model_version: Optional[str] = None
    coverage_note: Optional[str] = None
    excluded_count: int = 0
    warning: Optional[str] = None

