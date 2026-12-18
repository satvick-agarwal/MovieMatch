"""
backend/app/schemas/movies.py
=============================
Pydantic v2 request/response schemas for movie data.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class MovieSummary(BaseModel):
    """Lightweight movie card shown in search results and recommendation lists."""
    tmdb_id: int
    title: str
    genres: Optional[str] = None
    imdb_rating: Optional[float] = None
    poster_path: Optional[str] = None
    release_date: Optional[str] = None
    overview: Optional[str] = None


class MovieDetail(MovieSummary):
    """Full movie detail including all available metadata."""
    original_language: Optional[str] = None
    popularity: Optional[float] = None
    vote_count: Optional[int] = None
    catalog_row_idx: Optional[int] = None
    ml_movie_id: Optional[int] = None

