"""
backend/app/api/movies.py
==========================
Movie catalog search and detail endpoints.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..schemas.movies import MovieDetail, MovieSummary
from ..services import catalog

router = APIRouter(prefix="/movies", tags=["Movies"])


@router.get("/search", response_model=list[MovieSummary])
async def search_movies(
    q: str = Query(..., min_length=1, max_length=200, description="Search query"),
    limit: int = Query(20, ge=1, le=100),
):
    """Case-insensitive substring search across all movie titles."""
    results = catalog.search(q, limit=limit)
    return results


@router.get("/{tmdb_id}", response_model=MovieDetail)
async def get_movie(tmdb_id: int):
    """Return full metadata for a single movie by TMDB ID."""
    movie = catalog.movie_by_tmdb(tmdb_id)
    if movie is None:
        raise HTTPException(status_code=404, detail=f"Movie tmdb_id={tmdb_id} not found.")
    return movie

