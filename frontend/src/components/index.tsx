// ============================================================
// Shared components — use actual backend schema field names
// MovieSummary.genres = string | null  (comma-separated)
// MovieSummary.poster_path = "/abc.jpg" (needs TMDB base URL)
// MovieSummary.release_date = "YYYY-MM-DD"
// RecommendedMovie extends MovieSummary + {score, recommendation_type}
// RecommendationResponse = {recommendations, mode, model_version, coverage_note, warning}
// ============================================================

import { useState, useEffect, useRef, useCallback } from "react";
import type { MovieSummary, RecommendedMovie, RatedMovie, RecommendationResponse } from "../types";
import { genreList, posterUrl, releaseYear } from "../types";
import { searchMovies } from "../services/api";

// ---- StarRating ---------------------------------------------
interface StarRatingProps {
  value: number; // 0 = unrated
  onChange: (v: number) => void;
  readOnly?: boolean;
}
export function StarRating({ value, onChange, readOnly = false }: StarRatingProps) {
  const [hover, setHover] = useState(0);
  const display = hover || value;
  return (
    <div className="star-row" role="group" aria-label="Star rating">
      {[1, 2, 3, 4, 5].map((s) => (
        <button
          key={s}
          className={`star-btn ${display >= s ? "on" : ""}`}
          onClick={() => !readOnly && onChange(s === value ? 0 : s)}
          onMouseEnter={() => !readOnly && setHover(s)}
          onMouseLeave={() => !readOnly && setHover(0)}
          aria-label={`${s} star${s > 1 ? "s" : ""}`}
          type="button"
        >
          ★
        </button>
      ))}
    </div>
  );
}

// ---- MovieCard ----------------------------------------------
interface MovieCardProps {
  movie: RecommendedMovie | MovieSummary;
  userRating?: number;
  onRate?: (tmdbId: number, rating: number) => void;
  rank?: number;
}
export function MovieCard({ movie, userRating = 0, onRate, rank }: MovieCardProps) {
  const isRec = "recommendation_type" in movie;
  const rec = isRec ? (movie as RecommendedMovie) : null;
  const url = posterUrl(movie);
  const year = releaseYear(movie);
  const genres = genreList(movie);
  const recType = rec?.recommendation_type ?? "";

  return (
    <div className="movie-card">
      {rec && recType && (
        <span className={`rec-type-badge ${recType}`}>
          {recType}
        </span>
      )}
      {url ? (
        <img src={url} alt={movie.title} className="movie-card-poster" loading="lazy" />
      ) : (
        <div className="movie-card-poster-placeholder">🎬</div>
      )}
      <div className="movie-card-body">
        <div className="movie-card-title" title={movie.title}>
          {rank ? `${rank}. ` : ""}{movie.title}
        </div>
        {year && <div className="movie-card-year">{year}</div>}
        {movie.imdb_rating != null && (
          <div className="movie-card-rating">⭐ {movie.imdb_rating.toFixed(1)}</div>
        )}
        <div className="movie-card-genres">
          {genres.slice(0, 3).map((g) => (
            <span key={g} className="genre-tag">{g}</span>
          ))}
        </div>
        {rec?.score != null && (
          <div className="score-bar-wrap">
            <div className="score-bar-label">Score: {rec.score.toFixed(3)}</div>
            <div className="score-bar-track">
              <div
                className="score-bar-fill"
                style={{ width: `${Math.min(100, Math.abs(rec.score) * 100)}%` }}
              />
            </div>
          </div>
        )}
        {onRate && (
          <div style={{ marginTop: "0.5rem" }}>
            <StarRating value={userRating} onChange={(v) => onRate(movie.tmdb_id, v)} />
          </div>
        )}
      </div>
    </div>
  );
}

// ---- MovieSearchInput ----------------------------------------
interface MovieSearchInputProps {
  placeholder?: string;
  onSelect: (movie: MovieSummary) => void;
  selected?: MovieSummary | null;
  onClear?: () => void;
}
export function MovieSearchInput({
  placeholder = "Search for a movie…",
  onSelect,
  selected,
  onClear,
}: MovieSearchInputProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<MovieSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  const search = useCallback((q: string) => {
    if (timer.current) clearTimeout(timer.current);
    if (!q.trim()) { setResults([]); setOpen(false); return; }
    timer.current = setTimeout(async () => {
      setLoading(true);
      try {
        const r = await searchMovies(q, 12);
        setResults(r);
        setOpen(true);
      } catch {
        setResults([]);
      } finally {
        setLoading(false);
      }
    }, 300);
  }, []);

  if (selected) {
    const url = posterUrl(selected);
    const year = releaseYear(selected);
    return (
      <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
        {url && (
          <img src={url} style={{ width: 36, height: 54, objectFit: "cover", borderRadius: 4 }} />
        )}
        <div>
          <div style={{ fontWeight: 600 }}>{selected.title}</div>
          {year && <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>{year}</div>}
        </div>
        {onClear && (
          <button className="btn btn-secondary" onClick={onClear} type="button" style={{ marginLeft: "auto" }}>
            Change
          </button>
        )}
      </div>
    );
  }

  return (
    <div ref={ref} className="search-wrap">
      <span className="search-icon">🔍</span>
      <input
        className="search-input"
        type="text"
        value={query}
        placeholder={placeholder}
        onChange={(e) => { setQuery(e.target.value); search(e.target.value); }}
        onFocus={() => results.length > 0 && setOpen(true)}
      />
      {loading && (
        <span style={{ position: "absolute", right: "1rem", top: "50%", transform: "translateY(-50%)", fontSize: "0.75rem", color: "var(--text-muted)" }}>…</span>
      )}
      {open && results.length > 0 && (
        <div className="search-results-dropdown">
          {results.map((m) => {
            const url = posterUrl(m);
            const year = releaseYear(m);
            const genres = genreList(m).slice(0, 2).join(", ");
            return (
              <div
                key={m.tmdb_id}
                className="search-result-item"
                onClick={() => { onSelect(m); setQuery(""); setOpen(false); setResults([]); }}
              >
                {url
                  ? <img src={url} className="search-result-thumb" />
                  : <div className="search-result-thumb" style={{ display: "flex", alignItems: "center", justifyContent: "center", fontSize: "1.2rem" }}>🎬</div>
                }
                <div className="search-result-info">
                  <div className="title">{m.title}</div>
                  <div className="meta">{year}{genres ? ` · ${genres}` : ""}</div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ---- RecommendationList -------------------------------------
interface RecommendationListProps {
  result: RecommendationResponse;
  ratingsMap: Map<number, number>;
  onRate: (tmdbId: number, rating: number) => void;
}
export function RecommendationList({ result, ratingsMap, onRate }: RecommendationListProps) {
  const { recommendations, mode, warning, coverage_note } = result;
  const isFallback = recommendations.some((r) => r.recommendation_type === "fallback");

  return (
    <div>
      <div className="model-banner">
        <span>Mode: <strong>{mode}</strong></span>
        {result.model_version && <span>Model: {result.model_version}</span>}
        {isFallback && <span style={{ color: "var(--accent-dim)" }}>⚠ Fallback used</span>}
      </div>
      {warning && (
        <div className="fallback-notice">{warning}</div>
      )}
      {coverage_note && coverage_note !== warning && (
        <div className="fallback-notice" style={{ borderLeftColor: "var(--neural)" }}>{coverage_note}</div>
      )}
      <div className="movie-grid">
        {recommendations.map((rec, i) => (
          <MovieCard
            key={rec.tmdb_id}
            movie={rec}
            rank={i + 1}
            userRating={ratingsMap.get(rec.tmdb_id) ?? 0}
            onRate={onRate}
          />
        ))}
      </div>
    </div>
  );
}

// ---- RatingsSidebar -----------------------------------------
interface RatingsSidebarProps {
  ratingsArray: RatedMovie[];
  onClear: (id: number) => void;
  onClearAll: () => void;
}
export function RatingsSidebar({ ratingsArray, onClear, onClearAll }: RatingsSidebarProps) {
  if (ratingsArray.length === 0) return null;
  return (
    <div className="ratings-sidebar">
      <h3>Your Ratings ({ratingsArray.length})</h3>
      <div className="ratings-list">
        {ratingsArray.map(({ tmdb_id, rating }) => (
          <div key={tmdb_id} className="ratings-list-item">
            <span className="ratings-list-title">ID {tmdb_id}</span>
            <StarRating value={rating} onChange={() => { }} readOnly />
            <button className="btn-clear-rating" onClick={() => onClear(tmdb_id)}>✕</button>
          </div>
        ))}
      </div>
      {ratingsArray.length > 1 && (
        <button className="btn btn-secondary" onClick={onClearAll} style={{ marginTop: "0.75rem", width: "100%", fontSize: "0.82rem" }}>
          Clear all ratings
        </button>
      )}
    </div>
  );
}

// ---- State helpers ------------------------------------------
export function LoadingState({ text = "Loading…" }: { text?: string }) {
  return (
    <div className="loading-state">
      <div className="loading-spinner" />
      <div>{text}</div>
    </div>
  );
}

export function EmptyState({ text = "No results." }: { text?: string }) {
  return <div className="empty-state">{text}</div>;
}

export function ErrorState({ error }: { error: string }) {
  return <div className="error-state">⚠ {error}</div>;
}
