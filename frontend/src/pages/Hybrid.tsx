// Hybrid — Mode E: all signals combined
import { useState } from "react";
import type { MovieSummary, RecommendationResponse } from "../types";
import { getHybrid } from "../services/api";
import {
  MovieSearchInput,
  StarRating,
  RecommendationList,
  LoadingState,
  ErrorState,
  EmptyState,
} from "../components";
import { useRatings } from "../hooks/useRatings";

export default function Hybrid() {
  const { ratingsMap, ratingsArray, rate, clearAll } = useRatings();
  const [refMovie, setRefMovie] = useState<MovieSummary | null>(null);
  const [mood, setMood] = useState("");
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [addTarget, setAddTarget] = useState<MovieSummary | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const r = await getHybrid(
        ratingsArray,
        refMovie?.tmdb_id ?? null,
        mood.trim() || null,
      );
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  const canSubmit = ratingsArray.length > 0 || refMovie || mood.trim();

  return (
    <main className="page">
      <h1 className="page-title">🔀 Hybrid</h1>
      <p className="page-subtitle">
        Combine your ratings, a reference film, and a mood for the strongest signal.
        You need at least one rating to use this mode.
      </p>

      {/* Add movie to rate */}
      <div className="form-group">
        <label className="form-label">Add a movie to rate</label>
        <MovieSearchInput
          onSelect={setAddTarget}
          placeholder="Search for a movie to rate…"
        />
      </div>

      {addTarget && (
        <div
          style={{
            background: "var(--bg-elevated)",
            border: "1px solid var(--border)",
            borderRadius: "var(--radius)",
            padding: "1rem",
            marginBottom: "1rem",
            display: "flex",
            alignItems: "center",
            gap: "1rem",
            flexWrap: "wrap",
          }}
        >
          <div style={{ flex: 1, minWidth: 160 }}>
            <div style={{ fontWeight: 600 }}>{addTarget.title}</div>
            <StarRating
              value={ratingsMap.get(addTarget.tmdb_id) ?? 0}
              onChange={(v) => rate(addTarget.tmdb_id, v)}
            />
          </div>
          <button className="btn btn-secondary" type="button" onClick={() => setAddTarget(null)}>Done</button>
        </div>
      )}

      {ratingsArray.length > 0 && (
        <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "1rem", display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <span>🗂 {ratingsArray.length} ratings</span>
          <button className="btn-clear-rating" onClick={clearAll} style={{ fontSize: "0.78rem" }}>Clear all</button>
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label className="form-label">Reference Film (optional)</label>
          <MovieSearchInput
            onSelect={setRefMovie}
            selected={refMovie}
            onClear={() => setRefMovie(null)}
            placeholder="Choose a reference film…"
          />
        </div>

        <div className="form-group">
          <label className="form-label">Mood or Theme (optional)</label>
          <input
            type="text"
            value={mood}
            onChange={(e) => setMood(e.target.value)}
            placeholder="e.g. intense space opera with great visuals…"
          />
        </div>

        <p style={{ fontSize: "0.78rem", color: "var(--text-dim)", marginBottom: "1rem" }}>
          Default weights: neural 50 · content 35 · IMDb 15 (provisional)
        </p>

        <button className="btn btn-primary" type="submit" disabled={!canSubmit || loading}>
          {loading ? "Computing…" : "Get Hybrid Recommendations"}
        </button>
      </form>

      {!canSubmit && (
        <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginTop: "0.5rem" }}>
          Add at least one rating to use Hybrid mode.
        </p>
      )}

      {loading && <LoadingState text="Combining all signals…" />}
      {error && !loading && <ErrorState error={error} />}
      {result && !loading && (
        result.recommendations.length === 0
          ? <EmptyState text="No hybrid recommendations. Try adding a rating or reference film." />
          : (
            <>
              <div className="section-title">Hybrid Results</div>
              <RecommendationList result={result} ratingsMap={ratingsMap} onRate={rate} />
            </>
          )
      )}
    </main>
  );
}
