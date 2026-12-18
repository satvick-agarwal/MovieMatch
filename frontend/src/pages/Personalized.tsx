// Personalized — Mode D: neural collaborative filtering
import { useState } from "react";
import type { MovieSummary, RecommendationResponse } from "../types";
import { getPersonalized } from "../services/api";
import {
  MovieSearchInput,
  StarRating,
  RecommendationList,
  LoadingState,
  ErrorState,
  EmptyState,
} from "../components";
import { useRatings } from "../hooks/useRatings";
import { releaseYear } from "../types";

export default function Personalized() {
  const { ratingsMap, ratingsArray, rate, clearRating, clearAll } = useRatings();
  const [addTarget, setAddTarget] = useState<MovieSummary | null>(null);
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (ratingsArray.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const r = await getPersonalized(ratingsArray);
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <h1 className="page-title">🧠 Personalized</h1>
      <p className="page-subtitle">
        Rate at least 3 movies to get neural collaborative-filtering recommendations.
        Ratings are saved in your browser and sent with every request.
      </p>

      {/* Add a movie to rate */}
      <div className="form-group">
        <label className="form-label">Add a movie to rate</label>
        <MovieSearchInput
          onSelect={(m) => setAddTarget(m)}
          placeholder="Search and select a movie to rate…"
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
          <div style={{ flex: 1, minWidth: 200 }}>
            <div style={{ fontWeight: 600 }}>{addTarget.title}</div>
            <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "0.5rem" }}>
              {releaseYear(addTarget)}
            </div>
            <StarRating
              value={ratingsMap.get(addTarget.tmdb_id) ?? 0}
              onChange={(v) => rate(addTarget.tmdb_id, v)}
            />
            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
              Click a star to rate (1–5). Click again to remove.
            </div>
          </div>
          <button className="btn btn-secondary" type="button" onClick={() => setAddTarget(null)}>
            Done
          </button>
        </div>
      )}

      {/* Current ratings */}
      {ratingsArray.length > 0 && (
        <div
          style={{
            background: "var(--bg-card)",
            border: "1px solid var(--border)",
            borderRadius: "var(--radius-lg)",
            padding: "1rem",
            marginBottom: "1.2rem",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
            <strong style={{ fontSize: "0.9rem" }}>Your Ratings ({ratingsArray.length})</strong>
            <button className="btn btn-secondary" style={{ fontSize: "0.78rem" }} onClick={clearAll}>Clear all</button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", maxHeight: 220, overflowY: "auto" }}>
            {ratingsArray.map(({ tmdb_id, rating }) => (
              <div key={tmdb_id} style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.85rem" }}>
                <span style={{ flex: 1, color: "var(--text-muted)" }}>ID {tmdb_id}</span>
                <StarRating value={rating} onChange={(v) => rate(tmdb_id, v)} />
                <button className="btn-clear-rating" onClick={() => clearRating(tmdb_id)}>✕</button>
              </div>
            ))}
          </div>
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <button
          className="btn btn-primary"
          type="submit"
          disabled={ratingsArray.length === 0 || loading}
        >
          {loading
            ? "Personalizing…"
            : ratingsArray.length === 0
              ? "Rate movies first"
              : `Get Personalized Picks (${ratingsArray.length} ratings)`}
        </button>
      </form>

      {ratingsArray.length > 0 && ratingsArray.length < 3 && (
        <p style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginTop: "0.5rem" }}>
          Rate at least 3 movies for better neural predictions. ({3 - ratingsArray.length} more needed)
        </p>
      )}

      {loading && <LoadingState text="Running neural inference…" />}
      {error && !loading && <ErrorState error={error} />}
      {result && !loading && (
        result.recommendations.length === 0
          ? <EmptyState text="No personalized recommendations. Try rating more movies." />
          : (
            <>
              <div className="section-title">Your Picks</div>
              <RecommendationList result={result} ratingsMap={ratingsMap} onRate={rate} />
            </>
          )
      )}
    </main>
  );
}
