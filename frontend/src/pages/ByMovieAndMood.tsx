// ByMovieAndMood — Mode C: movie + mood combined
import { useState } from "react";
import type { MovieSummary, RecommendationResponse } from "../types";
import { getByMovieAndMood } from "../services/api";
import {
  MovieSearchInput,
  RecommendationList,
  LoadingState,
  ErrorState,
  EmptyState,
} from "../components";
import { useRatings } from "../hooks/useRatings";

export default function ByMovieAndMood() {
  const { ratingsMap, ratingsArray, rate } = useRatings();
  const [selected, setSelected] = useState<MovieSummary | null>(null);
  const [mood, setMood] = useState("");
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!selected || !mood.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const r = await getByMovieAndMood(selected.tmdb_id, mood.trim(), ratingsArray);
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <h1 className="page-title">✨ Movie + Mood</h1>
      <p className="page-subtitle">
        Combine a reference film with a mood or theme for precision recommendations.
      </p>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label className="form-label">Reference Movie</label>
          <MovieSearchInput
            onSelect={setSelected}
            selected={selected}
            onClear={() => { setSelected(null); setResult(null); }}
          />
        </div>
        <div className="form-group">
          <label className="form-label">Mood or Theme</label>
          <input
            type="text"
            value={mood}
            onChange={(e) => setMood(e.target.value)}
            placeholder="e.g. darker tone, more psychological…"
          />
        </div>
        <button className="btn btn-primary" type="submit" disabled={!selected || !mood.trim() || loading}>
          {loading ? "Finding…" : "Get Recommendations"}
        </button>
      </form>

      {loading && <LoadingState text="Combining signals…" />}
      {error && !loading && <ErrorState error={error} />}
      {result && !loading && (
        result.recommendations.length === 0
          ? <EmptyState text="No recommendations found." />
          : (
            <>
              <div className="section-title">
                Results for "{selected?.title}" + "{mood}"
              </div>
              <RecommendationList result={result} ratingsMap={ratingsMap} onRate={rate} />
            </>
          )
      )}
    </main>
  );
}
