// ByMovie — Mode A: content-based recommendations by reference film
import { useState } from "react";
import type { MovieSummary, RecommendationResponse } from "../types";
import { getByMovie } from "../services/api";
import {
  MovieSearchInput,
  RecommendationList,
  LoadingState,
  ErrorState,
  EmptyState,
} from "../components";
import { useRatings } from "../hooks/useRatings";

export default function ByMovie() {
  const { ratingsMap, ratingsArray, rate } = useRatings();
  const [selected, setSelected] = useState<MovieSummary | null>(null);
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!selected) return;
    setLoading(true);
    setError(null);
    try {
      const r = await getByMovie(selected.tmdb_id, ratingsArray);
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <h1 className="page-title">🎬 By Movie</h1>
      <p className="page-subtitle">
        Select a reference film to find content-similar recommendations.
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
        <button className="btn btn-primary" type="submit" disabled={!selected || loading}>
          {loading ? "Finding…" : "Find Similar Movies"}
        </button>
      </form>

      {loading && <LoadingState text="Finding similar movies…" />}
      {error && !loading && <ErrorState error={error} />}
      {result && !loading && (
        result.recommendations.length === 0
          ? <EmptyState text="No recommendations found." />
          : (
            <>
              <div className="section-title">Results for "{selected?.title}"</div>
              <RecommendationList result={result} ratingsMap={ratingsMap} onRate={rate} />
            </>
          )
      )}
    </main>
  );
}
