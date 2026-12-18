// ByMood — Mode B: recommendations by mood/text query
import { useState } from "react";
import type { RecommendationResponse } from "../types";
import { getByMood } from "../services/api";
import {
  RecommendationList,
  LoadingState,
  ErrorState,
  EmptyState,
} from "../components";
import { useRatings } from "../hooks/useRatings";

const SUGGESTIONS = [
  "90s sci-fi with practical effects",
  "feel-good comedy for a rainy day",
  "psychological thriller with a twist ending",
  "epic fantasy adventure",
  "heartwarming family drama",
  "stylish crime heist",
];

export default function ByMood() {
  const { ratingsMap, ratingsArray, rate } = useRatings();
  const [mood, setMood] = useState("");
  const [result, setResult] = useState<RecommendationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!mood.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const r = await getByMood(mood.trim(), ratingsArray);
      setResult(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <h1 className="page-title">🎭 By Mood</h1>
      <p className="page-subtitle">
        Describe what you want to watch — in your own words.
      </p>
      <form onSubmit={handleSubmit}>
        <div className="form-group">
          <label className="form-label">What are you in the mood for?</label>
          <textarea
            value={mood}
            onChange={(e) => setMood(e.target.value)}
            placeholder="e.g. a thrilling sci-fi with surprising twists…"
            rows={3}
            style={{ resize: "vertical" }}
          />
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", marginBottom: "1rem" }}>
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              className="btn btn-secondary"
              style={{ fontSize: "0.78rem", padding: "0.3rem 0.75rem" }}
              onClick={() => setMood(s)}
            >
              {s}
            </button>
          ))}
        </div>
        <button className="btn btn-primary" type="submit" disabled={!mood.trim() || loading}>
          {loading ? "Searching…" : "Find Movies"}
        </button>
      </form>

      {loading && <LoadingState text="Searching by mood…" />}
      {error && !loading && <ErrorState error={error} />}
      {result && !loading && (
        result.recommendations.length === 0
          ? <EmptyState text="No recommendations found." />
          : (
            <>
              <div className="section-title">Results for "{mood}"</div>
              <RecommendationList result={result} ratingsMap={ratingsMap} onRate={rate} />
            </>
          )
      )}
    </main>
  );
}
