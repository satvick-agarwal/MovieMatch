// About — model metrics, data sources, limitations
import { useState, useEffect } from "react";
import type { MetricsResponse, HealthResponse } from "../types";
import { getModelMetrics, getHealth } from "../services/api";
import { LoadingState, ErrorState } from "../components";

const BASELINE_NAMES = ["Random", "Popularity", "IMDb", "Content"];
const PROMOTED_MODEL = "MF";

export default function About() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      try {
        const [m, h] = await Promise.all([getModelMetrics(), getHealth()]);
        setMetrics(m);
        setHealth(h);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load metrics");
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  const models = metrics?.results?.models ?? null;
  const promoted = models?.[PROMOTED_MODEL] ?? null;
  const baselines = models
    ? BASELINE_NAMES.filter((n) => n in models).map((n) => ({ name: n, data: models[n] }))
    : [];

  return (
    <main className="page">
      <h1 className="page-title">About MovieMatch</h1>
      <p className="page-subtitle">
        A neural hybrid movie recommender — trained on MovieLens data.
        All model results are actual measured values, not aspirational targets.
      </p>

      {health && (
        <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border)", borderRadius: "var(--radius)", padding: "0.75rem 1rem", marginBottom: "1.5rem", fontSize: "0.88rem", display: "flex", gap: "1.5rem", flexWrap: "wrap" }}>
          <span>Status: <strong style={{ color: health.status === "ok" ? "var(--success)" : "var(--error)" }}>{health.status.toUpperCase()}</strong></span>
          <span>Model: <strong>{health.model_loaded ? "Loaded" : "Not loaded"}</strong></span>
          {health.model_version && <span>Version: <strong>{health.model_version}</strong></span>}
        </div>
      )}

      {loading && <LoadingState text="Loading metrics…" />}
      {error && !loading && <ErrorState error={error} />}

      {metrics && !loading && !metrics.available && (
        <div className="fallback-notice">{metrics.experiment_note ?? "No results. Run python scripts/run_experiment.py"}</div>
      )}

      {metrics?.available && models && (
        <>
          {metrics.experiment_note && (
            <p style={{ fontSize: "0.78rem", color: "var(--text-dim)", marginBottom: "1.2rem" }}>{metrics.experiment_note}</p>
          )}

          <div className="section-title">Model Performance (Actual Results)</div>
          <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "1rem" }}>
            Evaluated on MovieLens ml-latest-small. HR@K = fraction of users where the held-out positive item appears in top-K. Scores are <em>not</em> calibrated probabilities.
          </p>

          <div className="section-title" style={{ fontSize: "0.9rem" }}>Split A — Historical Users</div>
          <table className="metrics-table">
            <thead><tr><th>Model</th><th>HR@10</th><th>NDCG@10</th><th>HR@5</th><th>NDCG@5</th></tr></thead>
            <tbody>
              {baselines.map(({ name, data }) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{data.split_a["HR@10"].toFixed(4)}</td>
                  <td>{data.split_a["NDCG@10"].toFixed(4)}</td>
                  <td>{data.split_a["HR@5"].toFixed(4)}</td>
                  <td>{data.split_a["NDCG@5"].toFixed(4)}</td>
                </tr>
              ))}
              {promoted && (
                <tr style={{ background: "var(--bg-elevated)", fontWeight: 700 }}>
                  <td>{PROMOTED_MODEL} (promoted)</td>
                  <td>{promoted.split_a["HR@10"].toFixed(4)}</td>
                  <td>{promoted.split_a["NDCG@10"].toFixed(4)}</td>
                  <td>{promoted.split_a["HR@5"].toFixed(4)}</td>
                  <td>{promoted.split_a["NDCG@5"].toFixed(4)}</td>
                </tr>
              )}
            </tbody>
          </table>

          <div className="section-title" style={{ fontSize: "0.9rem", marginTop: "1.5rem" }}>Split B — New Users (user-disjoint)</div>
          <table className="metrics-table">
            <thead><tr><th>Model</th><th>HR@10</th><th>NDCG@10</th></tr></thead>
            <tbody>
              {baselines.map(({ name, data }) => data.split_b_test && (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{data.split_b_test["HR@10"].toFixed(4)}</td>
                  <td>{data.split_b_test["NDCG@10"].toFixed(4)}</td>
                </tr>
              ))}
              {promoted?.split_b_test && (
                <tr style={{ background: "var(--bg-elevated)", fontWeight: 700 }}>
                  <td>{PROMOTED_MODEL} (promoted)</td>
                  <td>{promoted.split_b_test["HR@10"].toFixed(4)}</td>
                  <td>{promoted.split_b_test["NDCG@10"].toFixed(4)}</td>
                </tr>
              )}
            </tbody>
          </table>

          <div className="fallback-notice" style={{ marginTop: "1rem" }}>
            <strong>Honest finding:</strong> On Split B (truly new users), the neural model does not outperform Popularity (MF HR@10 = 0.4828 vs Popularity 0.5641). This is expected — collaborative filtering needs history. The backend falls back to Popularity for users with ≤ 2 ratings.
          </div>
        </>
      )}

      <div className="section-title">Data Sources</div>
      <ul style={{ fontSize: "0.9rem", lineHeight: 2, paddingLeft: "1.5rem", color: "var(--text-muted)" }}>
        <li><strong style={{ color: "var(--text)" }}>MovieLens ml-latest-small</strong> — Harper & Konstan (2015). <a href="https://grouplens.org/datasets/movielens/" target="_blank" rel="noreferrer">grouplens.org</a></li>
        <li><strong style={{ color: "var(--text)" }}>TMDB</strong> — 30,000-movie catalog. Non-commercial terms. <a href="https://www.themoviedb.org/terms-of-use" target="_blank" rel="noreferrer">themoviedb.org</a></li>
        <li><strong style={{ color: "var(--text)" }}>sentence-transformers/all-MiniLM-L6-v2</strong> — 384-dim embeddings. Apache 2.0.</li>
      </ul>

      <div className="section-title">Known Limitations</div>
      <ul style={{ fontSize: "0.9rem", lineHeight: 2, paddingLeft: "1.5rem", color: "var(--text-muted)" }}>
        <li>Neural model covers only 5,069 / 30,000 catalog movies (those in MovieLens)</li>
        <li>Cold-start (new users) falls back to content/Popularity</li>
        <li>Hybrid weights (neural 50 · content 35 · IMDb 15) are provisional</li>
        <li>Ratings stored in browser localStorage only</li>
        <li>No demographic or contextual signals</li>
      </ul>

      <div className="section-title">Architecture</div>
      <ul style={{ fontSize: "0.9rem", lineHeight: 2, paddingLeft: "1.5rem", color: "var(--text-muted)" }}>
        <li>Frontend: React 18 + TypeScript + Vite</li>
        <li>Backend: FastAPI + Pydantic v2, Python 3.11</li>
        <li>Neural model: Matrix Factorization (factors=16, reg=0.1), PyTorch</li>
        <li>Content: cosine similarity over 384-dim sentence embeddings</li>
        <li>No database — catalog loaded from CSV at startup</li>
      </ul>
    </main>
  );
}
