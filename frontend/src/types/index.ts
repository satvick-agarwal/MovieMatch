// ============================================================
// MovieMatch — TypeScript types EXACTLY matching backend Pydantic schemas
// Source of truth: backend/app/schemas/ and backend/app/api/
// ============================================================

// ---- Backend: MovieSummary (movies.py) ----------------------
// genres: comma-separated string (not array)
// poster_path: relative path string (not full URL)
// release_date: "YYYY-MM-DD" string
export interface MovieSummary {
  tmdb_id: number;
  title: string;
  genres: string | null;        // e.g. "Action, Drama"
  imdb_rating: number | null;
  poster_path: string | null;   // e.g. "/abc123.jpg"
  release_date: string | null;  // e.g. "2001-07-25"
  overview: string | null;
}

export interface MovieDetail extends MovieSummary {
  original_language: string | null;
  popularity: number | null;
  vote_count: number | null;
  catalog_row_idx: number | null;
  ml_movie_id: number | null;
}

// ---- Backend: RatedMovie ------------------------------------
export interface RatedMovie {
  tmdb_id: number;
  rating: number; // 1–5 integer
}

// ---- Backend: RecommendedMovie (extends MovieSummary) -------
export interface RecommendedMovie extends MovieSummary {
  score: number | null;
  score_components: Record<string, number> | null;
  recommendation_type: string; // "content" | "neural" | "hybrid" | "fallback"
}

// ---- Backend: RecommendationResponse ------------------------
export interface RecommendationResponse {
  recommendations: RecommendedMovie[];
  mode: string;               // "by-movie" | "by-mood" | etc.
  model_version: string | null;
  coverage_note: string | null;
  excluded_count: number;
  warning: string | null;
}

// ---- Request bodies (must match backend field names exactly) -
export interface ByMovieRequest {
  tmdb_id: number;
  top_n: number;              // backend uses top_n, NOT n
  user_ratings: RatedMovie[];
}

export interface ByMoodRequest {
  mood_text: string;
  top_n: number;
  user_ratings: RatedMovie[];
}

export interface ByMovieAndMoodRequest {
  tmdb_id: number;
  mood_text: string;
  top_n: number;
  user_ratings: RatedMovie[];
}

export interface PersonalizedRequest {
  user_ratings: RatedMovie[];
  top_n: number;
}

export interface HybridRequest {
  user_ratings: RatedMovie[];
  tmdb_id: number | null;     // backend field is tmdb_id (optional reference)
  mood_text: string | null;
  top_n: number;
}

// ---- Backend: HealthResponse --------------------------------
export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
  coverage_note: string;
}

// ---- Backend: MetricsResponse (models.py) -------------------
export interface SplitMetrics {
  "HR@5": number;
  "HR@10": number;
  "NDCG@5": number;
  "NDCG@10": number;
}

export interface ModelResult {
  split_a: SplitMetrics;
  split_b_test?: SplitMetrics;
  config?: Record<string, unknown>;
}

export interface MetricsResponse {
  available: boolean;
  model_version: string | null;
  experiment_note: string | null;
  results: {
    seed: number;
    positive_threshold: number;
    models: Record<string, ModelResult>;
  } | null;
}

// ---- UI helpers (not from backend) --------------------------
// Parse "YYYY-MM-DD" → year number
export function releaseYear(movie: MovieSummary): number | null {
  if (!movie.release_date) return null;
  const y = parseInt(movie.release_date.slice(0, 4), 10);
  return isNaN(y) ? null : y;
}

// Parse genres string → array
export function genreList(movie: MovieSummary): string[] {
  if (!movie.genres) return [];
  return movie.genres.split(",").map((g) => g.trim()).filter(Boolean);
}

// Build TMDB poster URL
const TMDB_IMG = "https://image.tmdb.org/t/p/w300";
export function posterUrl(movie: MovieSummary): string | null {
  if (!movie.poster_path) return null;
  if (movie.poster_path.startsWith("http")) return movie.poster_path;
  return `${TMDB_IMG}${movie.poster_path}`;
}
