// ============================================================
// MovieMatch API service layer — matches backend schemas exactly
// ============================================================

import type {
  MovieSummary,
  MovieDetail,
  RatedMovie,
  RecommendationResponse,
  ByMovieRequest,
  ByMoodRequest,
  ByMovieAndMoodRequest,
  PersonalizedRequest,
  HybridRequest,
  HealthResponse,
  MetricsResponse,
} from "../types";

const BASE_URL = "http://localhost:8000/api";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${BASE_URL}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "Unknown error");
    throw new ApiError(res.status, `${res.status} ${res.statusText}: ${text}`);
  }
  return res.json() as Promise<T>;
}

// ---- Health ----
export async function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

// ---- Movies ----
export async function searchMovies(q: string, limit = 20): Promise<MovieSummary[]> {
  const params = new URLSearchParams({ q, limit: String(limit) });
  return request<MovieSummary[]>(`/movies/search?${params}`);
}

export async function getMovie(tmdbId: number): Promise<MovieDetail> {
  return request<MovieDetail>(`/movies/${tmdbId}`);
}

// ---- Recommendations ----
// NOTE: backend field is "top_n", not "n"

export async function getByMovie(
  tmdbId: number,
  userRatings: RatedMovie[],
  topN = 10
): Promise<RecommendationResponse> {
  const body: ByMovieRequest = { tmdb_id: tmdbId, top_n: topN, user_ratings: userRatings };
  return request<RecommendationResponse>("/recommendations/by-movie", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getByMood(
  moodText: string,
  userRatings: RatedMovie[],
  topN = 10
): Promise<RecommendationResponse> {
  const body: ByMoodRequest = { mood_text: moodText, top_n: topN, user_ratings: userRatings };
  return request<RecommendationResponse>("/recommendations/by-mood", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getByMovieAndMood(
  tmdbId: number,
  moodText: string,
  userRatings: RatedMovie[],
  topN = 10
): Promise<RecommendationResponse> {
  const body: ByMovieAndMoodRequest = {
    tmdb_id: tmdbId,
    mood_text: moodText,
    top_n: topN,
    user_ratings: userRatings,
  };
  return request<RecommendationResponse>("/recommendations/by-movie-and-mood", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getPersonalized(
  userRatings: RatedMovie[],
  topN = 10
): Promise<RecommendationResponse> {
  const body: PersonalizedRequest = { user_ratings: userRatings, top_n: topN };
  return request<RecommendationResponse>("/recommendations/personalized", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export async function getHybrid(
  userRatings: RatedMovie[],
  referenceId: number | null = null,
  moodText: string | null = null,
  topN = 10
): Promise<RecommendationResponse> {
  const body: HybridRequest = {
    user_ratings: userRatings,
    tmdb_id: referenceId,   // backend field name is tmdb_id
    mood_text: moodText,
    top_n: topN,
  };
  return request<RecommendationResponse>("/recommendations/hybrid", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

// ---- Model metrics ----
export async function getModelMetrics(): Promise<MetricsResponse> {
  return request<MetricsResponse>("/models/metrics");
}
