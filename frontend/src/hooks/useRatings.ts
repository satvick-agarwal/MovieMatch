// ============================================================
// useRatings — persist user movie ratings in localStorage
// ============================================================

import { useState, useCallback } from "react";
import type { RatedMovie } from "../types";

const STORAGE_KEY = "moviematch_ratings";

function loadRatings(): Map<number, number> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return new Map();
    const arr: RatedMovie[] = JSON.parse(raw);
    return new Map(arr.map((r) => [r.tmdb_id, r.rating]));
  } catch {
    return new Map();
  }
}

function saveRatings(map: Map<number, number>): void {
  const arr: RatedMovie[] = Array.from(map.entries()).map(([tmdb_id, rating]) => ({
    tmdb_id,
    rating,
  }));
  localStorage.setItem(STORAGE_KEY, JSON.stringify(arr));
}

export function useRatings() {
  const [ratingsMap, setRatingsMap] = useState<Map<number, number>>(loadRatings);

  const rate = useCallback((tmdbId: number, rating: number) => {
    setRatingsMap((prev) => {
      const next = new Map(prev);
      if (rating === 0) {
        next.delete(tmdbId);
      } else {
        next.set(tmdbId, Math.max(1, Math.min(5, Math.round(rating))));
      }
      saveRatings(next);
      return next;
    });
  }, []);

  const clearRating = useCallback((tmdbId: number) => {
    setRatingsMap((prev) => {
      const next = new Map(prev);
      next.delete(tmdbId);
      saveRatings(next);
      return next;
    });
  }, []);

  const clearAll = useCallback(() => {
    localStorage.removeItem(STORAGE_KEY);
    setRatingsMap(new Map());
  }, []);

  // Convert to the array shape the API expects
  const ratingsArray: RatedMovie[] = Array.from(ratingsMap.entries()).map(
    ([tmdb_id, rating]) => ({ tmdb_id, rating })
  );

  return { ratingsMap, ratingsArray, rate, clearRating, clearAll };
}
