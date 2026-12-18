"""
scripts/prepare_data.py
=======================
MovieMatch -- Phase 2 Data Preparation

Produces:
  data/processed/movies_enriched.csv          -- catalog + recovered fields
  data/processed/movielens_catalog_mapping.csv -- ML<->TMDB ID table
  data/processed/data_quality_report.json     -- machine-readable counts

Usage:
  python scripts/prepare_data.py

Requires:
  data/cleaned_movies_30k.csv
  data/Archived_Data/TMDB_all_movies.csv
  data/raw/ml-latest-small/ (auto-downloaded if absent)

MovieLens citation:
  F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets.
  ACM TiiS 5(4):19. https://doi.org/10.1145/2827872

TMDB attribution: data provided by The Movie Database (themoviedb.org).
"""

import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT    = Path(__file__).resolve().parent.parent
DATA_DIR     = REPO_ROOT / "data"
CATALOG_CSV  = DATA_DIR / "cleaned_movies_30k.csv"
RAW_TMDB_CSV = DATA_DIR / "Archived_Data" / "TMDB_all_movies.csv"
ML_DIR       = DATA_DIR / "raw" / "ml-latest-small"
ML_ZIP_URL   = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ML_ZIP_PATH  = DATA_DIR / "raw" / "ml-latest-small.zip"
PROCESSED    = DATA_DIR / "processed"

OUT_ENRICHED = PROCESSED / "movies_enriched.csv"
OUT_MAPPING  = PROCESSED / "movielens_catalog_mapping.csv"
OUT_REPORT   = PROCESSED / "data_quality_report.json"


def section(title):
    print("\n" + "=" * 60)
    print("  " + title)
    print("=" * 60)


# ---------------------------------------------------------------------------
# Step 1 -- Check required inputs
# ---------------------------------------------------------------------------

def step1_check_inputs():
    section("Step 1: Checking required input files")
    missing = []
    for path, label in [(CATALOG_CSV, "Cleaned catalog"),
                        (RAW_TMDB_CSV, "Raw TMDB archive")]:
        if path.exists():
            mb = path.stat().st_size / 1_048_576
            print("  [OK]      %s  (%.1f MB)" % (label, mb))
        else:
            print("  [MISSING] %s: %s" % (label, path))
            missing.append(label)
    if missing:
        print("\n[ERROR] Missing files: %s" % missing)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Step 2 -- Verify / download MovieLens
# ---------------------------------------------------------------------------

def step2_movielens():
    section("Step 2: MovieLens ml-latest-small")
    required = ["ratings.csv", "movies.csv", "links.csv", "tags.csv"]
    if all((ML_DIR / f).exists() for f in required):
        print("  [OK] All MovieLens files present:")
        for f in required:
            print("       %-20s  %10d bytes" % (f, (ML_DIR / f).stat().st_size))
        return
    print("  Downloading ml-latest-small...")
    ML_ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(ML_ZIP_URL, ML_ZIP_PATH)
    print("  Downloaded: %s" % ML_ZIP_PATH.name)
    with zipfile.ZipFile(ML_ZIP_PATH, "r") as zf:
        zf.extractall(ML_ZIP_PATH.parent)
    print("  Extracted to: %s" % ML_DIR)


# ---------------------------------------------------------------------------
# Step 3 -- Enrich catalog from raw TMDB archive
# ---------------------------------------------------------------------------

def step3_enrich_catalog():
    section("Step 3: Enriching catalog from raw TMDB archive")

    print("  Loading cleaned catalog...", end=" ", flush=True)
    catalog = pd.read_csv(CATALOG_CSV)
    print("%d rows" % len(catalog))

    # Embedding alignment invariant: index must be 0..N-1
    assert list(catalog.index) == list(range(len(catalog))), \
        "Catalog index is not 0..N-1 -- embedding alignment unsafe!"
    print("  Index check: 0..%d  OK" % (len(catalog) - 1))

    RECOVER = ["id", "imdb_id", "poster_path", "release_date",
               "cast", "director", "runtime", "imdb_votes"]

    print("  Loading raw TMDB archive (recovery columns only)...", end=" ", flush=True)
    raw = pd.read_csv(RAW_TMDB_CSV, usecols=RECOVER, low_memory=False)
    print("%d rows" % len(raw))

    catalog["id"] = catalog["id"].astype(int)
    raw["id"] = raw["id"].astype(int)

    n_before = len(raw)
    raw = raw.drop_duplicates(subset=["id"], keep="first")
    n_dup = n_before - len(raw)
    if n_dup:
        print("  Dropped %d duplicate TMDB id rows from raw archive" % n_dup)

    # Left join: every catalog row is preserved
    enriched = catalog.merge(
        raw.rename(columns={"id": "_raw_id"}),
        left_on="id", right_on="_raw_id",
        how="left"
    ).drop(columns=["_raw_id"], errors="ignore")

    # Drop any duplicated columns from merge suffix collisions
    enriched = enriched.loc[:, ~enriched.columns.duplicated()]
    # CRITICAL: preserve 0..N-1 index for embedding alignment
    enriched = enriched.reset_index(drop=True)

    assert len(enriched) == len(catalog), \
        "Enrichment changed row count: %d -> %d" % (len(catalog), len(enriched))

    for col in ["imdb_id", "poster_path", "release_date", "cast", "director"]:
        if col in enriched.columns:
            nn = enriched[col].notna().sum()
            print("  %-20s: %d / %d non-null (%.1f%%)" % (
                col, nn, len(enriched), 100 * nn / len(enriched)))
        else:
            print("  %-20s: NOT RECOVERED" % col)

    return enriched


# ---------------------------------------------------------------------------
# Step 4 -- Build MovieLens -> catalog ID mapping
# ---------------------------------------------------------------------------

def step4_build_mapping(enriched):
    section("Step 4: Building MovieLens -> catalog ID mapping")

    ratings   = pd.read_csv(ML_DIR / "ratings.csv")
    ml_movies = pd.read_csv(ML_DIR / "movies.csv")
    links     = pd.read_csv(ML_DIR / "links.csv")

    print("  ML ratings : %7d rows" % len(ratings))
    print("  ML movies  : %7d rows" % len(ml_movies))
    print("  ML links   : %7d rows" % len(links))

    # --- Validation ---
    dup = ratings.duplicated(subset=["userId", "movieId"]).sum()
    print("  Duplicate (userId, movieId) pairs: %d" % dup)
    assert dup == 0, "Duplicate rating pairs found!"

    valid_half_stars = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}
    n_invalid = (~ratings["rating"].isin(valid_half_stars)).sum()
    print("  Ratings outside 0.5-5.0 half-star scale: %d" % n_invalid)
    assert n_invalid == 0, "Invalid ratings found!"

    null_tmdb = links["tmdbId"].isnull().sum()
    print("  Links with null tmdbId: %d" % null_tmdb)

    # --- Mapping ---
    links_valid = links.dropna(subset=["tmdbId"]).copy()
    links_valid["tmdbId"] = links_valid["tmdbId"].astype(int)

    catalog_id_set = set(enriched["id"].astype(int).tolist())
    mapping = links_valid[links_valid["tmdbId"].isin(catalog_id_set)].copy()

    # Add catalog row index (== embedding row) for each mapped movie
    id_to_row = {int(row["id"]): int(idx)
                 for idx, row in enriched[["id"]].iterrows()}
    mapping = mapping.copy()
    mapping["catalog_row_idx"] = mapping["tmdbId"].map(id_to_row)

    mapping = mapping.rename(columns={
        "movieId": "ml_movie_id",
        "imdbId":  "imdb_id_int",
        "tmdbId":  "tmdb_id",
    })

    # Deduplicate: two ML movieIds can share the same tmdbId (data quality artefact).
    # Keep the entry with more ratings to maximise training signal.
    tmdb_dup_mask = mapping["tmdb_id"].duplicated(keep=False)
    n_dup_groups = mapping.loc[tmdb_dup_mask, "tmdb_id"].nunique()
    if n_dup_groups > 0:
        print("  WARNING: %d tmdb_id(s) map to multiple ML movieIds -- deduplicating" % n_dup_groups)
        rating_counts = ratings.groupby("movieId").size().rename("n_ratings")
        mapping["n_ratings"] = mapping["ml_movie_id"].map(rating_counts).fillna(0)
        mapping = (
            mapping.sort_values("n_ratings", ascending=False)
                   .drop_duplicates(subset=["tmdb_id"], keep="first")
                   .drop(columns=["n_ratings"])
        )
        print("  Deduplicated mapping: %d rows" % len(mapping))

    mapped_ids = set(mapping["ml_movie_id"].tolist())
    r_mapped = ratings[ratings["movieId"].isin(mapped_ids)].copy()

    user_counts  = r_mapped.groupby("userId").size()
    movie_counts = r_mapped.groupby("movieId").size()
    pos = r_mapped[r_mapped["rating"] >= 4.0]

    print()
    print("  === MAPPING SUMMARY ===")
    print("  ML movies total            : %6d" % len(links))
    print("  ML movies with tmdbId      : %6d" % len(links_valid))
    print("  ML movies mapping to catalog: %6d" % len(mapping))
    print("  ML movies NOT in catalog   : %6d" % (len(links_valid) - len(mapping)))
    print("  Null tmdbId (unmatched)    : %6d" % null_tmdb)
    print()
    print("  Total ratings              : %6d" % len(ratings))
    print("  Ratings on mapped movies   : %6d" % len(r_mapped))
    drop_pct = 100 * (len(ratings) - len(r_mapped)) / len(ratings)
    print("  Dropped (unmapped)         : %6d (%.1f%%)" % (
        len(ratings) - len(r_mapped), drop_pct))
    print("  Users with >=1 mapped rating: %5d" % r_mapped["userId"].nunique())
    print("  Distinct mapped movies rated: %5d" % r_mapped["movieId"].nunique())
    print()
    print("  Per-user mapped interaction counts:")
    d = user_counts.describe()
    for s in ["min", "25%", "50%", "75%", "max", "mean"]:
        print("    %5s: %.1f" % (s, d[s]))
    print("  Users >=  5 mapped: %d" % (user_counts >= 5).sum())
    print("  Users >= 10 mapped: %d" % (user_counts >= 10).sum())
    print("  Users >= 20 mapped: %d" % (user_counts >= 20).sum())
    print()
    print("  Per-movie interaction counts:")
    md = movie_counts.describe()
    for s in ["min", "25%", "50%", "75%", "max", "mean"]:
        print("    %5s: %.1f" % (s, md[s]))
    print("  Movies >= 5  ratings: %d" % (movie_counts >= 5).sum())
    print("  Movies >= 10 ratings: %d" % (movie_counts >= 10).sum())
    print()
    print("  Ratings >= 4.0 (eval positives): %d" % len(pos))
    print("  Users with >=1 positive rating : %d" % pos["userId"].nunique())

    return mapping, r_mapped, ratings


# ---------------------------------------------------------------------------
# Step 5 -- Save outputs
# ---------------------------------------------------------------------------

def step5_save(enriched, mapping, r_mapped, ratings):
    section("Step 5: Saving processed outputs")
    PROCESSED.mkdir(parents=True, exist_ok=True)

    enriched.to_csv(OUT_ENRICHED, index=False)
    print("  Saved: %s  (%d rows)" % (OUT_ENRICHED.name, len(enriched)))

    save_cols = [c for c in ["ml_movie_id", "imdb_id_int", "tmdb_id", "catalog_row_idx"]
                 if c in mapping.columns]
    mapping[save_cols].to_csv(OUT_MAPPING, index=False)
    print("  Saved: %s  (%d rows)" % (OUT_MAPPING.name, len(mapping)))

    user_counts  = r_mapped.groupby("userId").size()
    movie_counts = r_mapped.groupby("movieId").size()
    pos = r_mapped[r_mapped["rating"] >= 4.0]

    report = {
        "catalog": {
            "rows": len(enriched),
            "unique_tmdb_ids": int(enriched["id"].nunique()),
            "title_duplicates": int(enriched["title"].duplicated().sum()),
            "genre_nulls": int(enriched["genres"].isnull().sum()),
            "imdb_id_non_null": int(enriched["imdb_id"].notna().sum())
                if "imdb_id" in enriched.columns else None,
            "poster_path_non_null": int(enriched["poster_path"].notna().sum())
                if "poster_path" in enriched.columns else None,
            "release_date_non_null": int(enriched["release_date"].notna().sum())
                if "release_date" in enriched.columns else None,
        },
        "movielens_raw": {
            "total_ratings": len(ratings),
            "total_users": int(ratings["userId"].nunique()),
            "total_movies": int(ratings["movieId"].nunique()),
            "rating_min": float(ratings["rating"].min()),
            "rating_max": float(ratings["rating"].max()),
            "rating_scale": "0.5-5.0 half-star (MovieLens native)",
            "note": "Application UI uses integer 1-5 separately.",
        },
        "mapping": {
            "mapped_movies": len(mapping),
            "ratings_on_mapped": len(r_mapped),
            "ratings_dropped": len(ratings) - len(r_mapped),
            "dropped_pct": round(100 * (len(ratings) - len(r_mapped)) / len(ratings), 2),
            "users_with_mapped_ratings": int(r_mapped["userId"].nunique()),
            "users_ge5": int((user_counts >= 5).sum()),
            "users_ge10": int((user_counts >= 10).sum()),
            "users_ge20": int((user_counts >= 20).sum()),
            "movies_ge5_ratings": int((movie_counts >= 5).sum()),
            "movies_ge10_ratings": int((movie_counts >= 10).sum()),
            "positive_ratings_ge4": int(len(pos)),
            "users_with_positive_ratings": int(pos["userId"].nunique()),
            "positive_threshold": 4.0,
        },
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("  Saved: %s" % OUT_REPORT.name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("MovieMatch -- Data Preparation Script")
    print("=" * 60)
    step1_check_inputs()
    step2_movielens()
    enriched = step3_enrich_catalog()
    mapping, r_mapped, ratings = step4_build_mapping(enriched)
    step5_save(enriched, mapping, r_mapped, ratings)

    section("Done")
    print("  Outputs written to: data/processed/")
    print()
    print("  IMPORTANT:")
    print("  1. Do NOT commit data/processed/ or data/raw/ CSVs to Git.")
    print("  2. movies_enriched.csv rows are in the same order as the")
    print("     original catalog -- do not re-sort without regenerating embeddings.")
    print("  3. MovieLens ratings are 0.5-5.0. Preserve half-star precision")
    print("     in training. The app UI accepts integer 1-5 separately.")
    print()


if __name__ == "__main__":
    main()
