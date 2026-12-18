"""
backend/app/main.py
====================
MovieMatch FastAPI application entry point.

Startup:
  1. Load movie catalog and embeddings (CatalogService)
  2. Wire ContentService to catalog
  3. Load neural model from declared production manifest (NeuralService)
  4. Wire HybridService to all three
  5. Mount API routers

CORS:
  Configured for local development (Vite default port 5173).
  Update CORS origins for any other frontend origin before deploying.

Usage:
  cd backend
  uvicorn app.main:app --reload --port 8000
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import health, movies, recommendations, models as models_api
from .services import catalog, content_service, neural_service, hybrid_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("moviematch")

# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MovieMatch API",
    description=(
        "Neural Hybrid Movie Recommendation System. "
        "Supports content-based, personalized neural, and hybrid recommendation modes."
    ),
    version="0.1.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# ---------------------------------------------------------------------------
# CORS — allow Vite dev server and local testing
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",    # Vite default
        "http://localhost:3000",    # CRA / other React tooling
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Accept"],
)

# ---------------------------------------------------------------------------
# Startup: load all artifacts once
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    logger.info("MovieMatch backend starting up…")

    # 1. Catalog + embeddings
    catalog.load()

    # 2. Content service
    content_service.set_catalog(catalog)

    # 3. Neural model
    neural_service.load(catalog)

    # 4. Hybrid service
    hybrid_service.set_services(catalog, content_service, neural_service)

    logger.info("All services ready.")

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(health.router,            prefix="/api")
app.include_router(movies.router,            prefix="/api")
app.include_router(recommendations.router,   prefix="/api")
app.include_router(models_api.router,        prefix="/api")


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "MovieMatch API — visit /api/docs for the interactive docs."}

