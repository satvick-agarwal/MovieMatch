"""
backend/app/services/neural.py
===============================
Neural model inference service for MovieMatch.

Loads MF and NeuMF checkpoints saved by scripts/run_experiment.py.
Supports:
  - Historical-user scoring (user is in training set)
  - New-user adaptation (temporary embedding adaptation from support ratings)
  - Content-based fallback when no neural coverage

Production artifact loading follows §9.F of PROJECT_SPEC.md:
  artifacts are loaded explicitly from a declared production bundle,
  NOT by scanning for the newest .pt file.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)

REPO_ROOT    = Path(__file__).resolve().parent.parent.parent.parent  # backend/app/services/ → MovieMatch/
ART_DIR      = REPO_ROOT / "artifacts" / "dev"
PROD_MANIFEST = ART_DIR / "production_manifest.json"


# ============================================================================
# Model definitions — must match scripts/run_experiment.py exactly
# ============================================================================

class MFModel(nn.Module):
    """MF model — attribute names MUST match scripts/run_experiment.py (u_emb/v_emb)."""
    def __init__(self, n_users: int, n_items: int, n_factors: int = 32) -> None:
        super().__init__()
        self.u_emb   = nn.Embedding(n_users, n_factors)
        self.v_emb   = nn.Embedding(n_items,  n_factors)
        self.u_bias  = nn.Embedding(n_users, 1)
        self.v_bias  = nn.Embedding(n_items,  1)
        nn.init.normal_(self.u_emb.weight,  std=0.01)
        nn.init.normal_(self.v_emb.weight,  std=0.01)
        nn.init.zeros_(self.u_bias.weight)
        nn.init.zeros_(self.v_bias.weight)

    def forward(self, u_ids: torch.Tensor, v_ids: torch.Tensor) -> torch.Tensor:
        u  = self.u_emb(u_ids)
        v  = self.v_emb(v_ids)
        ub = self.u_bias(u_ids).squeeze(1)
        vb = self.v_bias(v_ids).squeeze(1)
        return (u * v).sum(1) + ub + vb

    def reg_loss(self, u_ids: torch.Tensor, v_ids: torch.Tensor) -> torch.Tensor:
        return (self.u_emb(u_ids).pow(2).mean()
                + self.v_emb(v_ids).pow(2).mean()
                + self.u_bias(u_ids).pow(2).mean()
                + self.v_bias(v_ids).pow(2).mean())


class NeuMF(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embed_dim: int = 32,
        mlp_dims: tuple = (64, 32, 16),
    ) -> None:
        super().__init__()
        self.gmf_u = nn.Embedding(n_users, embed_dim)
        self.gmf_v = nn.Embedding(n_items, embed_dim)
        self.mlp_u = nn.Embedding(n_users, embed_dim)
        self.mlp_v = nn.Embedding(n_items, embed_dim)

        layers: list[nn.Module] = []
        in_d = embed_dim * 2
        for out_d in mlp_dims:
            layers += [nn.Linear(in_d, out_d), nn.ReLU(), nn.Dropout(0.1)]
            in_d = out_d
        self.mlp_layers = nn.Sequential(*layers)
        self.out = nn.Linear(embed_dim + mlp_dims[-1], 1)

        for emb in [self.gmf_u, self.gmf_v, self.mlp_u, self.mlp_v]:
            nn.init.normal_(emb.weight, std=0.01)

    def forward(self, u_ids: torch.Tensor, v_ids: torch.Tensor) -> torch.Tensor:
        gmf_out = self.gmf_u(u_ids) * self.gmf_v(v_ids)
        mlp_in  = torch.cat([self.mlp_u(u_ids), self.mlp_v(v_ids)], dim=1)
        mlp_out = self.mlp_layers(mlp_in)
        combined = torch.cat([gmf_out, mlp_out], dim=1)
        return self.out(combined).squeeze(1)

    def reg_loss(self, u_ids: torch.Tensor, v_ids: torch.Tensor) -> torch.Tensor:
        return (self.gmf_u(u_ids).pow(2).mean() + self.gmf_v(v_ids).pow(2).mean()
                + self.mlp_u(u_ids).pow(2).mean() + self.mlp_v(v_ids).pow(2).mean())


# ============================================================================
# Inference service
# ============================================================================

class NeuralService:
    """
    Wraps the trained recommendation models for application inference.

    Loading strategy (§9.F):
      1. Read artifacts/dev/production_manifest.json to find the declared
         production checkpoint paths and config.
      2. Load those checkpoints. Never auto-discover by recency.
      3. Validate mapping compatibility before serving.
    """

    def __init__(self) -> None:
        self._loaded = False
        self._model: Optional[nn.Module] = None
        self._model_type: str = "none"       # "mf" | "ncf" | "none"
        self._n_factors: int = 32
        self._mlp_dims: tuple = (64, 32, 16)

        # Identifier maps (ml_movie_id ↔ embedding row)
        self._ml_to_row: dict[int, int] = {}
        self._ml_to_tmdb: dict[int, int] = {}
        self._tmdb_to_ml: dict[int, int] = {}

        # Integer encoder maps (consistent with training)
        self._item_to_enc: dict[int, int] = {}   # ml_movie_id → int
        self._enc_to_item: dict[int, int] = {}

        self._catalog_embeddings: Optional[np.ndarray] = None
        self._model_version: str = "none"
        self._coverage_note: str = "No model loaded."

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def load(self, catalog) -> None:
        """
        Load production model from declared manifest.
        Populates catalog cross-references from the catalog service.
        """
        self._ml_to_row  = catalog._ml_to_row
        self._ml_to_tmdb = catalog._ml_to_tmdb
        self._tmdb_to_ml = catalog._tmdb_to_ml
        self._catalog_embeddings = catalog.embeddings

        if not PROD_MANIFEST.exists():
            logger.warning(
                "Production manifest not found at %s. "
                "Neural personalization will be unavailable. "
                "Run scripts/run_experiment.py to train models, then run "
                "scripts/promote_production.py to publish the manifest.",
                PROD_MANIFEST,
            )
            self._coverage_note = (
                "Model not yet trained. Run scripts/run_experiment.py, "
                "then scripts/promote_production.py."
            )
            return

        with open(PROD_MANIFEST) as f:
            manifest = json.load(f)

        model_type    = manifest["model_type"]          # "mf" or "ncf"
        checkpoint    = Path(manifest["checkpoint"])
        item_map_path = Path(manifest["item_map"])
        config        = manifest.get("config", {})

        if not checkpoint.exists():
            logger.error("Declared checkpoint not found: %s", checkpoint)
            self._coverage_note = f"Checkpoint missing: {checkpoint}"
            return

        if not item_map_path.exists():
            logger.error("Item map not found: %s", item_map_path)
            self._coverage_note = f"Item map missing: {item_map_path}"
            return

        with open(item_map_path) as f:
            item_map_data = json.load(f)

        # Build encoder dicts
        self._item_to_enc = {int(k): int(v) for k, v in item_map_data["item_to_enc"].items()}
        self._enc_to_item = {int(v): int(k) for k, v in item_map_data["item_to_enc"].items()}

        self._model_type = model_type

        # Load checkpoint first to read exact dimensions from saved weights
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)

        if model_type == "mf":
            # Read exact shapes from checkpoint — never guess from manifest
            n_users   = state["u_emb.weight"].shape[0]
            n_items   = state["v_emb.weight"].shape[0]
            n_factors = state["u_emb.weight"].shape[1]
            self._n_factors = n_factors
            self._model = MFModel(n_users, n_items, n_factors)
        elif model_type == "ncf":
            n_users   = state["gmf_u.weight"].shape[0]
            n_items   = state["gmf_v.weight"].shape[0]
            n_factors = state["gmf_u.weight"].shape[1]
            # Infer MLP dims from layer output shapes (mlp_layers.0, 3, 6, ... are Linear layers)
            mlp_dims: list[int] = [
                v.shape[0]
                for k, v in sorted(state.items())
                if k.startswith("mlp_layers.") and k.endswith(".weight")
            ]
            self._n_factors = n_factors
            self._mlp_dims  = tuple(mlp_dims) if mlp_dims else (64, 32, 16)
            self._model = NeuMF(n_users, n_items, n_factors, self._mlp_dims)
        else:
            logger.error("Unknown model_type '%s' in manifest", model_type)
            return

        logger.info(
            "Building %s: n_users=%d, n_items=%d, n_factors=%d",
            model_type.upper(),
            self._model.u_emb.weight.shape[0] if model_type == "mf" else self._model.gmf_u.weight.shape[0],
            len(self._item_to_enc),
            self._n_factors,
        )
        self._model.load_state_dict(state, strict=True)
        self._model.eval()

        self._model_version = manifest.get("version", "unknown")
        n_ml_covered = len(self._item_to_enc)
        self._coverage_note = (
            f"Model: {model_type.upper()} v{self._model_version}. "
            f"Neural coverage: {n_ml_covered} MovieLens items "
            f"(≈{len(self._ml_to_tmdb)} catalog-mapped)."
        )
        self._loaded = True
        logger.info("Neural model loaded. %s", self._coverage_note)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def coverage_note(self) -> str:
        return self._coverage_note

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _score_items_with_user_vec(
        self,
        user_vec: torch.Tensor,          # shape (1, n_factors)
        ml_item_ids: list[int],
    ) -> np.ndarray:
        """Score items using a pre-built user embedding vector (MF-style dot product)."""
        item_encs = torch.LongTensor(
            [self._item_to_enc.get(i, 0) for i in ml_item_ids]
        )
        with torch.no_grad():
            if self._model_type == "mf":
                v = self._model.v_emb(item_encs)
                scores = (v * user_vec).sum(1).numpy()
            else:
                # For NCF we use GMF path
                v = self._model.gmf_v(item_encs)
                scores = (v * user_vec).sum(1).numpy()
        return scores

    # ------------------------------------------------------------------
    # New-user personalization via embedding adaptation
    # ------------------------------------------------------------------

    def adapt_new_user(
        self,
        support_ratings: list[dict],      # [{"tmdb_id": int, "rating": int}]
        n_adapt_steps: int = 50,
        lr: float = 0.01,
        reg: float = 0.01,
    ) -> Optional[torch.Tensor]:
        """
        Temporarily adapt a new user embedding using support ratings.

        Uses coordinate descent on a randomly initialised user vector:
        minimise MSE between predicted score and normalised rating,
        with L2 regularisation. Item embeddings are frozen.

        Returns the adapted user vector tensor (shape: 1 × n_factors),
        or None if no supported items could be identified.
        """
        if not self._loaded or self._model is None:
            return None

        # Map support ratings to ml item encodings
        pairs: list[tuple[int, float]] = []  # (item_enc, normalised_rating)
        for r in support_ratings:
            ml_id = self._tmdb_to_ml.get(r["tmdb_id"])
            if ml_id is None:
                continue
            enc = self._item_to_enc.get(ml_id)
            if enc is None:
                continue
            # Normalise rating to [0,1] (1→0, 5→1)
            norm_rating = (r["rating"] - 1.0) / 4.0
            pairs.append((enc, norm_rating))

        if not pairs:
            return None

        item_encs  = torch.LongTensor([p[0] for p in pairs])
        targets    = torch.FloatTensor([p[1] for p in pairs])

        # Initialise user vector from mean of item embeddings (warm start)
        with torch.no_grad():
            if self._model_type == "mf":
                item_vecs = self._model.v_emb(item_encs)
            else:
                item_vecs = self._model.gmf_v(item_encs)
            u_vec = item_vecs.mean(0, keepdim=True).clone()

        u_vec = nn.Parameter(u_vec)
        opt   = optim.Adam([u_vec], lr=lr)

        self._model.eval()
        for _ in range(n_adapt_steps):
            opt.zero_grad()
            with torch.no_grad():
                if self._model_type == "mf":
                    v = self._model.v_emb(item_encs)
                else:
                    v = self._model.gmf_v(item_encs)
            scores = (v * u_vec).sum(1)
            loss   = nn.functional.mse_loss(torch.sigmoid(scores), targets)
            loss   = loss + reg * u_vec.pow(2).mean()
            loss.backward()
            opt.step()

        return u_vec.detach()

    # ------------------------------------------------------------------
    # Public scoring API
    # ------------------------------------------------------------------

    def score_for_new_user(
        self,
        support_ratings: list[dict],
        candidate_tmdb_ids: list[int],
    ) -> tuple[np.ndarray, str]:
        """
        Score candidates for a new user via embedding adaptation.

        Returns (scores array, method_used).
        method_used is "neural" or "content_fallback".
        """
        if not self._loaded:
            return np.zeros(len(candidate_tmdb_ids)), "unavailable"

        u_vec = self.adapt_new_user(support_ratings)
        if u_vec is None:
            # No neural coverage — caller should use content fallback
            return np.zeros(len(candidate_tmdb_ids)), "content_fallback"

        # Map tmdb → ml_id → item_enc
        ml_ids = []
        valid_indices: list[int] = []
        for i, tid in enumerate(candidate_tmdb_ids):
            ml_id = self._tmdb_to_ml.get(tid)
            if ml_id is not None and ml_id in self._item_to_enc:
                ml_ids.append(ml_id)
                valid_indices.append(i)

        scores = np.zeros(len(candidate_tmdb_ids), dtype=np.float32)
        if valid_indices:
            partial = self._score_items_with_user_vec(u_vec, ml_ids)
            for idx, val in zip(valid_indices, partial):
                scores[idx] = val

        return scores, "neural"

    def neural_coverage_for(self, tmdb_ids: list[int]) -> tuple[list[int], list[int]]:
        """Return (covered_tmdb_ids, uncovered_tmdb_ids)."""
        covered, uncovered = [], []
        for tid in tmdb_ids:
            ml_id = self._tmdb_to_ml.get(tid)
            if ml_id is not None and ml_id in self._item_to_enc:
                covered.append(tid)
            else:
                uncovered.append(tid)
        return covered, uncovered


# Module-level singleton
neural_service = NeuralService()

