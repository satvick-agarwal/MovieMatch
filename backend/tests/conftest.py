"""
backend/tests/conftest.py
==========================
Test configuration for MovieMatch backend tests.

Sets offline mode for all HuggingFace/transformers libraries BEFORE any
backend module is imported. This prevents network hangs in sandboxed/CI
environments where outbound HTTP is blocked.

Also installs a sys.modules stub for sentence_transformers so that tests
never attempt to load model weights or contact any registry.
"""

import os
import sys
import types
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# 1. Force HuggingFace offline mode (must happen before any HF import)
# ---------------------------------------------------------------------------
os.environ["HF_HUB_OFFLINE"]        = "1"
os.environ["TRANSFORMERS_OFFLINE"]  = "1"
os.environ["HF_DATASETS_OFFLINE"]   = "1"

# ---------------------------------------------------------------------------
# 2. Stub sentence_transformers in sys.modules before it can be imported
#    so no network calls, no model weights, no ONNX sessions.
# ---------------------------------------------------------------------------

import numpy as np

_fake_st_mod = types.ModuleType("sentence_transformers")

class _FakeSentenceTransformer:
    def __init__(self, *args, **kwargs):
        pass
    def encode(self, text, normalize_embeddings=False, **kwargs):
        vec = np.ones(384, dtype=np.float32)
        if normalize_embeddings:
            vec /= np.linalg.norm(vec)
        return vec

_fake_st_mod.SentenceTransformer = _FakeSentenceTransformer
sys.modules["sentence_transformers"] = _fake_st_mod
