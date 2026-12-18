"""
conftest.py (project root)
===========================
Root-level pytest configuration for MovieMatch.
Applies to all test suites (tests/, backend/tests/).

Sets HuggingFace offline mode so tests never hang waiting for network
in sandboxed/CI environments.
"""

import os
import sys
import types

import numpy as np

# Force offline mode before any HF library initialises
os.environ.setdefault("HF_HUB_OFFLINE",       "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE",  "1")
os.environ.setdefault("HF_DATASETS_OFFLINE",   "1")

# Stub sentence_transformers if not already in sys.modules
if "sentence_transformers" not in sys.modules:
    _st = types.ModuleType("sentence_transformers")

    class _FakeST:
        def __init__(self, *a, **kw): pass
        def encode(self, text, normalize_embeddings=False, **kw):
            if isinstance(text, (list, tuple)):
                n = len(text)
                v = np.ones((n, 384), dtype=np.float32)
                if normalize_embeddings:
                    v /= (384 ** 0.5)
                return v
            else:
                v = np.ones(384, dtype=np.float32)
                if normalize_embeddings:
                    v /= float(np.linalg.norm(v))
                return v

    _st.SentenceTransformer = _FakeST
    sys.modules["sentence_transformers"] = _st
