"""Sentence embeddings. Real: Sentence-BERT.  Fallback: hashed word/char n-grams (offline, no download)."""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

from . import config

log = logging.getLogger("memorymesh.embed")


class HashingEmbedder:
    """Offline stand-in for Sentence-BERT.  It captures *lexical* overlap only, so paraphrases
    with different words score lower than they would with a real model."""
    name = "hashing-fallback"
    dim = 512

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            words = re.findall(r"[a-z0-9.]+", t.lower())
            feats = list(words) + [a + "_" + b for a, b in zip(words, words[1:])]
            for w in words:
                padded = f"#{w}#"
                feats += [padded[j:j + 3] for j in range(max(1, len(padded) - 2))]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class SBertEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = f"sbert:{model_name}"

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


_cached = None


def get_embedder(force: str | None = None):
    global _cached
    mode = (force or config.BACKEND)
    if _cached is not None and force is None:
        return _cached
    emb = None
    if mode in ("auto", "real"):
        try:
            emb = SBertEmbedder(config.EMBED_MODEL)
        except Exception as e:                               # noqa: BLE001
            if mode == "real":
                raise
            log.warning("Sentence-BERT unavailable (%s); using offline hashing fallback.", e)
    if emb is None:
        emb = HashingEmbedder()
    if force is None:
        _cached = emb
    return emb


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rows are already L2-normalised, so cosine similarity is a dot product."""
    return a @ b.T
