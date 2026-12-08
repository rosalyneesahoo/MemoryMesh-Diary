"""Phase 2, Step 12.4: better search = BM25 (keywords) + vectors (meaning) fused with RRF, then re-ranked.

BM25 is implemented here (no extra dependency).  The reranker is a Cross-Encoder when `sentence-transformers`
can load one (real); otherwise a lexical stand-in (proper-noun + IDF overlap) - a heuristic, not a cross-encoder.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_STOP = set("the a an of in on at to is are was were has have had be been by for and or with from that this it its as".split())


def tokenize(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.\-']*", s.lower().replace("’", "'")) if w not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tok = [tokenize(d) for d in docs]
        self.avg = sum(map(len, self.tok)) / max(1, len(self.tok))
        df = Counter(w for t in self.tok for w in set(t))
        n = len(self.tok)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.tok]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tok))
        for i, (tf, t) in enumerate(zip(self.tf, self.tok)):
            norm = self.k1 * (1 - self.b + self.b * len(t) / max(1e-9, self.avg))
            out[i] = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal-rank fusion: robust way to merge lists whose scores are not comparable."""
    fused: dict[int, float] = {}
    for r in rankings:
        for rank, i in enumerate(r):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank + 1)
    return fused


class LexicalReranker:
    name = "lexical-rerank-fallback"

    def __init__(self, bm25: BM25):
        self.idf = bm25.idf

    def score(self, query: str, doc: str) -> float:
        q, d = set(tokenize(query)), set(tokenize(doc))
        qn = {w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", query)}
        dn = {w.lower() for w in re.findall(r"\b[A-Z][a-z]{2,}\b", doc)}
        idf = sum(self.idf.get(w, 1.0) for w in q & d) / max(1e-9, sum(self.idf.get(w, 1.0) for w in q))
        return 2.0 * (len(qn & dn) / max(1, len(qn))) + idf


class CrossEncoderReranker:
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.m, self.name = CrossEncoder(model), f"cross-encoder:{model}"

    def score_many(self, query, docs):
        return self.m.predict([(query, d) for d in docs])


def get_reranker(bm25: BM25, backend: str = "auto"):
    if backend in ("auto", "real"):
        try:
            return CrossEncoderReranker()
        except Exception:                                   # noqa: BLE001
            if backend == "real":
                raise
    return LexicalReranker(bm25)


class HybridIndex:
    def __init__(self, texts: list[str], embedder, reranker=None, backend: str = "fallback"):
        self.texts, self.embedder = texts, embedder
        self.bm25 = BM25(texts)
        self.vecs = embedder.encode(texts) if texts else np.zeros((0, 1))
        self.reranker = reranker or get_reranker(self.bm25, backend)

    def _vector_rank(self, q):
        return list(np.argsort(-(self.vecs @ self.embedder.encode([q])[0])))

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank", pool: int = 20) -> list[tuple[int, float]]:
        if not self.texts:
            return []
        if mode == "vector":
            r = self._vector_rank(query)
            return [(int(i), 0.0) for i in r[:k]]
        if mode == "bm25":
            s = self.bm25.scores(query)
            return [(int(i), float(s[i])) for i in np.argsort(-s)[:k]]
        bm = list(np.argsort(-self.bm25.scores(query)))
        fused = rrf([bm[:pool], self._vector_rank(query)[:pool]])
        order = sorted(fused, key=lambda i: -fused[i])
        if mode == "hybrid":
            return [(int(i), fused[i]) for i in order[:k]]
        cand = order[:pool]
        if hasattr(self.reranker, "score_many"):
            rs = list(self.reranker.score_many(query, [self.texts[i] for i in cand]))
        else:
            rs = [self.reranker.score(query, self.texts[i]) for i in cand]
        # blend rerank with fusion so a weak reranker cannot throw away good first-stage evidence
        mx = max(fused.values())
        rs_n = np.array(rs) / (max(1e-9, max(rs)))
        blended = [(i, 0.5 * rs_n[j] + 0.5 * fused[i] / mx) for j, i in enumerate(cand)]
        return [(int(i), float(s)) for i, s in sorted(blended, key=lambda x: -x[1])[:k]]
