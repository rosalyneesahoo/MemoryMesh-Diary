"""Phase 3 / Experiment 4 - is there graph signal?  (GNN / GAT premise test)

(1) provenance_sizes(): how big are the MEMORY graphs the system really builds?
(2) story graph: stories linked by shared named entities and by semantic nearest neighbours.
    - edge homophily: do linked stories tend to have the same correct action?  (needs to beat chance)
    - SGC:  X' = A_hat^K X   (A_hat = D^-1/2 (A+I) D^-1/2)  - a GCN with the non-linearities removed (Wu et al. 2019)
    - fixed-attention propagation: neighbour weights = softmax(cosine similarity / T) - GAT-style but NOT trained.
Propagation uses neighbours' FEATURES only, never their labels.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from app.embed import get_embedder
from app.features import _proper
from research.common import CLASSES


def story_text(r):
    return " ".join(r["old"]) + " " + r["claim"]


def entity_edges(rows, min_df=2, max_df=12):
    sets = [{w for w in _proper(story_text(r))} for r in rows]
    df = Counter(w for s in sets for w in s)
    keep = {w for w, c in df.items() if min_df <= c <= max_df}
    inv = defaultdict(list)
    for i, s in enumerate(sets):
        for w in s & keep:
            inv[w].append(i)
    E = defaultdict(float)
    for w, ids in inv.items():
        for a in ids:
            for b in ids:
                if a < b:
                    E[(a, b)] += 1.0
    return E


def knn_edges(rows, k=5, embedder=None, groups=None):
    emb = (embedder or get_embedder()).encode([re.sub(r"\([^)]*\)", " ", story_text(r)) for r in rows])
    S = emb @ emb.T
    np.fill_diagonal(S, -1)
    E = {}
    for i in range(len(rows)):
        order = [j for j in np.argsort(-S[i]) if groups is None or groups[j] != groups[i]][:k]
        for j in order:
            a, b = min(i, j), max(i, j)
            E[(a, b)] = max(E.get((a, b), 0.0), float(S[i, j]))
    return E, emb


def adjacency(n, edges: dict, drop_same_group: np.ndarray | None = None) -> np.ndarray:
    A = np.zeros((n, n))
    for (a, b), w in edges.items():
        if drop_same_group is not None and drop_same_group[a] == drop_same_group[b]:
            continue
        A[a, b] = A[b, a] = w
    return A


def sgc_operator(A: np.ndarray) -> np.ndarray:
    A1 = A + np.eye(len(A))
    d = A1.sum(1)
    return A1 / np.sqrt(np.outer(d, d))


def attention_operator(A: np.ndarray, emb: np.ndarray, temp: float = 0.2) -> np.ndarray:
    """Row-stochastic weights over (neighbours + self): softmax of cosine similarity - a FIXED, untrained attention."""
    n = len(A)
    M = (A > 0) | np.eye(n, dtype=bool)
    S = np.where(M, emb @ emb.T / temp, -np.inf)
    S -= S.max(1, keepdims=True)
    W = np.exp(S)
    return W / W.sum(1, keepdims=True)


def propagate(op: np.ndarray, X: np.ndarray, k: int = 2) -> np.ndarray:
    out = X
    for _ in range(k):
        out = op @ out
    return out


def edge_homophily(edges: dict, y: np.ndarray, valid: np.ndarray, groups: np.ndarray, exclude_same_group=True):
    """(observed share of edges joining same-action stories, share expected by chance, n edges)."""
    same = tot = 0
    for (a, b) in edges:
        if not (valid[a] and valid[b]):
            continue
        if exclude_same_group and groups[a] == groups[b]:
            continue
        tot += 1; same += y[a] == y[b]
    p = np.bincount(y[valid], minlength=len(CLASSES)) / valid.sum()
    return (same / tot if tot else float("nan")), float((p ** 2).sum()), tot


def provenance_sizes():
    """Sizes of the real memory graphs produced by the 107 benchmark sessions (57 server cases + 50 Kid stories)."""
    import os
    os.environ.setdefault("MEMORYMESH_BACKEND", "fallback")
    from app.pipeline import MemoryMesh
    from eval.kid_adapter import run_story
    from eval.run_eval import load_cases
    from ml.common import load_stories
    stats = []
    for r in load_cases(split="all"):
        m = MemoryMesh(":memory:", today=max(r["new_date"], r["old_date"]))
        for s in filter(None, (x.strip() for x in r["old_memory"].split("||"))):
            m.ingest(s, r["old_source"], recorded_at=r["old_date"])
        m.ingest(r["new_claim"], r["new_source"], recorded_at=r["new_date"])
        stats.append(m.graph().stats())
    for s in (x for x in load_stories() if x["doc"] == "kid"):
        box = {}
        run_story(s, lambda t: box.setdefault("m", MemoryMesh(":memory:", today=t)))
        stats.append(box["m"].graph().stats())
    return {"sessions": len(stats), "memories_total": sum(s["memories"] for s in stats),
            "edges_total": sum(s["edges"] for s in stats),
            "largest_component_anywhere": max(s["largest_component"] for s in stats),
            "longest_history_chain_anywhere": max(s["max_history_chain"] for s in stats),
            "mean_memories_per_session": float(np.mean([s["memories"] for s in stats])),
            "sessions_with_any_edge": sum(1 for s in stats if s["edges"] > 0)}
