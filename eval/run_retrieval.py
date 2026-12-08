"""Does hybrid search beat vector-only search?  Corpus = every existing memory in the 400 stories (deduplicated);
query = the story's new claim; relevant = the memories that belong to that story.

    python -m eval.run_retrieval
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embed import get_embedder  # noqa: E402
from app.hybrid import HybridIndex  # noqa: E402
from ml.common import load_stories  # noqa: E402


def clean(s):  # the text a memory store would actually hold: no provenance parentheticals
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", s)).strip()


def run(modes=("vector", "bm25", "hybrid", "hybrid_rerank"), ks=(1, 3, 5)):
    rows = load_stories()
    corpus, owner = [], {}
    for r in rows:
        for o in r["old"]:
            t = clean(o)
            if t and t not in owner:
                owner[t] = len(corpus)
                corpus.append(t)
    rel = [{owner[clean(o)] for o in r["old"] if clean(o)} for r in rows]
    queries = [clean(r["claim"]) for r in rows]
    idx = HybridIndex(corpus, get_embedder())
    out = {}
    for mode in modes:
        hits = {k: [] for k in ks}
        rr = []
        for q, rs in zip(queries, rel):
            ranked = [i for i, _ in idx.search(q, k=max(ks) + 15, mode=mode)]
            for k in ks:
                hits[k].append(float(bool(rs & set(ranked[:k]))))
            pos = next((p for p, i in enumerate(ranked, 1) if i in rs), None)
            rr.append(1 / pos if pos else 0.0)
        out[mode] = {**{f"recall@{k}": float(np.mean(v)) for k, v in hits.items()}, "mrr": float(np.mean(rr))}
    return out, len(corpus), len(queries), idx.reranker.name, idx.embedder.name


if __name__ == "__main__":
    res, nd, nq, rer, emb = run()
    lines = [f"# Retrieval: {nq} queries over {nd} deduplicated memories", "",
             f"embeddings=`{emb}`, reranker=`{rer}`", "",
             "| method | recall@1 | recall@3 | recall@5 | MRR |", "|---|---|---|---|---|"]
    for m, v in res.items():
        lines.append(f"| {m} | {v['recall@1']:.3f} | {v['recall@3']:.3f} | {v['recall@5']:.3f} | {v['mrr']:.3f} |")
    txt = "\n".join(lines)
    print(txt)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "retrieval.md").write_text(txt + "\n")
