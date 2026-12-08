"""Step 4: find related old memories.  Fast structured filter first, then meaning search.

Matching only finds CANDIDATES. It never decides how they relate (similarity is not contradiction).
Plain numpy cosine is fine for hundreds of memories; swap in FAISS (IndexFlatIP over the same
normalised vectors) when the list grows into thousands.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Thresholds
from .embed import cosine
from .models import ExtractedFact, MemoryCard
from .nli import NLIResult


@dataclass
class Candidate:
    card: MemoryCard
    similarity: float
    match_type: str                # "structural" (same subject+predicate) | "semantic" (similar meaning only)
    nli: NLIResult | None = None


def find_candidates(store, embedder, fact: ExtractedFact, th: Thresholds = Thresholds()) -> list[Candidate]:
    cards = store.cards_for_subject(fact.subject)
    if not cards:
        return []
    vecs = embedder.encode([fact.sentence()] + [c.sentence() for c in cards])
    sims = cosine(vecs[:1], vecs[1:])[0]
    structural, semantic = [], []
    for c, s in zip(cards, sims):
        if c.predicate == fact.predicate:
            structural.append(Candidate(c, float(s), "structural"))
        elif s >= th.semantic_min_sim:
            semantic.append(Candidate(c, float(s), "semantic"))
    structural.sort(key=lambda x: -x.similarity)
    semantic.sort(key=lambda x: -x.similarity)
    room = max(0, th.top_k - len(structural))
    return structural[:20] + semantic[:room]
