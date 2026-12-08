"""Shared helpers: load the story dataset, featurize it (cached), label order, metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embed import get_embedder  # noqa: E402
from app.features import FEATURE_NAMES, featurize, to_vector  # noqa: E402
from app.nli import get_nli  # noqa: E402

CLASSES = ["REPLACE", "MODIFY", "COEXIST", "REJECT", "FLAG_FOR_REVIEW", "ADD_NEW", "LINK_SUPPORT"]
CIDX = {c: i for i, c in enumerate(CLASSES)}
MUTATING = {"REPLACE", "MODIFY", "ADD_NEW", "COEXIST"}        # these change what the notebook believes
STORIES = ROOT / "data" / "stories" / "stories.jsonl"


def load_stories(path=STORIES) -> list[dict]:
    return [json.loads(l) for l in open(path)]


def build_matrix(rows: list[dict], embedder=None, nli=None):
    embedder, nli = embedder or get_embedder(), nli or get_nli()
    X = np.stack([to_vector(featurize(r["old"], r["claim"], r.get("claim_meta", ""), embedder, nli)) for r in rows])
    y = np.array([CIDX[r["label"]] for r in rows])
    return X, y, embedder.name, nli.name


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error on the top-1 confidence."""
    conf, pred = proba.max(1), proba.argmax(1)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def safety(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """The two errors that matter most for a memory: believing something it should not, and missing a real change."""
    t = np.array([CLASSES[i] in MUTATING for i in y_true])
    p = np.array([CLASSES[i] in MUTATING for i in y_pred])
    return {"unsafe_mutation_rate": float((~t & p).sum() / max(1, (~t).sum())),   # should-not-change but changed
            "missed_change_rate": float((t & ~p).sum() / max(1, t.sum()))}        # should-change but did not


def macro_f1(y_true, y_pred) -> float:
    fs = []
    for c in range(len(CLASSES)):
        tp = ((y_true == c) & (y_pred == c)).sum()
        fp = ((y_true != c) & (y_pred == c)).sum()
        fn = ((y_true == c) & (y_pred != c)).sum()
        if tp + fn == 0 and tp + fp == 0:
            continue
        fs.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(fs))


def final_holdout_mask(rows: list[dict], frac: float = 0.2, seed: int = 2026) -> np.ndarray:
    """Locked final test set: a seeded random 20% of near-duplicate GROUPS.  Development (feature design, model
    choice, thresholds) uses only the other 80%; the holdout is scored once, at the very end, with --final."""
    groups = sorted({r["group"] for r in rows})
    rng = np.random.RandomState(seed)
    chosen = set(rng.permutation(groups)[: int(round(frac * len(groups)))].tolist())
    return np.array([r["group"] in chosen for r in rows])
