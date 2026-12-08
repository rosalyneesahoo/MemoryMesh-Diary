"""Shared groundwork for the Phase 3 research experiments.

Everything here is DEV-ONLY unless a function says otherwise: the locked 20% holdout from Phase 2
(`ml.common.final_holdout_mask`) is only touched by the `--final` entry points.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import FEATURE_NAMES  # noqa: E402
from ml.common import CLASSES, CIDX, MUTATING, build_matrix, ece, final_holdout_mask, load_stories, macro_f1, safety  # noqa: E402
from ml.train import make_predict  # noqa: E402

F = {n: i for i, n in enumerate(FEATURE_NAMES)}
REPORTS = ROOT / "reports"


@lru_cache(maxsize=1)
def data():
    """(rows_all, X_all, y_all, holdout_mask) with fallback/real back-ends as configured."""
    rows = load_stories()
    X, y, emb, nli = build_matrix(rows)
    return rows, X, y, final_holdout_mask(rows), (emb, nli)


def dev_holdout():
    rows, X, y, mask, backends = data()
    dev, hold = np.where(~mask)[0], np.where(mask)[0]
    return rows, X, y, dev, hold, backends


def oof_probs(model: str = "ensemble", seed: int = 0, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold class probabilities for every DEV story (grouped CV). Rows outside dev are zeros."""
    rows, X, y, dev, _, _ = dev_holdout()
    groups = np.array([rows[i]["group"] for i in dev])
    predict = make_predict(rows, X, y)
    P = np.zeros((len(y), len(CLASSES)))
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(dev, y[dev], groups):
        P[dev[te]] = predict(model, dev[tr], dev[te], seed)
    return P


def metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = proba.argmax(1)
    p = np.clip(proba[np.arange(len(y_true)), y_true], 1e-6, 1)
    return {"n": int(len(y_true)), "accuracy": float((pred == y_true).mean()), "macro_f1": macro_f1(y_true, pred),
            "log_loss": float(-np.log(p).mean()), "ece": ece(proba, y_true), **safety(y_true, pred)}


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
