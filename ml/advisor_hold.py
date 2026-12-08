"""Advisor probabilities for the LOCKED HOLDOUT, from an ensemble trained on the dev split only."""
from __future__ import annotations

import numpy as np

from ml.common import CLASSES, build_matrix, final_holdout_mask, load_stories
from ml.train import make_predict


def holdout_probs(seed: int = 0) -> np.ndarray:
    rows = load_stories()
    mask = final_holdout_mask(rows)
    X, y, _, _ = build_matrix(rows)
    return make_predict(rows, X, y)("ensemble", np.where(~mask)[0], np.where(mask)[0], seed)
