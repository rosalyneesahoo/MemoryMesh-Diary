"""Model zoo for Phase 2 + the transparent rules baseline it has to beat."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from app.features import FEATURE_NAMES
from ml.common import CIDX, CLASSES

_F = {n: i for i, n in enumerate(FEATURE_NAMES)}


def rules_baseline(x: np.ndarray) -> int:
    """'Rules first' (Guide 2, Step 12): the guide's rule table re-expressed on generic features.
    Written from the guide's principles BEFORE looking at any score; never tuned on these stories."""
    g = lambda n: float(x[_F[n]])
    hedged = g("cue_hedge_claim") > 0 or g("hypothetical") or g("cue_vague_claim") > 0 or g("cue_sarcasm_claim") > 0
    if hedged and g("claim_low_trust") == 0:
        return CIDX["FLAG_FOR_REVIEW"]                                  # unsure or hypothetical: ask
    if g("claim_low_trust") or g("trust_gap") >= 0.5:
        return CIDX["REJECT"]                                          # newer is not truer
    if g("claim_subset_of_old") or (g("nli_entail") > 0.8 and g("numbers_differ") == 0):
        return CIDX["LINK_SUPPORT"]                                    # same fact again
    if g("typo_like") or g("extends_old_token") or g("cue_correction_claim") > 0:
        return CIDX["MODIFY"]
    if g("same_subject") == 0 or g("n_new_proper") > 0 and g("proper_overlap") < 0.3 or g("cue_other_person_claim") > 0:
        return CIDX["ADD_NEW"]                                         # about something else
    if g("claim_ends_before_old_starts") or g("cue_scope_claim") > 0 or g("cue_addition_claim") > 0 \
            or g("cue_past_claim") > g("cue_update_claim"):
        return CIDX["COEXIST"]                                         # different time / place / role
    if g("cue_high_stakes_claim") > 0 and g("claim_high_trust") == 0 and g("cue_update_claim") > 0:
        return CIDX["FLAG_FOR_REVIEW"]
    if g("cue_update_claim") > 0 or g("delta_start_years") > 0:
        return CIDX["REPLACE"]
    return CIDX["FLAG_FOR_REVIEW"]                                     # safe default


def _full_proba(classes_present, p, n_classes=len(CLASSES)):
    out = np.zeros((p.shape[0], n_classes))
    out[:, list(classes_present)] = p
    return out


def fit_predict_proba(name: str, Xtr, ytr, Xte, seed: int = 0, return_model: bool = False):
    """Train `name` on (Xtr, ytr) and return an (n_test, 7) probability matrix.
    Robust to classes missing from a training fold (rare classes like MODIFY)."""
    w = compute_sample_weight("balanced", ytr)
    present = sorted(set(ytr.tolist()))
    remap = {c: i for i, c in enumerate(present)}
    yr = np.array([remap[c] for c in ytr])
    if name == "majority":
        m = None
        p = np.tile(np.bincount(yr, minlength=len(present)) / len(yr), (len(Xte), 1))
    elif name == "rules":
        pred = np.array([rules_baseline(x) for x in Xte])
        return np.eye(len(CLASSES))[pred]
    elif name == "decision_tree":
        m = DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, random_state=seed).fit(Xtr, yr, sample_weight=w)
        p = m.predict_proba(Xte)
    elif name == "random_forest":
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", random_state=seed,
                                   n_jobs=1).fit(Xtr, yr, sample_weight=w)
        p = m.predict_proba(Xte)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
                          min_child_weight=1, objective="multi:softprob", eval_metric="mlogloss",
                          random_state=seed, n_jobs=1, verbosity=0)
        m.fit(Xtr, yr, sample_weight=w)
        p = m.predict_proba(Xte)
    elif name == "logistic":
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), yr)
        p = m.predict_proba(sc.transform(Xte))
    else:
        raise ValueError(name)
    full = _full_proba(present, p)
    return (full, m, present) if return_model else full


MODEL_NAMES = ["majority", "rules", "logistic", "decision_tree", "random_forest", "xgboost"]
