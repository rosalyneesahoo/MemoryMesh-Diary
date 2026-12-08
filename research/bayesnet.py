"""Phase 3 / Experiment 1 - Bayesian Network over discretised evidence.

Question 1: how does a BN compare with the Phase 2 ensemble on accuracy AND calibrated uncertainty?
Question 2: when evidence is MISSING (no trust info, no dates...), does exact inference (marginalising the
            unobserved variables) degrade more gracefully than a model that needs imputation?
Question 3: can a BN represent DEPENDENT evidence (three copies of one document are not three sources)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pgmpy.estimators import BayesianEstimator, HillClimbSearch
from pgmpy.models import DiscreteBayesianNetwork

from research.common import CLASSES, F

ACTION_STATES = list(range(len(CLASSES)))
CUES = ["UPD", "PAST", "SCOPE", "ADD", "HEDGE", "STAKES", "SAME", "DUP", "REFINE", "OTHERP", "EVID", "NUMD", "NEG"]
TRUST_VARS, TIME_VARS = ["CT", "OT"], ["TIME"]
CUE_VARS = CUES


def _trust_bin(t):
    return np.where(t <= 0.30, 0, np.where(t <= 0.65, 1, 2))


def discretize(X: np.ndarray) -> pd.DataFrame:
    g = lambda n: X[:, F[n]]
    has_dates = (g("has_claim_date") > 0) & (g("has_old_date") > 0)
    delta = g("delta_start_years")
    time = np.where(~has_dates, 0, np.where(g("claim_ends_before_old_starts") > 0, 2,
                                            np.where(g("same_day") > 0, 3, np.where(delta > 0, 1, 2))))
    d = {
        "CT": _trust_bin(g("trust_claim")), "OT": _trust_bin(g("trust_old")), "TIME": time,
        "UPD": g("cue_update_claim") > 0, "PAST": g("cue_past_claim") > 0, "SCOPE": g("cue_scope_claim") > 0,
        "ADD": g("cue_addition_claim") > 0,
        "HEDGE": (g("cue_hedge_claim") + g("hypothetical") + g("cue_vague_claim") + g("cue_sarcasm_claim")) > 0,
        "STAKES": g("cue_high_stakes_claim") > 0, "SAME": g("same_subject") > 0, "DUP": g("claim_in_old_ge_08") > 0,
        "REFINE": (g("typo_like") + g("extends_old_token") + g("cue_correction_claim")) > 0,
        "OTHERP": ((g("n_new_proper") > 0) & (g("proper_overlap") < 0.3)) | (g("cue_other_person_claim") > 0),
        "EVID": g("evidence_claim") > 0, "NUMD": g("numbers_differ") > 0, "NEG": g("cue_negation_claim") > 0,
    }
    return pd.DataFrame({k: np.asarray(v).astype(int) for k, v in d.items()})


STATE_NAMES = {"A": ACTION_STATES, "CT": [0, 1, 2], "OT": [0, 1, 2], "TIME": [0, 1, 2, 3], **{c: [0, 1] for c in CUES}}


def structure(kind: str, df: pd.DataFrame | None = None, seed: int = 0) -> list[tuple[str, str]]:
    if kind == "naive":            # A -> everything (classic naive Bayes)
        return [("A", v) for v in ["CT", "OT", "TIME"] + CUES]
    if kind == "trust_parents":    # (CT, OT) -> A -> cues : source trust modulates the prior over actions
        return [("CT", "A"), ("OT", "A"), ("A", "TIME")] + [("A", c) for c in CUES]
    if kind == "knowledge":        # + the dependencies a domain expert would draw
        return (structure("trust_parents")
                + [("UPD", "TIME"), ("HEDGE", "STAKES"), ("SAME", "DUP"), ("SAME", "OTHERP")])
    if kind == "learned":          # hill-climbing on BIC; indegree capped because n is small
        hc = HillClimbSearch(df.astype("category"))
        return list(hc.estimate(scoring_method="bic-d", max_indegree=3, show_progress=False).edges())
    raise ValueError(kind)


class BN:
    def __init__(self, kind: str, ess: float = 5.0):
        self.kind, self.ess, self.model = kind, ess, None

    def fit(self, X: np.ndarray, y: np.ndarray):
        df = discretize(X)
        df["A"] = y
        edges = structure(self.kind, df, 0)
        nodes = set(df.columns)
        m = DiscreteBayesianNetwork(edges)
        m.add_nodes_from(nodes)
        est = BayesianEstimator(m, df, state_names={k: v for k, v in STATE_NAMES.items() if k in nodes})
        m.add_cpds(*est.get_parameters(prior_type="BDeu", equivalent_sample_size=self.ess))
        m.check_model()
        self.model = m
        return self

    def predict_proba(self, X: np.ndarray, hide: list[str] | None = None) -> np.ndarray:
        """Posterior over actions. Variables in `hide` are treated as UNOBSERVED and marginalised exactly."""
        df = discretize(X)
        keep = [c for c in df.columns if c in self.model.nodes() and c not in (hide or [])]
        out = self.model.predict_probability(df[keep])
        cols = [f"A_{s}" for s in ACTION_STATES]
        return out[cols].to_numpy()


# ------------------------------------------------------------------------ Question 3: dependent evidence
def corroboration_posterior(prior: float, accuracies: list[float], copies: list[int] | None = None) -> float:
    """P(claim true | reports).  `copies[i] = j` means report i is a COPY of report j (not independent evidence).
    Independent reports multiply likelihood ratios; a copy adds nothing beyond its original."""
    odds = prior / (1 - prior)
    for i, a in enumerate(accuracies):
        if copies is not None and copies[i] is not None and copies[i] != i:
            continue
        odds *= a / (1 - a)
    return odds / (1 + odds)


def corroboration_bn_posterior(prior: float, accuracy: float, n_reports: int, shared_origin: bool) -> float:
    """The same question answered by an explicit Bayesian network (exact enumeration):
    Truth -> Origin report -> each downstream report copies the origin (shared_origin) or is separately observed."""
    import itertools
    p = 0.0
    post = {}
    for truth in (0, 1):
        pt = prior if truth else 1 - prior
        like = 1.0
        if shared_origin:           # one observation of the world; the other reports repeat it
            like = accuracy        # the origin said "true"; its accuracy is the only evidence
        else:
            like = accuracy ** n_reports if truth else (1 - accuracy) ** n_reports
        if shared_origin and not truth:
            like = 1 - accuracy
        post[truth] = pt * like
    return post[1] / (post[0] + post[1])
