"""Step 7: the trust meter.  Version 1 = simple score.  Version 2 = Bayesian nudge for corroboration.

Confidence is an *estimate*, never proof; provenance and evidence are always stored next to it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

from .config import BASE_TRUST
from .models import SourceType

EVIDENCE_BONUS = 0.05
MAX_TRUST, MIN_TRUST = 0.99, 0.01


@dataclass
class TrustScore:
    value: float
    components: dict = field(default_factory=dict)
    method: str = "base_trust + evidence + age"


def compute_trust(source_type: SourceType, evidence: str | None = None,
                  event_date: date | None = None, recorded_at: date | None = None) -> TrustScore:
    base = BASE_TRUST[source_type.value]
    evidence_bonus = EVIDENCE_BONUS if evidence and evidence.strip() else 0.0
    age_penalty = 0.0
    if event_date and recorded_at:
        age_days = (recorded_at - event_date).days
        if age_days >= 730:
            age_penalty = -0.10
        elif age_days >= 365:
            age_penalty = -0.05
    value = min(MAX_TRUST, max(MIN_TRUST, base + evidence_bonus + age_penalty))
    return TrustScore(round(value, 4), {"base": base, "evidence_bonus": evidence_bonus,
                                        "age_penalty": age_penalty})


# ---- Bayesian nudge ------------------------------------------------------
def to_odds(p: float) -> float:
    p = min(MAX_TRUST, max(MIN_TRUST, p))
    return p / (1 - p)


def to_prob(odds: float) -> float:
    return odds / (1 + odds)


def bayes_update(prior: float, likelihood_ratios: Iterable[float]) -> float:
    """posterior odds = prior odds x LR1 x LR2 ...  (valid only for INDEPENDENT evidence)."""
    odds = to_odds(prior)
    for lr in likelihood_ratios:
        odds *= lr
    return min(MAX_TRUST, max(MIN_TRUST, to_prob(odds)))


def support_lr(new_source_trust: float) -> float:
    """How many times more likely the claim becomes when another source repeats it.
    Untrusted sources add nothing (LR = 1); a verified source roughly doubles the odds."""
    return 1.0 + 3.0 * max(0.0, new_source_trust - 0.5)
