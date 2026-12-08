"""Central settings and tunable thresholds.

Every number here is a *starting guess* (Guide 2, Step 7/8: "your guess to tune").
Tune them on the PRACTICE set only, never on the hidden test set.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# --- model back-ends -------------------------------------------------------
# MEMORYMESH_BACKEND = auto     -> try real models, fall back to offline stand-ins
#                      real     -> real models only (raise if they cannot load)
#                      fallback -> offline stand-ins only (used by the tests)
BACKEND = os.getenv("MEMORYMESH_BACKEND", "auto").lower()
EMBED_MODEL = os.getenv("MEMORYMESH_EMBED_MODEL", "all-MiniLM-L6-v2")
# Check the current name + licence on huggingface.co before committing to one.
NLI_MODEL = os.getenv("MEMORYMESH_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
DB_PATH = os.getenv("MEMORYMESH_DB", "memorymesh.db")

# --- the small demo world ---------------------------------------------------
DEPARTMENTS = ["Finance", "HR", "Engineering", "Sales", "Marketing", "Legal",
               "Operations", "IT", "Support", "Product"]
STATUS_WORDS = ["Active", "Inactive", "Decommissioned", "Maintenance", "Archived",
                "Retired", "Deprecated", "Offline", "Online", "Live", "Launched", "Stopped", "In Development"]


@dataclass(frozen=True)
class Thresholds:
    min_trust: float = 0.50          # below this a claim cannot change current memory
    small_gap: float = 0.10          # new may be this much less trusted and still replace
    big_gap: float = 0.27            # new this much less trusted than old -> REJECT
    high_impact_trust: float = 0.70  # production changes need at least this trust
    high_impact_contexts: tuple = ("production",)
    nli_entail_veto: float = 0.85    # NLI strongly says "same meaning" but values differ -> review
    fuzzy_ratio: float = 0.85        # spelling-fix detection without an explicit "correction"
    fuzzy_ratio_with_hint: float = 0.60
    semantic_min_sim: float = 0.35   # candidate search cut-off
    semantic_dup_sim: float = 0.90
    bare_restatement_days: int = 7   # same-ish trust + no update wording + this close in time -> review
    top_k: int = 5


# Starting trust per source type (Guide 2, Step 7, Version 1).
BASE_TRUST = {
    "verified_admin": 0.90,
    "internal_database": 0.85,
    "known_user": 0.60,
    "unknown_user": 0.40,
    "outdated_document": 0.30,
}
