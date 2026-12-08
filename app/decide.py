"""Step 8: the Judge.  A transparent rule table.  Every path returns an action, a rule id and a reason.

Order of the rules matters and is deliberate:
  R1 duplicate -> R2 temporary/different-context/late-history placement -> R3 refinement -> R4 real conflict.
NLI is an input signal; the structured fields (value, context, scope, dates) drive the decision.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .config import Thresholds
from .match import Candidate
from .models import Action, Decision, ExtractedFact, Status
from .timelogic import compare_start

TH = Thresholds()
FUZZY_PREDICATES = {"owner", "location", "name", "database_name"}      # free-text names where typos happen; NOT status/department


def norm(v: str) -> str:
    return re.sub(r"\s+", " ", str(v).strip().lower())


def ctx_compatible(a: str | None, b: str | None) -> bool:
    """An unspecified context is compatible with anything; two explicit contexts must match."""
    return not a or not b or a.lower() == b.lower()


def less_or_equally_specific(new_value: str, old_value: str) -> bool:
    """'3.12' is already implied by '3.12.4' (and equal values trivially)."""
    n, o = norm(new_value), norm(old_value)
    return n == o or o.startswith(n + ".")


def refinement_kind(fact: ExtractedFact, old_value: str, th: Thresholds) -> str | None:
    n, o = norm(fact.value), norm(old_value)
    if n.startswith(o + ".") or (n.startswith(o + " ") and len(o) >= 3):
        return "more specific (completes the detail)"          # 3.12 -> 3.12.4, Rahul -> Rahul Sharma, Ubuntu -> Ubuntu 22.04
    if fact.predicate in FUZZY_PREDICATES and not any(ch.isdigit() for ch in n + o):
        r = SequenceMatcher(None, n, o).ratio()
        if r >= th.fuzzy_ratio or (fact.correction and r >= th.fuzzy_ratio_with_hint):
            return f"spelling/detail fix (similarity {r:.2f})"
    return None


def _features(fact, new_trust, best, n_current) -> dict:
    f = {"predicate": fact.predicate, "scope": fact.scope, "historical": fact.historical,
         "update_signal": fact.update_signal, "correction": fact.correction,
         "has_context": bool(fact.context), "trust_new": new_trust, "n_current_matches": n_current}
    if best:
        f.update({"similarity": round(best.similarity, 4), "trust_old": best.card.confidence,
                  "trust_gap": round(best.card.confidence - new_trust, 4),
                  "context_match": ctx_compatible(fact.context, best.card.context),
                  "time_relation": compare_start(fact.valid_from, best.card.valid_from)})
        if best.nli:
            f.update({"nli_label": best.nli.label, "nli_entailment": round(best.nli.entailment, 4),
                      "nli_contradiction": round(best.nli.contradiction, 4)})
    return f


def decide(fact: ExtractedFact, new_trust: float, candidates: list[Candidate],
           th: Thresholds = TH) -> Decision:
    live = (Status.CURRENT, Status.HISTORICAL)
    struct = [c for c in candidates if c.match_type == "structural" and c.card.status in live]
    current = [c for c in struct if c.card.status == Status.CURRENT]
    cur_perm = [c for c in current if c.card.scope == "permanent"]
    cur_perm_compat = [c for c in cur_perm if ctx_compatible(fact.context, c.card.context)]
    best_pool = cur_perm_compat or current or struct or candidates
    best = best_pool[0] if best_pool else None
    feats = _features(fact, new_trust, best, len(cur_perm_compat))

    def out(action, rule, reason, target=None, changes=None):
        return Decision(action=action, rule=rule, reason=reason, target=target,
                        features=feats, changes=changes or {})

    # --- R0: nothing related --------------------------------------------------
    if not struct:
        for c in candidates:   # same meaning stored under a different label?
            if (c.match_type == "semantic" and c.nli and c.nli.label == "entailment"
                    and c.nli.entailment >= th.semantic_dup_sim and c.similarity >= th.semantic_dup_sim):
                return out(Action.LINK_SUPPORT, "R1_SEMANTIC_DUPLICATE",
                           "A differently-labelled memory already says the same thing.", c.card.memory_id)
        return out(Action.ADD_NEW, "R0_NO_RELATED_MEMORY",
                   "No existing memory about this subject and attribute.")

    # --- R1: duplicate / paraphrase ----------------------------------------------
    for c in current:
        if (ctx_compatible(fact.context, c.card.context) and c.card.scope == fact.scope
                and less_or_equally_specific(fact.value, c.card.value)):
            return out(Action.LINK_SUPPORT, "R1_DUPLICATE",
                       f"Same fact as {c.card.memory_id} ({c.card.value}); link as supporting evidence.",
                       c.card.memory_id)
    placed_in_past = fact.historical or (
        cur_perm_compat and all(compare_start(fact.valid_from, c.card.valid_from) == "older"
                                for c in cur_perm_compat)
        and fact.valid_from is not None)
    if placed_in_past:
        for c in struct:
            if (c.card.status == Status.HISTORICAL and ctx_compatible(fact.context, c.card.context)
                    and norm(c.card.value) == norm(fact.value)):
                return out(Action.LINK_SUPPORT, "R1_DUPLICATE_HISTORY",
                           f"Already recorded in history as {c.card.memory_id}.", c.card.memory_id)

    # --- R2a: temporary assignment -----------------------------------------------
    if fact.scope == "temporary":
        if new_trust < th.min_trust:
            return out(Action.FLAG_FOR_REVIEW, "R2A_TEMP_LOW_TRUST",
                       f"Temporary claim from a weakly trusted source ({new_trust:.2f}); needs a human.")
        tgt = (cur_perm_compat or cur_perm or current)[0].card.memory_id
        return out(Action.COEXIST, "R2A_TEMPORARY_SCOPE",
                   "Temporary scope: keep the permanent fact and record the temporary one beside it.", tgt)

    # --- R2b: different explicit context ----------------------------------------
    if fact.context and not cur_perm_compat and cur_perm:
        if new_trust < th.min_trust:
            return out(Action.FLAG_FOR_REVIEW, "R2B_CONTEXT_LOW_TRUST",
                       f"Different context but weakly trusted source ({new_trust:.2f}).")
        return out(Action.COEXIST, "R2B_DIFFERENT_CONTEXT",
                   f"Different context ('{fact.context}' vs "
                   f"{sorted({c.card.context or 'unspecified' for c in cur_perm})}); both can be true.",
                   cur_perm[0].card.memory_id)

    # --- R2c: ambiguous context ------------------------------------------------
    if not fact.context and len(cur_perm_compat) > 1:
        return out(Action.FLAG_FOR_REVIEW, "R2C_AMBIGUOUS_CONTEXT",
                   "The claim names no context, but several current memories match it "
                   f"({', '.join(c.card.context or 'unspecified' for c in cur_perm_compat)}).")

    if not cur_perm_compat:
        return out(Action.ADD_NEW, "R0_NO_CURRENT_IN_CONTEXT",
                   "Related memories exist, but none is current in this context.")
    old = cur_perm_compat[0]
    t_old = old.card.confidence
    time_rel = compare_start(fact.valid_from, old.card.valid_from)

    # --- R2d: late-arriving / historical report ----------------------------------
    if fact.historical or time_rel == "older":
        if new_trust < th.min_trust:
            return out(Action.REJECT, "R2D_HISTORY_LOW_TRUST",
                       f"Unsupported historical claim (trust {new_trust:.2f} < {th.min_trust}).",
                       old.card.memory_id)
        return out(Action.COEXIST, "R2D_LATE_OR_HISTORICAL_REPORT",
                   f"Describes a period before the current fact; insert into history, "
                   f"current memory {old.card.memory_id} is untouched.", old.card.memory_id)

    # --- R3: refinement (same fact, more/corrected detail) --------------------------
    kind = refinement_kind(fact, old.card.value, th)
    if kind:
        if new_trust < t_old - th.big_gap:
            return out(Action.REJECT, "R3_REFINEMENT_LOW_TRUST",
                       f"Looks like a {kind}, but the source is much less trusted.", old.card.memory_id)
        return out(Action.MODIFY, "R3_REFINEMENT",
                   f"Refines {old.card.memory_id}: {kind}.", old.card.memory_id,
                   {"value": [old.card.value, fact.value]})

    # --- R4: genuine conflict (same subject, predicate, context; different value) ------
    nli = old.nli
    if nli and nli.label == "entailment" and nli.entailment >= th.nli_entail_veto:
        return out(Action.FLAG_FOR_REVIEW, "R4_SIGNALS_DISAGREE",
                   "Values differ but the NLI model says the sentences mean the same - "
                   "the extractor and the model disagree.", old.card.memory_id)
    if time_rel == "newer":
        gap_days = (fact.valid_from - old.card.valid_from).days if (fact.valid_from and old.card.valid_from) else None
        bare = (not fact.update_signal and not fact.has_evidence and abs(new_trust - t_old) <= th.small_gap
                and new_trust <= t_old + th.small_gap and gap_days is not None and gap_days <= th.bare_restatement_days)
        if bare:
            return out(Action.FLAG_FOR_REVIEW, "R4_BARE_RESTATEMENT",
                       f"A different value from an equally trusted source only {gap_days} day(s) later, with no "
                       "update wording (now/moved/upgraded) and no ticket: that is a disagreement, not an update.",
                       old.card.memory_id)
        if new_trust >= th.min_trust and new_trust >= t_old - th.small_gap:
            if (fact.context or old.card.context or "") in th.high_impact_contexts \
                    and new_trust < th.high_impact_trust:
                return out(Action.FLAG_FOR_REVIEW, "R4_HIGH_IMPACT",
                           f"Would change a production fact, but trust {new_trust:.2f} < "
                           f"{th.high_impact_trust}; human review required.", old.card.memory_id)
            return out(Action.REPLACE, "R4_REPLACE_NEWER_TRUSTED",
                       f"Newer ({fact.valid_from} > {old.card.valid_from}), same context, and trusted "
                       f"enough ({new_trust:.2f} vs {t_old:.2f}).", old.card.memory_id)
        if new_trust < t_old - th.big_gap:
            return out(Action.REJECT, "R4_REJECT_LESS_TRUSTED",
                       f"Newer, but much less trusted ({new_trust:.2f} vs {t_old:.2f}); newer is not truer.",
                       old.card.memory_id)
        return out(Action.FLAG_FOR_REVIEW, "R4_UNCERTAIN_TRUST",
                   f"Newer but trust is not clearly sufficient ({new_trust:.2f} vs {t_old:.2f}).",
                   old.card.memory_id)
    # same date or unknown order: cannot call it an update
    if new_trust < t_old - th.big_gap:
        return out(Action.REJECT, "R4_REJECT_LESS_TRUSTED",
                   f"Conflicts with a much better-trusted fact ({new_trust:.2f} vs {t_old:.2f}).",
                   old.card.memory_id)
    return out(Action.FLAG_FOR_REVIEW, "R4_UNORDERED_CONFLICT",
               f"Values disagree and the order in time is '{time_rel}'; trust is comparable "
               f"({new_trust:.2f} vs {t_old:.2f}). Safe default: ask a human.", old.card.memory_id)
