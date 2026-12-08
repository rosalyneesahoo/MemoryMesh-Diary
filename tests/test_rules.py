"""Step 2 / 6 / 7 / 8 rule tests: storage, time logic, trust, decision table."""
from datetime import date

import pytest

from app.db import Store
from app.decide import decide, ctx_compatible, less_or_equally_specific
from app.extract import extract
from app.match import Candidate
from app.models import Action, ExtractedFact, MemoryCard, Source, SourceType, Status
from app.nli import NLIResult
from app.timelogic import as_of, compare_start, history_interval, overlaps
from app.trust import bayes_update, compute_trust


def card(value="3.10", frm=date(2024, 1, 1), to=None, ctx=None, conf=0.9, status=Status.CURRENT, scope="permanent"):
    return MemoryCard(subject="Server A", predicate="python_version", value=value, context=ctx, scope=scope,
                      valid_from=frm, valid_to=to, recorded_at=date(2024, 1, 1), confidence=conf, status=status,
                      source=Source(source_type=SourceType.VERIFIED_ADMIN))


def fact(value="3.12", frm=date(2025, 6, 10), **kw):
    return ExtractedFact(subject="Server A", predicate="python_version", value=value, valid_from=frm, **kw)


def cand(c, nli_label=None):
    c.memory_id = c.memory_id or "m_0001"
    n = NLIResult(nli_label, 0.9, 0.05, 0.05) if nli_label == "entailment" else None
    return Candidate(c, 0.8, "structural", n)


# ---- Step 2: storage -------------------------------------------------------
def test_add_fetch_and_close_without_deleting():
    s = Store()
    c = s.add_memory(card())
    assert s.get_memory(c.memory_id).value == "3.10"
    s.close_validity(c.memory_id, date(2025, 6, 10))
    s.set_status(c.memory_id, Status.HISTORICAL)
    got = s.get_memory(c.memory_id)
    assert got.valid_to == date(2025, 6, 10) and got.status == Status.HISTORICAL
    assert len(s.all_memories()) == 1


# ---- Step 6: temporal rules ----------------------------------------------------
def test_as_of_queries():
    old = card("3.10", to=date(2025, 6, 10), status=Status.HISTORICAL)
    new = card("3.12", frm=date(2025, 6, 10))
    assert [c.value for c in as_of([old, new], date(2025, 5, 1))] == ["3.10"]
    assert [c.value for c in as_of([old, new], date(2025, 7, 1))] == ["3.12"]
    assert [c.value for c in as_of([old, new], date(2025, 6, 10))] == ["3.12"]   # half-open boundary


def test_overlap_and_compare():
    assert not overlaps(date(2024, 1, 1), date(2025, 1, 1), date(2025, 1, 1), None)
    assert overlaps(date(2024, 1, 1), None, date(2025, 1, 1), None)
    assert compare_start(date(2025, 1, 2), date(2025, 1, 1)) == "newer"
    assert compare_start(None, date(2025, 1, 1)) == "unknown"


def test_history_interval_ends_where_current_begins():
    assert history_interval(None, None, date(2025, 6, 10)) == (None, date(2025, 6, 10))
    assert history_interval(date(2023, 1, 1), date(2030, 1, 1), date(2025, 6, 10))[1] == date(2025, 6, 10)


# ---- Step 7: trust --------------------------------------------------------------
def test_same_claim_different_source_different_confidence():
    admin = compute_trust(SourceType.VERIFIED_ADMIN, "ticket #1")
    stranger = compute_trust(SourceType.UNKNOWN_USER)
    assert admin.value > stranger.value + 0.4 and admin.components["evidence_bonus"] > 0


def test_bayes_matches_guide_example():
    assert bayes_update(0.5, [3, 3]) == pytest.approx(0.9)


# ---- Step 8: decision table --------------------------------------------------------
def test_duplicate_links_instead_of_adding():
    d = decide(fact("3.10", date(2025, 1, 1)), 0.9, [cand(card("3.10"))])
    assert d.action == Action.LINK_SUPPORT


def test_less_specific_is_duplicate_more_specific_is_modify():
    assert less_or_equally_specific("3.12", "3.12.4") and not less_or_equally_specific("3.12.4", "3.12")
    assert decide(fact("3.12"), 0.9, [cand(card("3.12.4"))]).action == Action.LINK_SUPPORT
    assert decide(fact("3.12.4"), 0.9, [cand(card("3.12"))]).action == Action.MODIFY


def test_replace_needs_newer_and_trusted():
    assert decide(fact(), 0.9, [cand(card())]).action == Action.REPLACE
    assert decide(fact(frm=date(2024, 1, 1)), 0.9, [cand(card())]).action == Action.FLAG_FOR_REVIEW   # same date
    assert decide(fact(), 0.4, [cand(card())]).action == Action.REJECT                                  # newer is not truer


def test_late_report_goes_to_history_not_replace():
    d = decide(fact("3.8", date(2023, 1, 1)), 0.9, [cand(card())])
    assert d.action == Action.COEXIST and d.rule == "R2D_LATE_OR_HISTORICAL_REPORT"


def test_context_and_temporary_coexist():
    assert decide(fact(context="staging"), 0.9, [cand(card(ctx="production"))]).action == Action.COEXIST
    assert decide(fact("3.12", scope="temporary"), 0.6, [cand(card())]).action == Action.COEXIST


def test_ambiguous_context_flags():
    c1, c2 = cand(card("3.12", ctx="production")), cand(card("3.10", ctx="staging"))
    assert decide(fact("3.11"), 0.9, [c1, c2]).action == Action.FLAG_FOR_REVIEW


def test_high_impact_production_needs_trust():
    d = decide(fact(context="production"), 0.6, [cand(card(ctx="production", conf=0.6))])
    assert d.action == Action.FLAG_FOR_REVIEW and d.rule == "R4_HIGH_IMPACT"


def test_nli_veto_when_signals_disagree():
    assert decide(fact(), 0.9, [cand(card(), "entailment")]).rule == "R4_SIGNALS_DISAGREE"


def test_spelling_fix_is_modify_but_status_flip_is_not():
    f = ExtractedFact(subject="Server A", predicate="owner", value="Anil Kumar", valid_from=date(2025, 1, 1))
    c = card("Anil Kumr"); c.predicate = "owner"
    assert decide(f, 0.9, [cand(c)]).action == Action.MODIFY
    f2 = ExtractedFact(subject="Server A", predicate="status", value="Inactive", valid_from=date(2025, 1, 1))
    c2 = card("Active"); c2.predicate = "status"
    assert decide(f2, 0.9, [cand(c2)]).action == Action.REPLACE


def test_no_related_memory_adds():
    assert decide(fact(), 0.9, []).action == Action.ADD_NEW


def test_ctx_compat():
    assert ctx_compatible(None, "production") and not ctx_compatible("staging", "production")


# ---- Step 3: extraction ----------------------------------------------------------------
@pytest.mark.parametrize("text,pred,value", [
    ("Server A now runs Python 3.12.", "python_version", "3.12"),
    ("Server B was upgraded to Ubuntu 22.04.", "operating_system", "Ubuntu 22.04"),
    ("Server C was relocated to Mumbai.", "location", "Mumbai"),
    ("Server A has been decommissioned.", "status", "Decommissioned"),
    ("Project Falcon is now owned by Rahul Mehta.", "owner", "Rahul Mehta"),
    ("Employee A moved to HR.", "department", "HR"),
    ("The Python version on Server A is 3.12.", "python_version", "3.12"),
    ("The owner of Project Falcon is Priya Sharma.", "owner", "Priya Sharma"),
    ("Employee A temporarily supports Finance while remaining in HR.", "department", "Finance"),
])
def test_extraction_patterns(text, pred, value):
    r = extract(text)
    assert r.ok and (r.fact.predicate, r.fact.value) == (pred, value)


def test_extraction_scope_dates_and_context():
    f = extract("Server A in production previously ran Python 3.10 until 2025-06-10.").fact
    assert f.context == "production" and f.historical and f.valid_to == date(2025, 6, 10) and f.valid_from is None
    assert extract("Employee A temporarily supports HR.").fact.scope == "temporary"


@pytest.mark.parametrize("text", ["Server A feels slow today.", "Server A uses Python.",
                                  "Maybe the server got upgraded.", ""])
def test_unextractable_is_flagged_not_guessed(text):
    assert not extract(text).ok


@pytest.mark.parametrize("text", [
    "Server A doesn't run Python 3.10 anymore.",          # negation must never become an assertion
    "Server A is no longer in Mumbai.",
    "Server A runs Python 3.12 and Ubuntu 22.04.",        # two facts: refuse rather than drop one silently
    "We upgraded Server A to Python 3.12 yesterday.",     # relative date: refuse rather than assume today
])
def test_extractor_refuses_to_guess(text):
    assert not extract(text).ok


def test_relative_word_with_explicit_date_is_fine():
    assert extract("Server A was upgraded to Python 3.12 yesterday, on 2025-06-10.").ok
