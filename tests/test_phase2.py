"""Phase 2: dataset parsing, leakage control, features, advisor safety, extraction guards, hybrid search, graph."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.advisor import CLASSES, Advisor, Advice
from app.api import create_app
from app.embed import get_embedder
from app.extract import extract
from app.features import FEATURE_NAMES, featurize, source_tier
from app.hybrid import BM25, HybridIndex, rrf
from app.models import Action, Status
from app.nli import get_nli
from app.pipeline import MemoryMesh
from ml.build_dataset import assign_groups
from ml.common import CLASSES as ML_CLASSES, final_holdout_mask, load_stories
from ml.parse_docs import DOC_KEYS, canonical_label, parse_all

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ parsing the seven documents
@pytest.fixture(scope="module")
def stories():
    return parse_all(ROOT / "data" / "raw_docx")


def test_every_document_parses_to_the_expected_count(stories):
    n = Counter(s.doc for s in stories)
    assert n == {"kid": 50, "eval": 50, "dash50": 50, "short": 50, "small": 50, "table50": 50, "pairs": 100}
    assert all(s.old and s.claim and s.label != "UNKNOWN" for s in stories)


def test_parsed_label_totals_match_what_the_documents_say_about_themselves(stories):
    c = lambda d: Counter(s.label for s in stories if s.doc == d)
    assert c("dash50")["REPLACE"] == 16 and c("dash50")["FLAG_FOR_REVIEW"] == 7 and c("dash50")["LINK_SUPPORT"] == 7
    assert c("table50")["FLAG_FOR_REVIEW"] == 12 and c("table50")["ADD_NEW"] == 6
    assert dict(c("kid")) == {"REPLACE": 10, "MODIFY": 6, "COEXIST": 10, "REJECT": 8, "FLAG_FOR_REVIEW": 8,
                              "LINK_SUPPORT": 6, "ADD_NEW": 2}
    assert Counter(s.split for s in stories if s.doc == "kid") == {"practice": 35, "hidden": 15}


@pytest.mark.parametrize("raw,want", [
    ("UPDATE", "REPLACE"), ("UPDATE CURRENT ADDRESS; ASK WHEN IF HISTORY MATTERS", "REPLACE"),
    ("KEEP BOTH", "COEXIST"), ("KEEP BOTH; ADD CURRENT TERM", "COEXIST"), ("KEEP THE RULE; ADD ONE-DAY EXCEPTION", "COEXIST"),
    ("KEEP OLD MEMORY; VERIFY IF NEEDED", "REJECT"), ("HOLD / VERIFY; ASK A GROWN-UP", "REJECT"),
    ("HOLD & ASK HUMAN", "FLAG_FOR_REVIEW"), ("ASK A PERSON", "FLAG_FOR_REVIEW"), ("ESCALATE TO HUMAN", "FLAG_FOR_REVIEW"),
    ("NO CHANGE", "LINK_SUPPORT"), ("IGNORE (duplicate)", "LINK_SUPPORT"), ("ADD NEW MEMORY", "ADD_NEW"),
    ("CORRECT OLD MEMORY", "MODIFY"), ("REJECT UNTRUSTED SOURCE", "REJECT"),
])
def test_label_mapping(raw, want):
    assert canonical_label(raw) == want


def test_eval_overrides_are_visible_not_hidden(stories):
    s = next(x for x in stories if x.doc == "eval" and x.story_id == "18")
    assert s.label == "REJECT" and "label_override" in s.extra


# ------------------------------------------------------------------ leakage control
def test_near_duplicates_share_a_group_and_the_holdout_never_splits_a_group():
    rows = load_stories()
    assert len({r["group"] for r in rows}) < len(rows)
    mask = final_holdout_mask(rows)
    held, dev = {r["group"] for r, m in zip(rows, mask) if m}, {r["group"] for r, m in zip(rows, mask) if not m}
    assert not held & dev and 0.15 < mask.mean() < 0.25
    assert (final_holdout_mask(rows) == mask).all()                  # deterministic


def test_group_assignment_merges_retold_stories():
    rows = [{"doc": "a", "old": ["Rahul lives in Bengaluru. (Mar 2024, source: Rahul himself)"], "claim": "Rahul moved to Mumbai."},
            {"doc": "b", "old": ["Rahul lives in Bengaluru."], "claim": "Rahul moved to Mumbai. (2025)"},
            {"doc": "b", "old": ["The printer is out of paper."], "claim": "Someone refilled it."}]
    assign_groups(rows)
    assert rows[0]["group"] == rows[1]["group"] != rows[2]["group"]


# ------------------------------------------------------------------ features
def test_source_tiers():
    assert source_tier("Anonymous forum post says Ananya was fired")[0] == "rumour"
    assert source_tier("Verified admin Ravi, ticket #482")[0] == "official"
    assert source_tier("Satire site: city sold its park")[1] < 0.1
    assert source_tier("")[0] == "none"


def test_features_are_finite_and_separate_trusted_from_rumour():
    e, n = get_embedder(), get_nli()
    old = ["Ananya works at Infosys. (Jan 2025, Company HR record)"]
    a = featurize(old, "Ananya moved to Wipro. (Nov 2025, Company HR record)", "", e, n)
    b = featurize(old, "Ananya moved to Wipro. (Nov 2025, Anonymous forum post)", "", e, n)
    assert len(FEATURE_NAMES) >= 70 and all(np.isfinite(v) for v in a.values())
    assert a["trust_claim"] > b["trust_claim"] and b["claim_low_trust"] == 1.0 and a["claim_low_trust"] == 0.0


def test_typo_and_number_features():
    e, n = get_embedder(), get_nli()
    f = featurize(["The owner is Priya Sharna."], "Correction: the owner is Priya Sharma.", "", e, n)
    assert f["typo_like"] == 1.0 and f["cue_correction_claim"] >= 1
    g = featurize(["Salary is 150000 rupees."], "Salary is 15000 rupees.", "", e, n)
    assert g["numbers_differ"] == 1.0 and g["num_log_ratio"] == pytest.approx(1.0)


# ------------------------------------------------------------------ the shipped advisor
def _advisor():
    adv = Advisor.load(get_embedder(), get_nli())
    if adv is None or not adv.backend_match:
        pytest.skip("shipped model was trained with different back-ends (retrain with python -m ml.train)")
    return adv


def test_advisor_returns_a_proper_distribution():
    a = _advisor().advise(["Server A runs Python 3.10. Verified admin said so."], "Server A now runs Python 3.12.")
    assert a.label in CLASSES and sum(a.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0 < a.confidence <= 1 and ML_CLASSES == CLASSES


# ------------------------------------------------------------------ SAFETY: advisor may veto, never authorise
class StubAdvisor:
    backend_match = True

    def __init__(self, label, conf):
        self.label, self.conf = label, conf

    def advise(self, old, claim, meta=""):
        return Advice(self.label, self.conf, {c: 0.0 for c in CLASSES})


def _two_facts(mesh, first_src="verified_admin", second_src="verified_admin"):
    mesh.ingest("Server A runs Python 3.10.", first_src, recorded_at="2024-01-01")
    return mesh.ingest("Server A now runs Python 3.12.", second_src, recorded_at="2025-06-10")


def test_advisor_can_veto_an_automatic_change():
    m = MemoryMesh(mode="hybrid", advisor=StubAdvisor("FLAG_FOR_REVIEW", 0.9), today="2025-07-01")
    r = _two_facts(m)
    assert r.action == Action.FLAG_FOR_REVIEW and r.rule == "H1_ADVISOR_VETO"
    assert m.ask("What does Server A use now?").values == ["3.10"]            # memory untouched
    assert m.explain(r.decision_id)["features"]["advisor_vetoed"] is True


def test_a_weak_advisor_opinion_does_not_veto():
    m = MemoryMesh(mode="hybrid", advisor=StubAdvisor("FLAG_FOR_REVIEW", 0.30), today="2025-07-01")
    assert _two_facts(m).action == Action.REPLACE


def test_advisor_can_never_authorise_a_change_the_rules_rejected():
    m = MemoryMesh(mode="hybrid", advisor=StubAdvisor("REPLACE", 0.99), today="2025-07-01")
    r = _two_facts(m, second_src="unknown_user")                              # rules: REJECT (untrusted)
    assert r.action == Action.REJECT
    assert m.ask("What does Server A use now?").values == ["3.10"]


def test_advisor_can_never_resolve_a_rules_review_item():
    m = MemoryMesh(mode="hybrid", advisor=StubAdvisor("REPLACE", 0.99), today="2025-07-01")
    m.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2025-06-10")
    r = m.ingest("Server A runs Python 3.12.", "verified_admin", recorded_at="2025-06-10")     # same day -> review
    assert r.action == Action.FLAG_FOR_REVIEW and r.rule != "H1_ADVISOR_VETO"


def test_rules_mode_ignores_the_advisor():
    m = MemoryMesh(mode="rules", advisor=StubAdvisor("FLAG_FOR_REVIEW", 0.99), today="2025-07-01")
    assert _two_facts(m).rule == "R4_REPLACE_NEWER_TRUSTED"        # advisor present but ignored in rules mode


def test_hybrid_mode_without_a_model_degrades_to_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(Advisor, "load", classmethod(lambda cls, *a, **k: None))
    m = MemoryMesh(mode="hybrid", today="2025-07-01")
    assert m.advisor is None and _two_facts(m).action == Action.REPLACE


# ------------------------------------------------------------------ extraction guards + regressions found by the Kid stories
@pytest.mark.parametrize("text", ["Server A might move to the Mumbai datacenter next month.",
                                  "I think Project Falcon is back in Development.",
                                  "If the migration finishes, Server A will run Python 3.12."])
def test_hedged_claims_never_become_facts(text):
    r = extract(text)
    assert not r.ok and r.fact is None            # whichever guard fires first (hedge / relative date), it is not stored


@pytest.mark.parametrize("text,pred,val", [
    ("Server D now has 32 GB of RAM after the memory upgrade.", "ram", "32GB"),
    ("Server A's backup disk is 1 TB.", "backup_disk", "1TB"),
    ("Server A's full hostname is api-01.prod.internal.", "hostname", "api-01.prod.internal"),
    ("Meera Iyer works in the Platform team.", "team", "Platform"),
    ("Dev Patel owns engineering decisions for Project Falcon.", "owner", "Dev Patel"),
    ("Server C has moved to the Hyderabad datacenter.", "location", "Hyderabad"),
])
def test_generic_extractor_reads_wider_vocabulary(text, pred, val):
    f = extract(text).fact
    assert (f.predicate, f.value) == (pred, val)


def test_os_without_version_is_not_the_string_None():
    assert extract("Server B, in staging, runs Ubuntu.").fact.value == "Ubuntu"


def test_detail_completion_is_modify_not_replace():
    m = MemoryMesh(today="2025-09-02")
    m.ingest("Server B, in staging, runs Ubuntu.", "verified_admin", recorded_at="2025-09-01", valid_from="2025-09-01")
    r = m.ingest("Server B in staging runs Ubuntu 22.04.", "verified_admin", recorded_at="2025-09-02", valid_from="2025-09-02")
    assert r.action == Action.MODIFY and len(m.store.all_memories()) == 1
    m.ingest("Project Falcon is owned by Rahul.", "verified_admin", recorded_at="2025-01-01")
    assert m.ingest("Project Falcon is owned by Rahul Sharma.", "verified_admin", recorded_at="2025-02-01").action == Action.MODIFY


def test_bare_restatement_from_an_equal_source_is_a_disagreement_not_an_update():
    m = MemoryMesh(today="2026-03-05")
    m.ingest("The owner of Server A is Rahul Sharma.", "known_user", recorded_at="2026-02-01", valid_from="2026-02-01")
    r = m.ingest("The owner of Server A is Dev Patel.", "known_user", recorded_at="2026-02-02", valid_from="2026-02-02")
    assert r.action == Action.FLAG_FOR_REVIEW and r.rule == "R4_BARE_RESTATEMENT"
    # ...but with update wording or a ticket it is a real update
    m2 = MemoryMesh(today="2026-03-05")
    m2.ingest("The owner of Server A is Rahul Sharma.", "known_user", recorded_at="2026-02-01", valid_from="2026-02-01")
    assert m2.ingest("Dev Patel is now the owner of Server A.", "known_user", recorded_at="2026-02-02",
                     valid_from="2026-02-02").action == Action.REPLACE


def test_explicit_valid_dates_override_text():
    m = MemoryMesh(today="2025-07-01")
    r = m.ingest("Server A now runs Python 3.12.", "verified_admin", recorded_at="2025-06-15", valid_from="2025-06-10")
    assert r.card.valid_from.isoformat() == "2025-06-10" and r.card.recorded_at.isoformat() == "2025-06-15"


# ------------------------------------------------------------------ the independent benchmark (regression guard, not a claim)
def test_kid_stories_run_end_to_end_and_stay_above_the_phase1_baseline():
    from eval.run_kid import run
    out = run("rules")
    assert len(out) == 50 and sum(r["unreadable"] for r in out) <= 8      # Phase 1 could not read 34 of these
    assert sum(r["expected"] == r["got"] for r in out) / 50 >= 0.75


# ------------------------------------------------------------------ hybrid search
def test_bm25_prefers_the_document_with_the_rare_term():
    docs = ["server runs python", "server runs ubuntu", "the quarterly budget review"]
    s = BM25(docs).scores("ubuntu server")
    assert int(np.argmax(s)) == 1 and s[2] == 0


def test_rrf_rewards_agreement():
    f = rrf([[1, 2, 3], [3, 1, 2]])
    assert max(f, key=f.get) == 1 or max(f, key=f.get) == 3


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid", "hybrid_rerank"])
def test_every_search_mode_returns_k(mode):
    idx = HybridIndex(["Server A is located in Mumbai.", "Server B runs Ubuntu 22.04.", "Project Falcon is Active."],
                      get_embedder())
    assert len(idx.search("where is Mumbai", 2, mode)) == 2


def test_mesh_search_finds_the_right_memory():
    m = MemoryMesh(today="2025-07-01"); m.seed(str(ROOT / "data" / "seed_memories.json"))
    top = m.search("which server is in Mumbai", 3)[0][0]
    assert top.value == "Mumbai"


def test_hybrid_retrieval_beats_vector_only_on_the_story_corpus():
    from eval.run_retrieval import run
    res, *_ = run(modes=("vector", "hybrid_rerank"))
    assert res["hybrid_rerank"]["mrr"] > res["vector"]["mrr"]


# ------------------------------------------------------------------ graph
def _sample_mesh():
    m = MemoryMesh(today="2025-07-01")
    m.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2024-01-01")
    m.ingest("Server A now runs Python 3.12.", "verified_admin", recorded_at="2025-06-10")
    m.ingest("Server A now runs Python 3.8.", "unknown_user", recorded_at="2025-06-20")
    m.ingest("Server B runs Ubuntu 22.04.", "verified_admin", recorded_at="2025-06-01")
    m.ingest("Server B runs Ubuntu 24.04.", "verified_admin", recorded_at="2025-06-01")
    return m


def test_graph_history_chain_and_stats():
    g = _sample_mesh().graph()
    assert [c.value for c in g.history_chain("Server A", "python_version")] == ["3.10", "3.12"]
    st = g.stats()
    assert st["entities"] == 2 and st["edge_types"]["SUPERSEDES"] == 1 and st["edge_types"]["CONTRADICTS"] == 2
    assert len(g.open_conflicts()) == 1                    # the Ubuntu disagreement awaits a person; the rejected claim does not


def test_cypher_export_is_idempotent_merge_statements():
    q = _sample_mesh().graph().to_cypher()
    assert all(s.startswith(("MERGE", "MATCH")) for s in q) and any("SUPERSEDES" in s for s in q)
    assert not any("CREATE" in s for s in q)


def test_graph_and_search_endpoints():
    c = TestClient(create_app(_sample_mesh()))
    assert c.get("/graph/stats").json()["memories"] == 5
    g = c.get("/entities/Server A/graph").json()
    assert {e["type"] for e in g["edges"]} >= {"SUPERSEDES", "CONTRADICTS"}
    hits = c.post("/search", json={"query": "Ubuntu on Server B", "k": 2}).json()
    assert hits and hits[0]["card"]["subject"] == "Server B"
    assert c.get("/entities/Nobody/graph").status_code == 404
