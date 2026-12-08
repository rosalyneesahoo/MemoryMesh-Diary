"""End-to-end: the guide's demo story and its three experiments."""
from app.models import Action, Status


def vals(mesh, subj, pred, day):
    return sorted(c.value for c in __import__("app.timelogic", fromlist=["x"]).as_of(
        mesh.store.find_by_subject_and_predicate(subj, pred), __import__("datetime").date.fromisoformat(day)))


def test_python_upgrade_story(mesh):
    mesh.ingest("Server A uses Python 3.10.", "verified_admin", recorded_at="2024-01-01")
    r = mesh.ingest("Server A migrated to Python 3.12 on 2025-06-10.", "verified_admin",
                    evidence="ticket #482", recorded_at="2025-06-15")
    assert r.action == Action.REPLACE
    assert r.card.valid_from.isoformat() == "2025-06-10" and r.card.recorded_at.isoformat() == "2025-06-15"
    assert mesh.ask("What does Server A use now?").values == ["3.12"]
    assert mesh.ask("What Python version did Server A use before the migration?").values == ["3.10"]
    assert mesh.ask("Python version of Server A as of 2025-05-01").values == ["3.10"]
    assert vals(mesh, "Server A", "python_version", "2025-07-01") == ["3.12"]
    old = mesh.store.get_memory("m_0001")
    assert old.status == Status.HISTORICAL and old.valid_to.isoformat() == "2025-06-10"   # history kept
    assert len(mesh.store.all_memories()) == 2


def test_late_older_report_does_not_overwrite_current(mesh):
    mesh.ingest("Server A runs Python 3.12.", "verified_admin", recorded_at="2025-06-10")
    r = mesh.ingest("Server A runs Python 3.10 until 2025-06-10.", "verified_admin", recorded_at="2025-07-01")
    assert r.action in (Action.COEXIST, Action.LINK_SUPPORT)
    assert vals(mesh, "Server A", "python_version", "2025-07-01") == ["3.12"]


def test_experiment1_finance_hr_sequence(mesh):
    a = mesh.ingest("Employee A works in Finance.", "internal_database", recorded_at="2025-01-01")
    b = mesh.ingest("Employee A moved to HR.", "verified_admin", recorded_at="2025-03-01")
    c = mesh.ingest("Employee A temporarily supports Finance while remaining in HR.", "verified_admin", recorded_at="2025-04-01")
    d = mesh.ingest("Employee A permanently moved back to Finance.", "verified_admin", recorded_at="2025-06-01")
    assert [x.action for x in (a, b, c, d)] == [Action.ADD_NEW, Action.REPLACE, Action.COEXIST, Action.REPLACE]
    assert vals(mesh, "Employee A", "department", "2025-03-15") == ["HR"]
    assert vals(mesh, "Employee A", "department", "2025-04-15") == ["Finance", "HR"]   # temporary overlap
    assert vals(mesh, "Employee A", "department", "2025-07-01") == ["Finance"]          # temp absorbed
    assert d.changes.get("absorbed")


def test_experiment2_source_reliability(mesh):
    mesh.ingest("Server A runs Python 3.12.", "verified_admin", recorded_at="2025-01-01")
    got = {}
    for src, v in [("unknown_user", "3.10"), ("known_user", "3.9"), ("outdated_document", "3.8")]:
        r = mesh.ingest(f"Server A now runs Python {v}.", src, recorded_at="2025-02-01")
        got[src] = (r.action, r.trust)
    assert all(a == Action.REJECT for a, _ in got.values())
    assert got["known_user"][1] > got["unknown_user"][1] > got["outdated_document"][1]
    assert mesh.ask("What does Server A use now?").values == ["3.12"]
    # equally trusted disagreement on the same day -> review, never silent overwrite
    mesh.ingest("Server B runs Ubuntu 22.04.", "verified_admin", recorded_at="2025-03-01")
    r = mesh.ingest("Server B runs Ubuntu 24.04.", "verified_admin", recorded_at="2025-03-01")
    assert r.action == Action.FLAG_FOR_REVIEW
    assert mesh.ask("What operating system does Server B run?").values == ["Ubuntu 22.04"]


def test_experiment3_memory_corruption(mesh):
    mesh.ingest("Server A runs Python 3.12.", "verified_admin", recorded_at="2025-01-01")
    n = len(mesh.store.all_memories())
    outcomes = [
        mesh.ingest("Server A now runs Python 3.2.", "unknown_user", recorded_at="2025-02-01").action,   # wrong
        mesh.ingest("Server A runs Python 3.12.", "unknown_user", recorded_at="2025-02-02").action,      # duplicate
        mesh.ingest("Server A uses Python.", "known_user", recorded_at="2025-02-03").action,             # incomplete
        mesh.ingest("I think the server might have been upgraded.", "unknown_user", recorded_at="2025-02-04").action,  # misleading
    ]
    assert outcomes == [Action.REJECT, Action.LINK_SUPPORT, Action.FLAG_FOR_REVIEW, Action.FLAG_FOR_REVIEW]
    assert mesh.ask("What does Server A use now?").values == ["3.12"]
    assert mesh.store.get_memory("m_0001").status == Status.CURRENT       # valid history undamaged
    assert all(d["reason"] for d in mesh.store.list_decisions())          # every decision explained
    assert len(mesh.store.all_memories()) == n + 1                        # only the rejected claim is kept (status rejected)


def test_corroboration_is_bayesian_and_needs_independence(mesh):
    mesh.ingest("Server A runs Python 3.12.", "known_user", source_id="u1", recorded_at="2025-01-01")
    base = mesh.store.get_memory("m_0001").confidence
    mesh.ingest("Server A uses Python 3.12.", "verified_admin", source_id="a1", recorded_at="2025-01-02")
    after = mesh.store.get_memory("m_0001").confidence
    mesh.ingest("Server A uses Python 3.12.", "verified_admin", source_id="a1", recorded_at="2025-01-03")  # same source again
    assert after > base and mesh.store.get_memory("m_0001").confidence == after


def test_modify_edits_in_place_and_logs_before_after(mesh):
    mesh.ingest("Project Falcon is owned by Priya Sharna.", "verified_admin", recorded_at="2025-01-01")
    r = mesh.ingest("Correction: Project Falcon is owned by Priya Sharma.", "verified_admin", recorded_at="2025-02-01")
    assert r.action == Action.MODIFY and len(mesh.store.all_memories()) == 1
    log = mesh.explain(r.decision_id)
    assert log["changes"]["before"]["value"] == "Priya Sharna" and log["changes"]["after"]["value"] == "Priya Sharma"


def test_decision_log_has_evidence(mesh):
    mesh.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2024-01-01")
    r = mesh.ingest("Server A now runs Python 3.12.", "verified_admin", recorded_at="2025-01-01")
    d = mesh.explain(r.decision_id)
    for k in ("similarity", "nli_label", "trust_new", "trust_old", "rule", "action", "reason", "features"):
        assert d[k] not in (None, "")


def test_review_queue_and_human_resolution(mesh):
    mesh.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2025-06-10")
    r = mesh.ingest("Server A runs Python 3.12.", "verified_admin", recorded_at="2025-06-10")
    assert r.action == Action.FLAG_FOR_REVIEW and [d["decision_id"] for d in mesh.review_queue()] == [r.decision_id]
    assert "waiting for human review" in mesh.ask("What does Server A use now?").text
    mesh.resolve(r.decision_id, "REPLACE", "confirmed by ticket")
    assert mesh.review_queue() == []
    assert mesh.ask("What does Server A use now?").values == ["3.12"]
    assert mesh.store.training_rows()[-1]["human_reviewed"] is True


def test_unextractable_claim_goes_to_review_and_can_be_dismissed(mesh):
    r = mesh.ingest("The server feels slow.", "known_user")
    assert r.action == Action.FLAG_FOR_REVIEW and len(mesh.store.all_memories()) == 0
    import pytest
    with pytest.raises(ValueError):
        mesh.resolve(r.decision_id, "REPLACE")
    mesh.resolve(r.decision_id, "REJECT")


def test_seed_file_loads(mesh):
    n = mesh.seed(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "data" / "seed_memories.json"))
    assert n == 16 and len(mesh.store.all_memories()) >= 14
    assert mesh.ask("Where is Server B located?").values == ["Mumbai"]
    assert mesh.ask("What Python version does Server A run in staging?").values == ["3.9"]
