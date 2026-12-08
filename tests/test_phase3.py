"""Phase 3: HMM belief tracker, Bayesian network, contextual bandit, graph propagation."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.belief import DEFAULT_ACCURACY, Report, current_belief, fit_em, forward_backward
from app.models import Action
from app.pipeline import MemoryMesh

R = Report


# ------------------------------------------------------------------ HMM belief
def test_belief_is_a_distribution_and_single_report_equals_source_accuracy():
    b = current_belief([R(0, "A", "verified_admin"), R(1, "B", "verified_admin")])
    assert sum(b.values()) == pytest.approx(1.0)
    one = current_belief([R(0, "A", "known_user")], values=["A", "B"])
    assert one["A"] == pytest.approx(DEFAULT_ACCURACY["known_user"])


def test_trusted_sources_outweigh_untrusted_and_agreement_accumulates():
    flip_low = current_belief([R(0, "A", "verified_admin"), R(30, "B", "unknown_user")])
    flip_high = current_belief([R(0, "A", "verified_admin"), R(30, "B", "verified_admin")])
    assert flip_low["A"] > 0.5 > flip_high["A"]                                   # one weak flip is not believed
    three = current_belief([R(0, "A", "verified_admin"), R(30, "B", "unknown_user"), R(31, "B", "known_user"),
                            R(33, "B", "internal_database")])
    assert three["B"] > 0.9                                                       # agreeing independent sources win


def test_filtering_and_smoothing_agree_at_the_last_report_and_time_matters():
    reps = [R(0, "A", "known_user"), R(5, "B", "known_user"), R(400, "A", "known_user")]
    vals, alpha, gamma, _ = forward_backward(reps, DEFAULT_ACCURACY, 1 / 90)
    assert alpha[-1] == pytest.approx(gamma[-1])
    quick = current_belief([R(0, "A", "known_user"), R(1, "B", "known_user")], lam=1 / 90)
    slow = current_belief([R(0, "A", "known_user"), R(300, "B", "known_user")], lam=1 / 90)
    assert slow["B"] > quick["B"]                                                 # a change is more plausible after a long gap


def test_em_recovers_source_accuracy_without_labels():
    from research.run_hmm import POOL, WORLDS, simulate
    w, rng = WORLDS[0], np.random.RandomState(3)
    train = [simulate(w, rng)[1] for _ in range(150)]
    acc, lam = fit_em(train, {s: 0.7 for s in DEFAULT_ACCURACY}, 1 / 90, iters=20, values=POOL)
    assert abs(acc["verified_admin"] - w.acc["verified_admin"]) < 0.08
    assert acc["verified_admin"] > acc["known_user"] > acc["unknown_user"]          # ordering recovered from reports alone
    assert 1 / 200 < lam < 1 / 20


def test_hmm_simulation_runs_and_reports_all_policies():
    from research import run_hmm
    res = run_hmm.run(n_test=15, n_train=20, seed=1)
    pol = next(iter(res.values()))["policies"]
    assert {"latest wins", "HMM, oracle parameters", "HMM, parameters learned by EM"} <= set(pol)
    assert all(0 <= v["accuracy"] <= 1 for v in pol.values())


# ------------------------------------------------------------------ belief inside the system
def test_mesh_belief_uses_rejected_claims_and_flags_disagreement():
    m = MemoryMesh(today="2025-07-01")
    m.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2024-01-01")
    m.ingest("Server A now runs Python 3.12.", "verified_admin", recorded_at="2025-06-10")
    r = m.ingest("Server A now runs Python 3.8.", "unknown_user", recorded_at="2025-06-20")
    assert r.action == Action.REJECT
    b = m.belief("Server A", "python_version")
    assert b["most_likely"] == "3.12" and b["agrees_with_memory"] is True and b["n_reports"] == 3
    assert b["belief"]["3.8"] > b["belief"]["3.10"]                               # the rejected claim still counts as (weak) evidence


def test_many_independent_weak_claims_can_disagree_with_memory_but_one_repeating_person_counts_once():
    def build(ids):
        m = MemoryMesh(today="2025-07-01")
        m.ingest("Server B runs Ubuntu 22.04.", "known_user", recorded_at="2025-01-01")
        for sid, d in zip(ids, ("2025-05-01", "2025-05-03", "2025-05-05")):
            m.ingest("Server B runs Ubuntu 24.04.", "unknown_user", source_id=sid, recorded_at=d)
        return m.belief("Server B", "operating_system")
    many, same = build(["u1", "u2", "u3"]), build(["p", "p", "p"])
    assert many["most_likely"] == "Ubuntu 24.04" and many["agrees_with_memory"] is False
    assert many["belief"]["Ubuntu 24.04"] > same["belief"]["Ubuntu 24.04"]       # independence guard
    assert same["n_reports"] == 2


def test_belief_never_changes_memory_and_api_endpoint():
    m = MemoryMesh(today="2025-07-01")
    m.ingest("Server A runs Python 3.10.", "verified_admin", recorded_at="2024-01-01")
    before = [c.model_dump() for c in m.store.all_memories()]
    c = TestClient(create_app(m))
    assert c.get("/entities/Server A/belief", params={"predicate": "python_version"}).json()["most_likely"] == "3.10"
    assert [x.model_dump() for x in m.store.all_memories()] == before
    assert c.get("/entities/Nobody/belief", params={"predicate": "x"}).status_code == 404


# ------------------------------------------------------------------ Bayesian network
@pytest.fixture(scope="module")
def dev():
    from research.common import dev_holdout
    return dev_holdout()


def test_bn_fits_returns_distributions_and_marginalises_hidden_evidence(dev):
    from research.bayesnet import BN, discretize
    rows, X, y, d, hold, _ = dev
    bn = BN("trust_parents").fit(X[d], y[d])
    P = bn.predict_proba(X[hold][:20])
    assert P.shape == (20, 7) and P.sum(1) == pytest.approx(np.ones(20), abs=1e-6)
    from research.common import F
    X2 = X[hold][:20].copy()
    X2[:, F["trust_claim"]] = 0.0                      # change the trust evidence ...
    X2[:, F["trust_old"]] = 0.0
    a, b = bn.predict_proba(X[hold][:20], hide=["CT", "OT"]), bn.predict_proba(X2, hide=["CT", "OT"])
    assert a == pytest.approx(b)                       # ... when it is hidden, it cannot matter
    assert not np.allclose(bn.predict_proba(X[hold][:20]), bn.predict_proba(X2))   # ... when observed, it does


def test_dependent_evidence_is_not_double_counted():
    from research.bayesnet import corroboration_bn_posterior, corroboration_posterior
    ind = corroboration_posterior(0.5, [0.7] * 3)
    cop = corroboration_posterior(0.5, [0.7] * 3, [0, 0, 0])
    assert ind == pytest.approx(0.927, abs=1e-3) and cop == pytest.approx(0.7)
    assert corroboration_bn_posterior(0.5, 0.7, 3, False) == pytest.approx(ind)    # explicit network agrees
    assert corroboration_bn_posterior(0.5, 0.7, 3, True) == pytest.approx(cop)


def test_bn_does_not_beat_the_structured_models_on_dev():
    """Guards the documented verdict (research/phase3_bayesnet.md); if this flips, re-read the report."""
    import json
    from pathlib import Path
    r = json.loads((Path(__file__).resolve().parent.parent / "reports" / "phase3_bayesnet.json").read_text())["cv"]
    assert r["trust_parents"]["macro_f1"][0] < r["ensemble"]["macro_f1"][0]


# ------------------------------------------------------------------ contextual bandit
def test_reward_definition_and_safe_set():
    from research.bandit import ASK, AUTO, reward_matrix
    from research.common import CIDX
    y = np.array([CIDX["REPLACE"], CIDX["REJECT"], CIDX["REJECT"]])
    pred = np.array([CIDX["REPLACE"], CIDX["REPLACE"], CIDX["FLAG_FOR_REVIEW"]])
    R = reward_matrix(y, pred, c_ask=0.4, w_unsafe=3.0)
    assert R[0, AUTO] == 1 and R[1, AUTO] == -3 and R[2, AUTO] == -1               # right / unsafe change / wrong but harmless
    assert np.allclose(R[:, ASK], 0.6)


def test_linucb_learns_to_act_when_acting_pays_and_to_ask_when_it_does_not():
    from research.bandit import ASK, AUTO, LinUCB
    rng = np.random.RandomState(0)
    for auto_reward, want in ((1.0, AUTO), (-1.0, ASK)):
        pol = LinUCB(3, alpha=0.3, seed=0)
        for _ in range(300):
            x = np.array([1.0, rng.rand(), rng.rand()])
            a = pol.act(x, conf=0.9)
            pol.update(x, a, auto_reward if a == AUTO else 0.4)
        assert pol.act(np.array([1.0, 0.5, 0.5]), 0.9, explore=False) == want


def test_safety_floor_forces_a_human_regardless_of_what_was_learned():
    from research.bandit import ASK, AUTO, LinUCB
    pol = LinUCB(2, floor=0.3)
    for _ in range(50):
        pol.update(np.array([1.0, 1.0]), AUTO, 5.0)                                # AUTO looks wonderful
    assert pol.act(np.array([1.0, 1.0]), conf=0.2) == ASK
    assert pol.act(np.array([1.0, 1.0]), conf=0.9, explore=False) == AUTO


def test_context_matrix_shape(dev):
    from research.bandit import context_matrix
    rows, X, y, d, hold, _ = dev
    P = np.full((len(d), 7), 1 / 7)
    assert context_matrix(P, X[d]).shape == (len(d), 4 + 7 + 7)


# ------------------------------------------------------------------ graph propagation
def test_graph_operators_and_propagation():
    from research.graphprop import adjacency, attention_operator, propagate, sgc_operator
    A = adjacency(3, {(0, 1): 1.0})
    op = sgc_operator(A)
    assert np.allclose(op, op.T)                                                   # symmetric normalisation
    X = np.array([[1.0], [3.0], [10.0]])
    assert propagate(sgc_operator(np.zeros((3, 3))), X, 2) == pytest.approx(X)     # no edges => identity (isolated node keeps its features)
    assert propagate(op, X, 1)[2, 0] == pytest.approx(10.0)                        # the isolated node is untouched
    emb = np.eye(3)
    att = attention_operator(A, emb)
    assert att.sum(1) == pytest.approx(np.ones(3))                                 # row-stochastic


def test_same_group_edges_are_dropped_and_homophily_is_measured_against_chance():
    from research.graphprop import adjacency, edge_homophily
    g = np.array([0, 0, 1, 2])
    A = adjacency(4, {(0, 1): 1.0, (1, 2): 1.0}, drop_same_group=g)
    assert A[0, 1] == 0 and A[1, 2] == 1                                           # near-duplicates never connected
    y = np.array([0, 0, 0, 1])
    obs, chance, n = edge_homophily({(0, 2): 1, (2, 3): 1, (0, 1): 1}, y, np.ones(4, bool), g, True)
    assert n == 2 and obs == pytest.approx(0.5)
    assert 0 < chance < 1


def test_documented_graph_verdict_matches_the_report():
    import json
    from pathlib import Path
    r = json.loads((Path(__file__).resolve().parent.parent / "reports" / "phase3_graphprop.json").read_text())
    assert r["prov"]["largest_component_anywhere"] <= 3                           # provenance graphs far too small for a GNN
    assert abs(r["homophily"]["shared named entities"]["same_action_share"] - r["homophily"]["shared named entities"]["chance"]) < 0.05
