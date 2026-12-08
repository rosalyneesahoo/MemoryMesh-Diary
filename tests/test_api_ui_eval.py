import os
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.pipeline import MemoryMesh

ROOT = Path(__file__).resolve().parent.parent


def test_api_flow():
    c = TestClient(create_app(MemoryMesh(":memory:", today="2025-07-01")))
    assert c.get("/health").json()["ok"]
    r = c.post("/memories", json={"text": "Server A runs Python 3.10.", "source_type": "verified_admin", "recorded_at": "2024-01-01"})
    assert r.json()["action"] == "ADD_NEW"
    r = c.post("/memories", json={"text": "Server A now runs Python 3.12.", "source_type": "verified_admin", "recorded_at": "2025-06-10"}).json()
    assert r["action"] == "REPLACE"
    assert c.post("/ask", json={"question": "What does Server A use now?"}).json()["values"] == ["3.12"]
    assert len(c.get("/entities/Server A/timeline").json()) == 2
    assert c.get(f"/decisions/{r['decision_id']}").json()["rule"] == "R4_REPLACE_NEWER_TRUSTED"
    assert c.get("/entities/Nope/timeline").status_code == 404
    f = c.post("/memories", json={"text": "Server A runs Python 3.8.", "source_type": "verified_admin", "recorded_at": "2025-06-10"}).json()
    assert f["action"] == "FLAG_FOR_REVIEW" and len(c.get("/review").json()) == 1
    assert c.post(f"/review/{f['decision_id']}/resolve", json={"action": "REJECT"}).status_code == 200
    assert c.post(f"/review/{f['decision_id']}/resolve", json={"action": "REJECT"}).status_code == 400


def test_eval_practice_split_runs_and_test_split_is_locked():
    from eval.run_eval import load_cases, main, run_case
    import pytest
    cases = load_cases(split="practice")
    assert len(cases) >= 30 and all(run_case(r)["got"] for r in cases)
    with pytest.raises(SystemExit):
        main(["--split", "test"])


def test_every_scenario_type_is_in_the_labelled_set():
    from eval.run_eval import load_cases
    types = {r["scenario_type"] for r in load_cases(split="all")}
    assert {"update", "paraphrase", "context", "source", "uncertain"} <= types


def _by_label(elements, label):
    return next(e for e in elements if e.label == label)


def test_streamlit_app_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    _by_label(at.text_input, "Database file").set_value(str(tmp_path / "ui.db")).run()
    _by_label(at.button, "Load seed memories").click().run()
    assert not at.exception and any("Loaded 16" in s.value for s in at.success)
    _by_label(at.text_input, "New information").set_value("Server B now runs Ubuntu 24.04.")
    _by_label(at.selectbox, "Source").set_value("verified_admin")
    _by_label(at.button, "Process").click().run()
    assert not at.exception
    assert any("REPLACE" in m.value for m in at.markdown), [m.value for m in at.markdown][:6]


def test_streamlit_hybrid_mode_and_search_tab(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=60)
    at.run()
    _by_label(at.button, "Load seed memories").click().run()
    _by_label(at.selectbox, "Decision mode").set_value("hybrid").run()
    assert not at.exception
    _by_label(at.button, "Search").click().run()
    assert not at.exception and at.dataframe
