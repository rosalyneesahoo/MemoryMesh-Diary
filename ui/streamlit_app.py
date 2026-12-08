"""Demo screen.   Run:  streamlit run ui/streamlit_app.py"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline import MemoryMesh  # noqa: E402

st.set_page_config(page_title="MemoryMesh", layout="wide")
st.title("MemoryMesh - conflict-aware long-term memory")

SOURCES = ["verified_admin", "internal_database", "known_user", "unknown_user", "outdated_document"]
COLORS = {"REPLACE": "red", "MODIFY": "orange", "COEXIST": "blue", "REJECT": "gray",
          "FLAG_FOR_REVIEW": "violet", "ADD_NEW": "green", "LINK_SUPPORT": "green"}

with st.sidebar:
    db_path = st.text_input("Database file", "memorymesh_demo.db")
    today = st.date_input("'Today' for this demo", date.today())
    if "mesh" not in st.session_state or st.session_state.get("db") != db_path:
        st.session_state.mesh, st.session_state.db = MemoryMesh(db_path, today=today), db_path
    mesh: MemoryMesh = st.session_state.mesh
    mesh.today = today
    st.caption(f"Embeddings: `{mesh.embedder.name}`  \nNLI: `{mesh.nli.name}`")
    if "fallback" in mesh.embedder.name or "fallback" in mesh.nli.name:
        st.warning("Offline stand-ins are active (real SBERT / DeBERTa not loaded).")
    chosen = st.selectbox("Decision mode", ["rules", "hybrid"],
                          help="hybrid = the learned advisor may veto an automatic change (never authorise one)")
    if chosen != mesh.mode:
        mesh.set_mode(chosen)
    if chosen == "hybrid" and mesh.advisor is None:
        st.warning("No usable trained advisor (missing, or trained with different back-ends). Run: python -m ml.train")
    if st.button("Load seed memories"):
        st.success(f"Loaded {mesh.seed(str(ROOT / 'data' / 'seed_memories.json'))} seed facts")

tab_add, tab_ask, tab_search, tab_time, tab_log, tab_review = st.tabs(
    ["Add information", "Ask", "Search", "Timeline", "Decision log", "Review queue"])

with tab_add:
    c1, c2 = st.columns([3, 1])
    text = c1.text_input("New information", "Server A migrated to Python 3.12 on 2025-06-10.")
    src = c2.selectbox("Source", SOURCES)
    c3, c4, c5 = st.columns(3)
    sid = c3.text_input("Source id (optional)", "")
    ev = c4.text_input("Evidence (optional)", "")
    rec = c5.date_input("Recorded (learned) on", today)
    if st.button("Process", type="primary"):
        r = mesh.ingest(text, src, sid or None, ev or None, rec)
        st.markdown(f"### :{COLORS.get(r.action.value, 'gray')}[{r.action.value}]")
        st.write(f"**Why:** {r.reason}")
        st.caption(f"rule `{r.rule}` - decision #{r.decision_id}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("New-claim trust", f"{r.trust:.2f}" if r.trust is not None else "-")
        k2.metric("Similarity", f"{r.similarity:.2f}" if r.similarity is not None else "-")
        k3.metric("NLI", r.nli_label or "-")
        k4.metric("Matched memory", r.matched.memory_id if r.matched else "-")
        if r.features.get("advisor_label"):
            st.caption(f"Learned advisor: {r.features['advisor_label']} (p={r.features['advisor_confidence']:.2f})"
                       + ("  - VETOED the rule engine" if r.features.get("advisor_vetoed") else ""))
        with st.expander("Evidence and features"):
            st.json({"extracted": r.extracted.model_dump(mode="json") if r.extracted else None,
                     "trust_components": r.trust_detail, "nli_scores": r.nli_scores,
                     "features": r.features, "changes": r.changes})

with tab_ask:
    q = st.text_input("Question", "What does Server A use now?")
    asof = st.checkbox("Ask 'as of' a date instead")
    d = st.date_input("As of", today) if asof else None
    if st.button("Ask"):
        a = mesh.ask(q if not d else f"{q} as of {d.isoformat()}")
        st.write(a.text)
        st.json(a.interpretation)

with tab_search:
    sq = st.text_input("Search memories", "which server is in Mumbai")
    smode = st.selectbox("Method", ["hybrid_rerank", "hybrid", "bm25", "vector"])
    if st.button("Search"):
        hits = mesh.search(sq, 5, smode)
        st.dataframe(pd.DataFrame([{"score": round(float(sc), 3), "memory": c.sentence(), "status": c.status.value,
                                    "id": c.memory_id} for c, sc in hits]), width="stretch")

with tab_time:
    subs = mesh.store.subjects()
    if not subs:
        st.info("No memories yet - add one or load the seed data.")
    else:
        sub = st.selectbox("Entity", subs)
        cards = mesh.timeline(sub)
        df = pd.DataFrame([{
            "id": c.memory_id, "attribute": c.predicate, "value": c.value, "context": c.context or "",
            "scope": c.scope, "status": c.status.value, "valid_from": c.valid_from, "valid_to": c.valid_to,
            "recorded_at": c.recorded_at, "confidence": c.confidence,
            "source": c.source.source_id or c.source.source_type.value,
            "links": ", ".join(f"{l.type}:{l.target}" for l in c.links)} for c in cards])
        try:
            import altair as alt
            g = df[df.status.isin(["current", "historical"])].copy()
            g["start"] = pd.to_datetime(g.valid_from.fillna(date(2023, 1, 1)))
            g["end"] = pd.to_datetime(g.valid_to.fillna(pd.Timestamp(today) + pd.Timedelta(days=30)))
            g["label"] = g.value + (" (" + g.context + ")").where(g.context != "", "")
            st.altair_chart(alt.Chart(g).mark_bar().encode(
                x="start:T", x2="end:T", y=alt.Y("label:N", title=None), color="status:N",
                tooltip=["id", "attribute", "value", "context", "status", "valid_from", "valid_to"]
            ).facet(row="attribute:N").resolve_scale(y="independent"), width="stretch")
        except Exception as e:                          # chart is a nicety; the table is the source of truth
            st.caption(f"(chart unavailable: {e})")
        st.dataframe(df, width="stretch")
        beliefs = []
        for pred in sorted({c.predicate for c in cards if c.scope == "permanent"}):
            b = mesh.belief(sub, pred)
            top = b["most_likely"]
            beliefs.append({"attribute": pred, "most likely true value": top,
                            "belief": f"{b['belief'].get(top, 0):.2f}", "memory says": ", ".join(b["memory_says"]) or "-",
                            "agrees": "yes" if b["agrees_with_memory"] else ("NO - review" if b["agrees_with_memory"] is False else "-"),
                            "reports used": b["n_reports"]})
        if beliefs:
            st.markdown("**Belief (HMM, advisory)** - what all claims on file, weighted by source reliability, say is true now")
            st.dataframe(pd.DataFrame(beliefs), width="stretch")
        gs = mesh.graph().stats()
        st.caption(f"Graph: {gs['entities']} entities, {gs['memories']} memories, {gs['edges']} links "
                   f"({gs['edge_types']}); longest history chain {gs['max_history_chain']}.")

with tab_log:
    rows = mesh.store.list_decisions(100)
    if rows:
        st.dataframe(pd.DataFrame([{k: r[k] for k in (
            "decision_id", "new_claim", "action", "rule", "reason", "matched_memory", "similarity",
            "nli_label", "trust_new", "trust_old", "human_action")} for r in rows]), width="stretch")
    else:
        st.info("No decisions yet.")

with tab_review:
    queue = mesh.review_queue()
    st.write(f"{len(queue)} item(s) waiting")
    for item in queue:
        with st.container(border=True):
            st.markdown(f"**#{item['decision_id']}** {item['new_claim']}")
            st.caption(f"{item['reason']}  (matched: {item['matched_memory'] or '-'})")
            choice = st.radio("Correct action", ["REPLACE", "COEXIST", "MODIFY", "REJECT"],
                              horizontal=True, key=f"c{item['decision_id']}")
            if st.button("Resolve", key=f"b{item['decision_id']}"):
                try:
                    mesh.resolve(item["decision_id"], choice, "resolved in UI")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
