"""Step 10: FastAPI endpoints.   Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from . import config
from .models import Action, Answer, IngestResult
from .pipeline import MemoryMesh


class MemoryIn(BaseModel):
    text: str
    source_type: str = "unknown_user"
    source_id: str | None = None
    evidence: str | None = None
    recorded_at: date | None = None      # when we learned it (defaults to today)


class AskIn(BaseModel):
    question: str
    now: date | None = None


class SearchIn(BaseModel):
    query: str
    k: int = 5
    mode: str = "hybrid_rerank"      # vector | bm25 | hybrid | hybrid_rerank


class ResolveIn(BaseModel):
    action: Action
    note: str | None = None


def create_app(mesh: MemoryMesh | None = None) -> FastAPI:
    app = FastAPI(title="MemoryMesh", version="0.1.0",
                  description="Conflict-aware long-term memory: replace / modify / coexist / reject / flag.")
    state = {"mesh": mesh}

    def m() -> MemoryMesh:
        if state["mesh"] is None:                       # lazy: loading models can take a while
            state["mesh"] = MemoryMesh(config.DB_PATH)
        return state["mesh"]

    @app.get("/health")
    def health():
        return {"ok": True, "embedder": m().embedder.name, "nli": m().nli.name}

    @app.post("/memories", response_model=IngestResult)
    def add_memory(body: MemoryIn):
        return m().ingest(body.text, body.source_type, body.source_id, body.evidence, body.recorded_at)

    @app.post("/ask", response_model=Answer)
    def ask(body: AskIn):
        return m().ask(body.question, body.now)

    @app.get("/entities/{name}/timeline")
    def timeline(name: str):
        cards = m().timeline(name)
        if not cards:
            raise HTTPException(404, f"no memories about '{name}'")
        return [c.model_dump(mode="json") for c in cards]

    @app.get("/decisions/{decision_id}")
    def decision(decision_id: int):
        d = m().explain(decision_id)
        if not d:
            raise HTTPException(404, "unknown decision")
        return d

    @app.post("/search")
    def search(body: SearchIn):
        return [{"score": round(float(sc), 4), "card": c.model_dump(mode="json")}
                for c, sc in m().search(body.query, body.k, body.mode)]

    @app.get("/entities/{name}/graph")
    def entity_graph(name: str):
        g = m().graph()
        ids = set(g.entities.get(name, []))
        if not ids:
            raise HTTPException(404, f"no memories about '{name}'")
        return {"nodes": [{"id": i, "value": g.cards[i].value, "predicate": g.cards[i].predicate,
                           "status": g.cards[i].status.value} for i in sorted(ids)],
                "edges": [{"from": a, "type": t, "to": b} for a, t, b in g.edges if a in ids or b in ids]}

    @app.get("/entities/{name}/belief")
    def belief(name: str, predicate: str, context: str | None = None):
        r = m().belief(name, predicate, context)
        if not r["n_reports"]:
            raise HTTPException(404, f"no claims about '{name}' / '{predicate}'")
        return r

    @app.get("/graph/stats")
    def graph_stats():
        return m().graph().stats()

    @app.get("/review")
    def review():
        return m().review_queue()

    @app.post("/review/{decision_id}/resolve")
    def resolve(decision_id: int, body: ResolveIn):
        try:
            return m().resolve(decision_id, body.action, body.note)
        except ValueError as e:
            raise HTTPException(400, str(e))

    return app


app = create_app()
