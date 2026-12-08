"""Step 2: the filing cabinet (SQLite). Cards are never deleted - only closed or re-statused."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from typing import Any

from .models import Action, Corroboration, Link, MemoryCard, Source, Status

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT UNIQUE,
    subject TEXT NOT NULL, predicate TEXT NOT NULL, value TEXT NOT NULL,
    context TEXT, scope TEXT NOT NULL DEFAULT 'permanent',
    valid_from TEXT, valid_to TEXT, recorded_at TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL, confidence_method TEXT, confidence_detail TEXT,
    status TEXT NOT NULL, links TEXT NOT NULL DEFAULT '[]', corroborations TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_mem_sp ON memories(subject, predicate);

CREATE TABLE IF NOT EXISTS decision_log (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    new_claim TEXT NOT NULL,
    extracted TEXT,
    matched_memory TEXT,
    new_memory_id TEXT,
    similarity REAL,
    nli_label TEXT, nli_score REAL, nli_backend TEXT, embed_backend TEXT,
    trust_new REAL, trust_old REAL, trust_detail TEXT,
    rule TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL,
    features TEXT, candidates TEXT, changes TEXT,
    human_action TEXT, resolved_at TEXT, resolved_note TEXT
);
"""

_JSON_COLS = ("extracted", "trust_detail", "features", "candidates", "changes")


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


class Store:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    # ---------------------------------------------------------------- cards
    @staticmethod
    def _row_to_card(r: sqlite3.Row) -> MemoryCard:
        return MemoryCard(
            memory_id=r["memory_id"], subject=r["subject"], predicate=r["predicate"], value=r["value"],
            context=r["context"], scope=r["scope"],
            valid_from=date.fromisoformat(r["valid_from"]) if r["valid_from"] else None,
            valid_to=date.fromisoformat(r["valid_to"]) if r["valid_to"] else None,
            recorded_at=date.fromisoformat(r["recorded_at"]),
            source=Source.model_validate_json(r["source"]),
            confidence=r["confidence"], confidence_method=r["confidence_method"] or "",
            confidence_detail=json.loads(r["confidence_detail"] or "{}"),
            status=Status(r["status"]),
            links=[Link(**x) for x in json.loads(r["links"])],
            corroborations=[Corroboration(**x) for x in json.loads(r["corroborations"])],
        )

    def add_memory(self, card: MemoryCard) -> MemoryCard:
        cur = self.conn.execute("SELECT COALESCE(MAX(seq),0)+1 FROM memories")
        seq = cur.fetchone()[0]
        mid = f"m_{seq:04d}"
        self.conn.execute(
            """INSERT INTO memories(seq,memory_id,subject,predicate,value,context,scope,valid_from,valid_to,
               recorded_at,source,confidence,confidence_method,confidence_detail,status,links,corroborations)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (seq, mid, card.subject, card.predicate, card.value, card.context, card.scope,
             _iso(card.valid_from), _iso(card.valid_to), _iso(card.recorded_at),
             card.source.model_dump_json(), card.confidence, card.confidence_method,
             json.dumps(card.confidence_detail), card.status.value,
             json.dumps([l.model_dump() for l in card.links]),
             json.dumps([c.model_dump(mode="json") for c in card.corroborations])))
        self.conn.commit()
        return self.get_memory(mid)

    def get_memory(self, memory_id: str) -> MemoryCard | None:
        r = self.conn.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
        return self._row_to_card(r) if r else None

    def save(self, card: MemoryCard) -> MemoryCard:
        """Write back every mutable field of an existing card."""
        assert card.memory_id, "card has no id yet"
        self.conn.execute(
            """UPDATE memories SET value=?, context=?, scope=?, valid_from=?, valid_to=?, source=?,
               confidence=?, confidence_method=?, confidence_detail=?, status=?, links=?, corroborations=?
               WHERE memory_id=?""",
            (card.value, card.context, card.scope, _iso(card.valid_from), _iso(card.valid_to),
             card.source.model_dump_json(), card.confidence, card.confidence_method,
             json.dumps(card.confidence_detail), card.status.value,
             json.dumps([l.model_dump() for l in card.links]),
             json.dumps([c.model_dump(mode="json") for c in card.corroborations]),
             card.memory_id))
        self.conn.commit()
        return card

    def find_by_subject_and_predicate(self, subject: str, predicate: str,
                                      statuses: tuple[Status, ...] | None = None) -> list[MemoryCard]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE lower(subject)=lower(?) AND predicate=? ORDER BY seq",
            (subject, predicate)).fetchall()
        cards = [self._row_to_card(r) for r in rows]
        return [c for c in cards if statuses is None or c.status in statuses]

    def cards_for_subject(self, subject: str) -> list[MemoryCard]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE lower(subject)=lower(?) ORDER BY seq", (subject,)).fetchall()
        return [self._row_to_card(r) for r in rows]

    def all_memories(self) -> list[MemoryCard]:
        return [self._row_to_card(r) for r in self.conn.execute("SELECT * FROM memories ORDER BY seq")]

    def subjects(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT subject FROM memories ORDER BY subject")]

    def close_validity(self, memory_id: str, end: date) -> MemoryCard:
        """Close a validity period instead of deleting anything."""
        c = self.get_memory(memory_id)
        if c.valid_from and end < c.valid_from:
            end = c.valid_from
        c.valid_to = end
        return self.save(c)

    def set_status(self, memory_id: str, status: Status) -> MemoryCard:
        c = self.get_memory(memory_id)
        c.status = status
        return self.save(c)

    def add_link(self, memory_id: str, link_type: str, target: str, note: str | None = None) -> MemoryCard:
        c = self.get_memory(memory_id)
        if not any(l.type == link_type and l.target == target for l in c.links):
            c.links.append(Link(type=link_type, target=target, note=note))
        return self.save(c)

    def timeline(self, subject: str) -> list[MemoryCard]:
        cards = self.cards_for_subject(subject)
        return sorted(cards, key=lambda c: (c.predicate, c.valid_from or date.min, c.memory_id))

    # ------------------------------------------------------------ decisions
    def log_decision(self, *, new_claim: str, rule: str, action: Action, reason: str,
                     extracted: Any = None, matched_memory: str | None = None,
                     new_memory_id: str | None = None, similarity: float | None = None,
                     nli_label: str | None = None, nli_score: float | None = None,
                     nli_backend: str | None = None, embed_backend: str | None = None,
                     trust_new: float | None = None, trust_old: float | None = None,
                     trust_detail: Any = None, features: Any = None, candidates: Any = None,
                     changes: Any = None) -> int:
        cur = self.conn.execute(
            """INSERT INTO decision_log(created_at,new_claim,extracted,matched_memory,new_memory_id,similarity,
               nli_label,nli_score,nli_backend,embed_backend,trust_new,trust_old,trust_detail,rule,action,reason,
               features,candidates,changes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), new_claim,
             json.dumps(extracted, default=str), matched_memory, new_memory_id, similarity,
             nli_label, nli_score, nli_backend, embed_backend, trust_new, trust_old,
             json.dumps(trust_detail, default=str), rule, action.value, reason,
             json.dumps(features, default=str), json.dumps(candidates, default=str),
             json.dumps(changes, default=str)))
        self.conn.commit()
        return cur.lastrowid

    @staticmethod
    def _decision_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        for k in _JSON_COLS:
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d

    def get_decision(self, decision_id: int) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM decision_log WHERE decision_id=?", (decision_id,)).fetchone()
        return self._decision_row(r) if r else None

    def list_decisions(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM decision_log ORDER BY decision_id DESC LIMIT ?", (limit,))
        return [self._decision_row(r) for r in rows]

    def review_queue(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM decision_log WHERE action=? AND human_action IS NULL ORDER BY decision_id",
            (Action.FLAG_FOR_REVIEW.value,))
        return [self._decision_row(r) for r in rows]

    def mark_resolved(self, decision_id: int, human_action: str, note: str | None) -> None:
        self.conn.execute(
            "UPDATE decision_log SET human_action=?, resolved_at=?, resolved_note=? WHERE decision_id=?",
            (human_action, datetime.now(timezone.utc).isoformat(timespec="seconds"), note, decision_id))
        self.conn.commit()

    def training_rows(self) -> list[dict[str, Any]]:
        """Phase 2 raw material: features + the correct action (human-approved if available)."""
        out = []
        for d in reversed(self.list_decisions(100000)):
            out.append({**(d["features"] or {}), "rule": d["rule"], "system_action": d["action"],
                        "label": d["human_action"] or d["action"],
                        "human_reviewed": d["human_action"] is not None})
        return out
