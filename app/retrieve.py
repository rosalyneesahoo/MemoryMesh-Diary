"""Step 9: answer questions with the RIGHT card for the question's entity, attribute, time and context.

Structured filter first (the as-of query), embedding rank only to order leftovers.
The answer text is built from retrieved cards only - nothing is invented.
"""
from __future__ import annotations

import re
from datetime import date

from .dates import find_dates
from .models import Answer, MemoryCard, Status
from .timelogic import as_of

_PRED_WORDS = [
    ("python_version", r"python"),
    ("operating_system", r"operating system|\bos\b|ubuntu|debian|windows|centos"),
    ("owner", r"\bowner|\bowns?\b|owned"),
    ("department", r"department|\bwork(s|ing)?\b|\bteam\b"),
    ("status", r"status|state of"),
    ("location", r"location|located|where|hosted"),
]
_PHRASE = {"python_version": "Python version", "operating_system": "operating system", "location": "location",
           "owner": "owner", "status": "status", "department": "department"}
_PREVIOUS = re.compile(r"\b(before|previous(ly)?|prior|used to|earlier|old(er)?|last)\b", re.I)
_HISTORY = re.compile(r"\b(history|all versions|timeline|every)\b", re.I)
_CTX = re.compile(r"\b(production|prod|staging)\b|\b(?:in|on)\s+(test|dev)\b", re.I)
_CTX_CANON = {"prod": "production"}


def _interpret(q: str, subjects: list[str], now: date) -> dict:
    subject = next((s for s in sorted(subjects, key=len, reverse=True)
                    if re.search(rf"\b{re.escape(s)}\b", q, re.I)), None)
    predicate = None
    for p, pat in _PRED_WORDS:
        if re.search(pat, q, re.I):
            predicate = p
            break
    if subject and subject.lower().startswith("employee") and predicate == "location":
        predicate = "department"
    dates = find_dates(q)
    cm = _CTX.search(q)
    ctx = (cm.group(1) or cm.group(2)).lower() if cm else None
    mode, day = "now", now
    if dates:
        mode, day = "as_of", dates[0][2]
    elif _HISTORY.search(q):
        mode = "history"
    elif _PREVIOUS.search(q):
        mode = "previous"
    return {"subject": subject, "predicate": predicate, "mode": mode, "as_of": day.isoformat(),
            "context": _CTX_CANON.get(ctx, ctx)}


def _describe(c: MemoryCard) -> str:
    span = f"{c.valid_from or 'unknown start'} to {c.valid_to or 'present'}"
    ev = f", {c.source.evidence}" if c.source.evidence else ""
    return (f"{c.sentence()[:-1]} (valid {span}; source: {c.source.source_id or c.source.source_type.value}"
            f"{ev}; confidence {c.confidence:.2f})")


def answer_question(store, embedder, question: str, now: date) -> Answer:
    it = _interpret(question, store.subjects(), now)
    if not it["subject"]:
        return Answer(question=question, interpretation=it, text="I have no memory about that entity.")
    cards = store.cards_for_subject(it["subject"])
    if it["predicate"]:
        cards = [c for c in cards if c.predicate == it["predicate"]]
    if it["context"]:
        cards = [c for c in cards if c.context in (None, it["context"])]
    notes: list[str] = []
    pending = [c for c in cards if c.status in (Status.PENDING_REVIEW, Status.DISPUTED)]
    if pending:
        notes.append("A conflicting claim is waiting for human review: "
                     + "; ".join(f"{c.value} ({c.memory_id})" for c in pending))
    day = date.fromisoformat(it["as_of"])
    if it["mode"] in ("now", "as_of"):
        hits = as_of(cards, day)
        lead = "Currently" if it["mode"] == "now" else f"As of {day}"
    elif it["mode"] == "previous":
        perm = [c for c in cards if c.status == Status.HISTORICAL and c.scope == "permanent" and c.valid_to]
        perm.sort(key=lambda c: c.valid_to, reverse=True)
        hits, lead = perm[:1], "Before the latest change"
    else:
        hits, lead = sorted([c for c in cards if c.status in (Status.CURRENT, Status.HISTORICAL)],
                            key=lambda c: c.valid_from or date.min), "History"
    if len(hits) > 1 and it["mode"] != "history" and not it["predicate"]:
        v = embedder.encode([question] + [c.sentence() for c in hits])
        hits = [h for _, h in sorted(zip((-(v[1:] @ v[0])).tolist(), hits), key=lambda x: x[0])]
    if not hits:
        return Answer(question=question, interpretation=it, notes=notes,
                      text="I have no accepted memory that answers this for that time/context.")
    body = "; ".join(_describe(c) + (" [temporary]" if c.scope == "temporary" else "") for c in hits)
    text = f"{lead}: {body}." + ("".join(f" Note: {n}" for n in notes))
    conf = min(c.confidence for c in hits)
    return Answer(question=question, interpretation=it, text=text, values=[c.value for c in hits],
                  cards=hits, notes=notes, confidence=conf)
