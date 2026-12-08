"""Second-tier extractor: wider (but still closed) vocabulary for servers, projects, people and teams.

Used only when the first-tier pattern extractor cannot read a sentence.  Still deterministic and still
refuses to guess: anything it cannot map to (subject, attribute, value) goes to the review queue.
For truly open-ended text use the optional LLM path (`extract_llm`).
"""
from __future__ import annotations

import re

from .extract import ExtractionResult, build_fact

_THING = r"(?:Server|Project|Service|Host)\s+[A-Z][A-Za-z0-9_-]*"
_PERSON = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+"
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"
_CTX = r"(?:production|staging)"
_SIZE = r"\d+(?:\.\d+)?\s?(?:GB|TB|MB)"
_DBS = r"PostgreSQL|MySQL|MongoDB|Redis|SQLite|Oracle|MariaDB"
_CITY = r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)?"
_ROLE = r"(?:primary|backup)\s+node|(?:production|staging)\s+site"


def _m(rx, text):
    return re.search(rx, text)


def extract_generic(text: str) -> ExtractionResult:
    t = re.sub(r"^Change ticket #\d+:\s*", "", text.strip())
    thing = _m(rf"({_THING})", t)
    ctx = _m(rf"\b({_CTX})\b", t)
    ctx = ctx.group(1) if ctx else None

    def ok(subject, pred, value, context=None):
        return build_fact(t, subject, pred, value, context if context is not None else ctx)

    # ---- ownership ("X owns Y", "Y is owned by X", "the owner of Y is X", "X owns <role> decisions for Y")
    m = _m(rf"({_PERSON}) owns (product|engineering) decisions for ({_THING})", t)
    if m:
        return ok(m.group(3), "owner", m.group(1), f"{m.group(2)} decisions")
    for rx, (vi, si) in ((rf"({_PERSON}) (?:now )?owns (?:{_CTX} )?({_THING})", (1, 2)),
                         (rf"({_PERSON}) is (?:now )?the owner of (?:{_CTX} )?({_THING})", (1, 2)),
                         (rf"({_THING}) is owned by (?:former intern )?({_PERSON})", (2, 1)),
                         (rf"owner of (?:{_CTX} )?({_THING}) is ({_NAME})", (2, 1))):
        m = _m(rx, t)
        if m:
            return ok(m.group(si), "owner", m.group(vi))
    # ---- hardware
    m = _m(rf"({_THING}) (?:now )?has ({_SIZE}) of RAM", t) or _m(rf"Memory on ({_THING}) is ({_SIZE})", t)
    if m:
        return ok(m.group(1), "ram", m.group(2).replace(" ", ""))
    m = _m(rf"({_THING})'s (boot|backup|data) disk (?:was expanded to |is )({_SIZE})", t)
    if m:
        return ok(m.group(1), f"{m.group(2)}_disk", m.group(3).replace(" ", ""))
    m = _m(rf"({_THING})'s (?:full )?hostname is ([\w.\-]+)", t)
    if m:
        return ok(m.group(1), "hostname", m.group(2).rstrip("."))
    m = _m(rf"database on ({_THING}) is named (\w+)", t)
    if m:
        return ok(m.group(1), "database_name", m.group(2))
    m = _m(rf"({_THING}) (?:in {_CTX} )?(?:now )?runs ({_DBS})\s*(\d+(?:\.\d+)*)?", t) or \
        _m(rf"({_THING})'s (?:{_CTX} )?database is ({_DBS})()", t)
    if m:
        return ok(m.group(1), "database", f"{m.group(2)} {m.group(3)}".strip())
    m = _m(rf"({_THING}) is built with ([\w.]+)", t)
    if m:
        return ok(m.group(1), "tech_stack", m.group(2).rstrip("."))
    m = _m(rf"The ([a-z]+) project is (?:stored under the name|named) (\w+)", t) or \
        _m(rf"The ([a-z]+) project name is spelled (\w+)", t)
    if m:
        return ok(f"{m.group(1)} project", "name", m.group(2))
    # ---- location (datacentre / site / node)
    role = _m(rf"({_ROLE})", t)
    role = role.group(1) if role else None
    for rx in (rf"({_THING})(?:'s (?:{_ROLE}))?(?:, in {_CTX},)? (?:is|stands|was|has moved|moved)(?: in| to)? (?:the )?({_CITY})(?: datacenter)?",
               rf"datacenter for ({_THING}) is ({_CITY})",
               rf"({_THING})'s location is (?:written as )?({_CITY})"):
        m = _m(rx, t)
        if m and m.group(2) not in ("Active", "Maintenance", "Stopped", "Live"):
            c = role or ctx
            return ok(m.group(1), "location", m.group(2), c)
    # ---- status
    m = _m(rf"({_THING}) (?:now )?(?:has status|is) (Active|Stopped|Live|Maintenance|In Development|Launched|Archived)"
           rf"(?: (during|outside) scheduled test windows)?", t, ) or \
        _m(rf"({_THING}) is (live|active|stopped)\b", t)
    if m:
        scope = f"{m.group(3)} test windows" if m.lastindex and m.lastindex >= 3 and m.group(3) else None
        return ok(m.group(1), "status", m.group(2).title(), scope)
    # ---- people: team / workplace
    m = _m(rf"({_PERSON}) (?:works in|is temporarily helping|joined) the ([A-Z][a-z]+) team", t)
    if m:
        return ok(m.group(1), "team", m.group(2))
    m = _m(rf"({_PERSON}) (?:also has a (Friday desk)|works) at the ({_CITY}) office", t)
    if m:
        return ok(m.group(1), "workplace", m.group(3), m.group(2))
    return ExtractionResult(False, None, ["predicate", "value"], ["no known pattern matched"])
