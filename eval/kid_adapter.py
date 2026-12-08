"""Turn a parsed Kid story (free-text old memories + who/when metadata) into pipeline calls."""
from __future__ import annotations

import re
from datetime import date, timedelta

from app.dates import find_dates

_SRC_RULES = [  # (regex, source_type) - first match wins
    (r"outdated (document|page|wiki)|dusty", "outdated_document"),
    (r"unknown person|stranger", "unknown_user"),
    (r"known teammate|hr manager", "known_user"),
    (r"verified admin", "verified_admin"),
    (r"internal|hr record|facilities log|runbook|inventory export|release database|database|change database", "internal_database"),
]
_STRIP = re.compile(r"\s*(Verified admin [A-Z]\w+ said so|The internal database says so|The HR record says so|"
                    r"Known teammate [A-Z]\w+(?: [A-Z]\w+)? (?:said so|wrote (?:it|that))|"
                    r"Internal inventory export \w+ says so|Verified admin [A-Z]\w+ said so on [^.]*)"
                    r"(?:, (?:with|after) [^.]*)?\.", re.I)


def source_type_of(text: str) -> str:
    for rx, st in _SRC_RULES:
        if re.search(rx, text, re.I):
            return st
    return "unknown_user"


def _first_date(text: str):
    d = find_dates(text)
    return d[0][2] if d else None


def parse_old(line: str, fallback: date):
    """-> (sentence, source_type, valid_from)"""
    sents = re.split(r"(?<=[.!?])\s+", line.strip())
    main = [sents[0]]
    for s in sents[1:]:                                   # keep continuation only if it is not provenance/date talk
        if re.search(r"said so|says so|wrote|True from|Still true|Dated|No ticket|ticket|The card has", s, re.I):
            break
        main.append(s)
    sentence = " ".join(main)
    src = source_type_of(line)
    vf = None
    m = re.search(r"True from (.+?) until", line)
    if m:
        vf = _first_date(m.group(1))
    elif re.search(r"(wrote (?:it|that) on|said so on|Dated) ", line):
        vf = _first_date(line)
    return sentence, src, vf or fallback


def parse_claim(story: dict):
    """-> dict(text, source_type, evidence, valid_from, valid_to, recorded_at)"""
    who, when = story["extra"].get("who", ""), story["extra"].get("when", "")
    ev = re.search(r"((?:change |move |handover |release )?(?:ticket|note) #\d+)", who, re.I)
    ds = [d for _, _, d in find_dates(when)]
    heard = re.search(r"heard about it on (.+?)\.?$", when)
    rec = _first_date(heard.group(1)) if heard else None
    vf = ds[0] if ds else None
    vt = ds[1] if len(ds) > 1 and "until" in when and not heard else None
    if heard and len(ds) >= 3:
        vt = ds[1]
    return {"text": re.sub(r"^Change ticket #\d+:\s*", "", story["claim"]), "source_type": source_type_of(who),
            "evidence": ev.group(1) if ev else None, "valid_from": vf, "valid_to": vt, "recorded_at": rec or vf}


def run_story(story: dict, mesh_factory):
    cl = parse_claim(story)
    base = cl["valid_from"] or date(2026, 12, 1)
    olds = [parse_old(o, base - timedelta(days=400)) for o in story["old"]]
    mesh = mesh_factory(cl["recorded_at"] or base)
    for sentence, src, vf in olds:                        # seed the notebook with what it already knows
        mesh.ingest(sentence, src, recorded_at=vf, valid_from=vf)
    res = mesh.ingest(cl["text"], cl["source_type"], evidence=cl["evidence"], recorded_at=cl["recorded_at"],
                      valid_from=cl["valid_from"], valid_to=cl["valid_to"])
    return res
