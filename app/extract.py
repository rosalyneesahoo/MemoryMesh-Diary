"""Step 3: turn a sentence into a structured fact.

Path 1 (default, free, deterministic): patterns for the small demo world
        (servers / projects / employees).
Path 2 (optional): an LLM that must return JSON in the exact card shape.
Both paths are validated with Pydantic.  Anything missing or strange is NOT stored
silently - the caller sends it to review.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date

from pydantic import ValidationError

from .config import DEPARTMENTS, STATUS_WORDS
from .dates import find_dates
from .models import ExtractedFact

_SUBJECT = re.compile(r"\b(Server|Project|Employee|Service|Host)\s+([A-Z][A-Za-z0-9_-]*)")
_NAME = r"[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,2}"
_VERSION = r"\d+(?:\.\d+){1,2}"

_OS_NAMES = {"ubuntu": "Ubuntu", "debian": "Debian", "centos": "CentOS", "rhel": "RHEL",
             "fedora": "Fedora", "windows server": "Windows Server", "macos": "macOS"}
_OS = re.compile(r"\b(ubuntu|debian|centos|rhel|fedora|windows server|macos)\s*(\d+(?:\.\d+)*)?", re.I)

_DEPT_VERBS = (r"works?\s+in|moved(?:\s+back)?\s+to|transferred\s+to|supports?|joined|"
               r"assigned\s+to|is\s+in|belongs\s+to|is\s+part\s+of")
_DEPT = re.compile(rf"\b(?:{_DEPT_VERBS})\s+(?:the\s+)?({'|'.join(DEPARTMENTS)})\b", re.I)
_DEPT_CANON = {d.lower(): d for d in DEPARTMENTS}

_STATUS = re.compile(rf"\b({'|'.join(STATUS_WORDS)})\b", re.I)
_OWNER = [re.compile(rf"\bowned\s+by\s+({_NAME})"),
          re.compile(rf"\bowner\b.{{0,40}}?\bis\s+({_NAME})"),
          re.compile(rf"\bowner\s*:\s*({_NAME})")]
_CITY = rf"[A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+)?"
_LOC = [re.compile(rf"\b(?:located|hosted|based|situated)\s+(?:in|at)\s+({_CITY})"),
        re.compile(rf"\b(?:relocated|migrated|moved|shifted)\s+to\s+({_CITY})")]

_CONTEXT = re.compile(r"\b(production|prod|staging)\b|\b(?:in|on|for)\s+(?:the\s+)?(test|dev)\b", re.I)
_CONTEXT_CANON = {"prod": "production", "production": "production", "staging": "staging",
                  "test": "test", "dev": "dev"}

_TEMPORARY = re.compile(r"\btemporar(?:y|ily)\b|\bfor now\b|\binterim\b", re.I)
_HISTORICAL = re.compile(r"\b(previously|formerly|used to|until|till|ran|was running|had been|earlier|was in)\b", re.I)
_UPDATE = re.compile(r"\b(now|migrated|upgraded|downgraded|updated|changed|moved|relocated|switched|"
                     r"replaced|permanently|since)\b", re.I)
_CORRECTION = re.compile(r"\b(correction|corrected|typo|misspell\w*|spelling|should be|actually)\b", re.I)

_NEGATION = re.compile(r"\b(not|no longer|never|isn't|doesn't|don't|didn't|wasn't|aren't|won't|cannot|can't)\b", re.I)
_RELATIVE = re.compile(r"\b(yesterday|tomorrow|last\s+(?:week|month|year|quarter)|next\s+(?:week|month|year)|"
                       r"\d+\s+(?:days?|weeks?|months?|years?)\s+ago|recently)\b", re.I)

_HEDGE = re.compile(r"\b(might|maybe|perhaps|probably|possibly|i think|i guess|i heard|not sure|could|"
                    r"would|supposedly|apparently|if)\b", re.I)

_END_KW = re.compile(r"(until|till|through)\s*$", re.I)


@dataclass
class ExtractionResult:
    ok: bool
    fact: ExtractedFact | None = None
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _find_subject(text: str, known: list[str]) -> str | None:
    for k in sorted(known, key=len, reverse=True):          # known entities first (case-insensitive)
        if re.search(rf"\b{re.escape(k)}\b", text, re.I):
            return k
    m = _SUBJECT.search(text)
    return f"{m.group(1)} {m.group(2)}" if m else None


def _find_predicate_value(text: str, subject: str) -> tuple[str | None, str | None]:
    is_employee = subject.lower().startswith("employee")
    if is_employee:
        m = _DEPT.search(text)
        if m:
            return "department", _DEPT_CANON[m.group(1).lower()]
    if re.search(r"python", text, re.I):
        m = re.search(rf"python[^0-9]{{0,40}}({_VERSION})", text, re.I) or re.search(rf"\b({_VERSION})\b", text)
        return ("python_version", m.group(1)) if m else ("python_version", None)
    m = _OS.search(text)
    if m:
        name = _OS_NAMES[m.group(1).lower()]
        return "operating_system", f"{name} {m.group(2) or ''}".strip()
    for pat in _OWNER:
        m = pat.search(text)
        if m:
            return "owner", m.group(1)
    for pat in _LOC:
        m = pat.search(text)
        if m:
            return "location", m.group(1)
    m = _STATUS.search(text)
    if m:
        return "status", m.group(1).title()
    if not is_employee:
        m = _DEPT.search(text)
        if m:
            return "department", _DEPT_CANON[m.group(1).lower()]
    return None, None


def _assign_dates(text: str) -> tuple[date | None, date | None]:
    valid_from = valid_to = None
    for start, _end, d in find_dates(text):
        before = text[max(0, start - 14):start]
        if _END_KW.search(before):
            valid_to = valid_to or d
        else:
            valid_from = valid_from or d
    return valid_from, valid_to


def extract_pattern(text: str, known_subjects: list[str] | None = None) -> ExtractionResult:
    text = (text or "").strip()
    missing: list[str] = []
    subject = _find_subject(text, known_subjects or [])
    if not subject:
        return ExtractionResult(False, None, ["subject"], ["no known entity found in the sentence"])
    # Safety guards: refuse to GUESS. These go to human review instead of becoming wrong facts.
    if _NEGATION.search(text):
        return ExtractionResult(False, None, ["negation"], ["negated claims are not supported yet; rephrase as a positive fact"])
    if _RELATIVE.search(text) and not find_dates(text):
        return ExtractionResult(False, None, ["explicit_date"], ["relative date (e.g. 'yesterday'); give an explicit date"])
    if re.search(r"python", text, re.I) and _OS.search(text):
        return ExtractionResult(False, None, ["single_fact"], ["several facts in one sentence; send them separately"])
    if _HEDGE.search(text):
        return ExtractionResult(False, None, ["hedged"], ["hedged or hypothetical claim ('might', 'I think', 'if'); confirm first"])
    predicate, value = _find_predicate_value(text, subject)
    if predicate is None:
        missing.append("predicate")
    if value is None:
        missing.append("value")
    if missing:
        return ExtractionResult(False, None, missing, ["could not read the attribute/value"])

    return build_fact(text, subject, predicate, value)


def build_fact(text: str, subject: str, predicate: str, value: str, context: str | None = None) -> ExtractionResult:
    """Attach the shared time / scope / context flags to an extracted (subject, predicate, value)."""
    ctx = context
    if ctx is None:
        cm = _CONTEXT.search(text)
        if cm:
            ctx = _CONTEXT_CANON[(cm.group(1) or cm.group(2)).lower()]
    valid_from, valid_to = _assign_dates(text)
    try:
        fact = ExtractedFact(
            subject=subject, predicate=predicate, value=value.strip(" ."), context=ctx,
            scope="temporary" if _TEMPORARY.search(text) else "permanent",
            valid_from=valid_from, valid_to=valid_to,
            historical=bool(_HISTORICAL.search(text)),
            update_signal=bool(_UPDATE.search(text)),
            correction=bool(_CORRECTION.search(text)),
            raw_text=text)
    except ValidationError as e:                                  # never store raw strange output
        return ExtractionResult(False, None, ["validation"], [str(e)])
    return ExtractionResult(True, fact)


# ---- optional LLM path ------------------------------------------------------
_LLM_PROMPT = """Extract ONE fact from the sentence. Return ONLY a JSON object, no prose, with keys:
subject (string), predicate (one of python_version, operating_system, location, owner, status, department),
value (string), context (production|staging|test|dev|null), scope (permanent|temporary),
valid_from (YYYY-MM-DD|null), valid_to (YYYY-MM-DD|null), historical (bool), update_signal (bool),
correction (bool). If the sentence has no clear fact, return {{"error": "no_fact"}}.
Sentence: {text}"""


def extract_llm(text: str, model: str | None = None) -> ExtractionResult:
    """Optional. Needs `pip install anthropic` and ANTHROPIC_API_KEY in .env (set a spending limit!).
    NOT exercised by the test-suite - the offline tests use the pattern path."""
    try:
        import anthropic
    except ImportError:
        return ExtractionResult(False, None, ["llm_unavailable"], ["anthropic package not installed"])
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model or os.getenv("MEMORYMESH_LLM_MODEL", "claude-sonnet-5-5"),
        max_tokens=400, messages=[{"role": "user", "content": _LLM_PROMPT.format(text=text)}])
    raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        data = json.loads(raw)
        if "error" in data:
            return ExtractionResult(False, None, ["fact"], ["llm found no fact"])
        data["raw_text"] = text
        return ExtractionResult(True, ExtractedFact.model_validate(data))
    except (ValueError, ValidationError) as e:       # invalid JSON/shape -> review, never trust blindly
        return ExtractionResult(False, None, ["validation"], [f"LLM output rejected: {e}"])


def extract(text: str, known_subjects: list[str] | None = None, use_llm: bool = False) -> ExtractionResult:
    if use_llm:
        res = extract_llm(text)
        if res.ok:
            return res
    res = extract_pattern(text, known_subjects)
    if res.ok or {"negation", "explicit_date", "single_fact", "hedged"} & set(res.missing):
        return res                                  # safety guards are final; do not "rescue" them
    from .extract_generic import extract_generic   # second tier: wider vocabulary
    return extract_generic(text) if True else res
