"""Step 1: the memory card, plus the small enums and result objects around it."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Action(str, Enum):
    # The five moves from the guide ...
    REPLACE = "REPLACE"
    MODIFY = "MODIFY"
    COEXIST = "COEXIST"
    REJECT = "REJECT"
    FLAG_FOR_REVIEW = "FLAG_FOR_REVIEW"
    # ... plus two bookkeeping outcomes the guide's rule table needs:
    ADD_NEW = "ADD_NEW"            # nothing related exists yet
    LINK_SUPPORT = "LINK_SUPPORT"  # duplicate / paraphrase: link as "supports", no new card


class Status(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    DISPUTED = "disputed"
    REJECTED = "rejected"
    PENDING_REVIEW = "pending_review"


class SourceType(str, Enum):
    VERIFIED_ADMIN = "verified_admin"
    INTERNAL_DATABASE = "internal_database"
    KNOWN_USER = "known_user"
    UNKNOWN_USER = "unknown_user"
    OUTDATED_DOCUMENT = "outdated_document"


_ALIASES = {
    "verified admin": SourceType.VERIFIED_ADMIN, "admin": SourceType.VERIFIED_ADMIN,
    "verified administrator": SourceType.VERIFIED_ADMIN,
    "internal database": SourceType.INTERNAL_DATABASE, "database": SourceType.INTERNAL_DATABASE,
    "internal db": SourceType.INTERNAL_DATABASE,
    "known user": SourceType.KNOWN_USER, "user": SourceType.KNOWN_USER,
    "hr manager": SourceType.KNOWN_USER,
    "unknown user": SourceType.UNKNOWN_USER, "unknown": SourceType.UNKNOWN_USER,
    "outdated document": SourceType.OUTDATED_DOCUMENT, "old document": SourceType.OUTDATED_DOCUMENT,
    "outdated doc": SourceType.OUTDATED_DOCUMENT,
}


def parse_source_type(value: Any) -> SourceType:
    if isinstance(value, SourceType):
        return value
    key = str(value).strip().lower().replace("_", " ")
    if key in _ALIASES:
        return _ALIASES[key]
    try:
        return SourceType(str(value).strip().lower().replace(" ", "_"))
    except ValueError:
        # Unrecognised provenance is treated as the least-trusted live source, never as trusted.
        return SourceType.UNKNOWN_USER


class Source(BaseModel):
    source_type: SourceType
    source_id: str | None = None      # e.g. "admin_ravi"
    evidence: str | None = None       # e.g. "ticket #482"
    text: str | None = None           # the original sentence


class Link(BaseModel):
    type: str      # supersedes | superseded_by | contradicts | supports | coexists_with | absorbed_into ...
    target: str    # memory_id
    note: str | None = None


class Corroboration(BaseModel):
    source_type: SourceType
    source_id: str | None = None
    recorded_at: date
    trust: float


_PHRASE = {
    "python_version": "runs Python",
    "operating_system": "runs",
    "location": "is located in",
    "owner": "is owned by",
    "status": "has status",
    "department": "works in",
}


def render_sentence(subject: str, predicate: str, value: str,
                    context: str | None = None, scope: str = "permanent") -> str:
    """Canonical sentence for a fact. Used for embeddings and NLI so both sides use the same wording."""
    verb = _PHRASE.get(predicate, f"has {predicate.replace('_', ' ')}")
    if scope == "temporary":
        verb = "temporarily " + verb
    s = f"{subject} {verb} {value}"
    if context:
        s += f" ({context})"
    return s + "."


class MemoryCard(BaseModel):
    memory_id: str | None = None
    subject: str
    predicate: str
    value: str
    context: str | None = None
    scope: Literal["permanent", "temporary"] = "permanent"
    valid_from: date | None = None      # None = start unknown
    valid_to: date | None = None        # None = still true
    recorded_at: date
    source: Source
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_method: str = "base_trust"
    confidence_detail: dict[str, Any] = Field(default_factory=dict)
    status: Status = Status.CURRENT
    links: list[Link] = Field(default_factory=list)
    corroborations: list[Corroboration] = Field(default_factory=list)

    @field_validator("subject", "predicate", "value")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @model_validator(mode="after")
    def _interval_ok(self):
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ValueError("valid_to must not be before valid_from")
        return self

    def sentence(self) -> str:
        return render_sentence(self.subject, self.predicate, self.value, self.context, self.scope)

    def source_ids(self) -> set[str]:
        ids = {self.source.source_id or self.source.source_type.value}
        ids |= {c.source_id or c.source_type.value for c in self.corroborations}
        return ids


class ExtractedFact(BaseModel):
    """What the extractor pulls out of a sentence, before a card exists."""
    subject: str
    predicate: str
    value: str
    context: str | None = None
    scope: Literal["permanent", "temporary"] = "permanent"
    valid_from: date | None = None
    valid_to: date | None = None
    historical: bool = False      # "previously", "used to", "until ..."
    update_signal: bool = False   # "now", "migrated", "upgraded" ...
    correction: bool = False      # "correction:", "typo", "should be"
    has_evidence: bool = False    # a ticket / document reference came with the claim (set by the pipeline)
    raw_text: str = ""

    def sentence(self) -> str:
        return render_sentence(self.subject, self.predicate, self.value, self.context, self.scope)


class Decision(BaseModel):
    action: Action
    rule: str
    reason: str
    target: str | None = None                    # memory_id the action applies to
    features: dict[str, Any] = Field(default_factory=dict)
    changes: dict[str, Any] = Field(default_factory=dict)   # e.g. {"value": ["3.12", "3.12.4"]}


class IngestResult(BaseModel):
    action: Action
    rule: str
    reason: str
    decision_id: int
    card: MemoryCard | None = None        # the new/affected card (None for LINK_SUPPORT on duplicates)
    matched: MemoryCard | None = None     # the existing card it was compared with
    extracted: ExtractedFact | None = None
    similarity: float | None = None
    nli_label: str | None = None
    nli_scores: dict[str, float] | None = None
    trust: float | None = None
    trust_detail: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, Any] = Field(default_factory=dict)
    changes: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    question: str
    interpretation: dict[str, Any]
    text: str
    values: list[str] = Field(default_factory=list)
    cards: list[MemoryCard] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    confidence: float | None = None
