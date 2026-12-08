"""Parse the seven hand-written story documents (.docx) into one normalised list of Story records.

Every document has its own layout and its own vocabulary for the answer, so each gets a small parser,
and every raw answer string is mapped to the project's action space by `canonical_label()`.
Nothing here uses ML. Run `python -m ml.build_dataset` to write data/stories/stories.jsonl.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

DOC_KEYS = {  # file stem -> short key used everywhere (splits, reports)
    "MemoryMesh_50_Kid_Stories": "kid",
    "MemoryMesh_50_Evaluation_Stories": "eval",
    "MemoryMesh-50-Stories": "dash50",
    "MemoryMesh_50_Short_Stories": "short",
    "MemoryMesh_50_Small_Memory_Stories": "small",
    "MemoryMesh_50_Stories": "table50",
    "New_Microsoft_Word_Document": "pairs",
}


@dataclass
class Story:
    doc: str
    story_id: str
    title: str = ""
    old: list[str] = field(default_factory=list)          # existing memories (free text)
    claim: str = ""
    claim_meta: str = ""                                  # "who said it / when" text (Kid doc)
    label_raw: str = ""
    label: str = ""                                       # canonical action
    why: str = ""
    category: str = ""                                    # the document's own grouping, if any
    split: str = ""                                       # "practice" / "hidden" when the doc defines one
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------------- docx -> blocks
def _blocks(path):
    d = docx.Document(str(path))
    out = []
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"):
            p = Paragraph(el, d)
            t = p.text.strip()
            if t:
                out.append(("P", p.style.name or "", t))
        elif el.tag.endswith("}tbl"):
            for r in Table(el, d).rows:
                seen, cells = set(), []
                for c in r.cells:
                    if id(c._tc) in seen:
                        continue
                    seen.add(id(c._tc))
                    cells.append(" ¶ ".join(p.text.strip() for p in c.paragraphs if p.text.strip()))
                out.append(("T", "", " || ".join(cells)))
    return out


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u2019", "'").replace("\u2018", "'")
                  .replace("\u201c", '"').replace("\u201d", '"')).strip()


# ---------------------------------------------------------------------------------- label mapping
# Canonical actions: REPLACE MODIFY COEXIST REJECT FLAG_FOR_REVIEW ADD_NEW LINK_SUPPORT
# Hand-reviewed exceptions where the document's own answer text says something different from its headline.
LABEL_OVERRIDES = {
    ("eval", "18"): ("REJECT", "headline says NO CHANGE but the claim is an expired vacation notice, not a duplicate"),
    ("eval", "20"): ("COEXIST", "headline says KEEP RESOLVED, but the body logs the old-version bug as history beside v4.2"),
}


def canonical_label(raw: str) -> str:
    """Map each document's own answer vocabulary onto the project's seven actions.

    The PRIMARY clause (text before the first ';') decides; later clauses only qualify it.
    Judgement calls (documented in the README):
      HOLD / VERIFY, KEEP OLD, KEEP CONFIRMED (weak/suspicious source, old memory stays) -> REJECT
      ASK A PERSON / ASK HUMAN / ESCALATE / HOLD & ASK                                    -> FLAG_FOR_REVIEW
      NO CHANGE / IGNORE (DUPLICATE) / REINFORCE / LINK                                    -> LINK_SUPPORT
      KEEP <x>; ADD <y>  (keep the rule/owner/usual, add an exception)                    -> COEXIST
    """
    r = re.sub(r"[\.:]+$", "", _clean(raw).upper())
    head, _, rest = (x.strip() for x in r.partition(";"))
    if re.search(r"HOLD\s*&|\bASK\b|ESCALAT|\bHUMAN\b|FLAG|CONFIRM WITH|CLARIF", head):
        return "FLAG_FOR_REVIEW"
    if re.search(r"^HOLD|VERIFY", head):
        return "REJECT"
    if head.startswith("KEEP"):
        if re.search(r"KEEP BOTH|LOG HISTORY", head) or "ADD" in rest:
            return "COEXIST"
        return "REJECT"
    if re.search(r"\bREJECT|DISCARD|IGNORE FOR CURRENT|DO NOT |PRESERVE|STRICTLY KEEP|^TRUST |RETAIN ", head):
        return "REJECT"
    if re.search(r"LINK|IGNORE \(DUPLICATE\)|REINFORCE|^IGNORE|DUPLICATE|NO CHANGE|SAME FACT", head):
        return "LINK_SUPPORT"
    if re.search(r"MODIFY|\bCORRECT\b|\bFIX\b", head) and "UPDATE" not in head:
        return "MODIFY"
    if re.search(r"COEXIST|APPEND|MERGE|SEPARATE|LABEL|TAG AS|ARCHIVE|ADD SKILL|HIERARCH|BY CONTEXT|"
                 r"SCHEDULE SCOPE|ADD BIOGRAPHICAL", head):
        return "COEXIST"
    if re.search(r"\bADD\b", head):
        return "ADD_NEW"
    if re.search(r"UPDATE|REPLACE|OVERWRITE|CLEAR ACTIVE|^SET |MARK |TRANSITION", head):
        return "REPLACE"
    return "UNKNOWN"


def finalize(stories: list["Story"]) -> list["Story"]:
    for s in stories:
        s.label = canonical_label(s.label_raw)
        key = (s.doc, s.story_id)
        if key in LABEL_OVERRIDES:
            s.label, s.extra["label_override"] = LABEL_OVERRIDES[key]
    return stories


# ---------------------------------------------------------------------------------- per-document parsers
def parse_kid(path) -> list[Story]:
    out, cur, mode = [], None, None
    for t, style, x in _blocks(path):
        if t == "P" and style.startswith("Heading 2"):
            m = re.match(r"^(\d+)\.\s+(.*)$", x)
            if m:
                cur = Story("kid", m.group(1), m.group(2)); out.append(cur); mode = None
                continue
        if cur is None:
            continue
        if x == "Old memories":
            mode = "old"; continue
        if x == "New claim":
            mode = "claim"; continue
        if x == "Five little questions":
            mode = None; continue
        if x.startswith("Who said it."):
            cur.extra["who"] = x[len("Who said it."):].strip(); mode = None; continue
        if x.startswith("When."):
            cur.extra["when"] = x[len("When."):].strip(); mode = None; continue
        m = re.match(r"^CORRECT MOVE\s+(.*)$", x)
        if m:
            cur.label_raw = m.group(1).strip(); mode = None; continue
        if x.startswith("Why this move."):
            cur.why = x[len("Why this move."):].strip(); continue
        if re.match(r"^[A-Za-z /]+\s+·\s+(Practice|Hidden test)$", x):
            cur.category = x.split("·")[0].strip()
            cur.split = "practice" if x.endswith("Practice") else "hidden"
            continue
        if mode == "old" and x.startswith("•"):
            cur.old.append(x.lstrip("• ").strip())
        elif mode == "claim" and not cur.claim:
            cur.claim = x
    for s in out:
        s.claim_meta = f"{s.extra.get('who', '')} | {s.extra.get('when', '')}"
    return out


def _numbered_heading(x):
    return re.match(r"^Story\s+0*(\d+)\s*[:·\-–]\s*(.*)$", x)


def parse_short(path) -> list[Story]:
    out, cur = [], None
    for t, style, x in _blocks(path):
        m = _numbered_heading(x) if style.startswith("Heading") else None
        if m:
            cur = Story("short", m.group(1), m.group(2)); out.append(cur); continue
        if cur is None:
            continue
        for key, attr in (("OLD MEMORY", "old"), ("NEW CLAIM", "claim"), ("MEMORYMESH’S ANSWER", "label_raw"),
                          ("MEMORYMESH'S ANSWER", "label_raw"), ("WHY", "why")):
            if x.startswith(key):
                val = x[len(key):].strip()
                cur.old.append(val) if attr == "old" else setattr(cur, attr, val)
                break
    return out


def parse_small(path) -> list[Story]:
    out, cur, cat = [], None, ""
    for t, style, x in _blocks(path):
        if style.startswith("Heading 1"):
            cat = x
        if style.startswith("Heading 2") and re.match(r"^Story\s+\d+", x):
            cur = Story("small", re.search(r"\d+", x).group(0), category=cat); out.append(cur); continue
        if cur is None:
            continue
        if x.startswith("Old memories:"):
            cur.old.append(x.split(":", 1)[1].strip())
        elif x.startswith("New claim:"):
            cur.claim = x.split(":", 1)[1].strip()
        elif x.startswith("Correct answer:"):
            head, _, rest = x.split(":", 1)[1].strip().partition(":")
            cur.label_raw, cur.why = head.strip(), rest.strip()
    return out


def parse_table50(path) -> list[Story]:
    out, cur = [], None
    for t, style, x in _blocks(path):
        if t == "P" and style.startswith("Heading 2"):
            m = _numbered_heading(x)
            if m:
                cur = Story("table50", m.group(1), m.group(2)); out.append(cur)
            continue
        if cur is None or t != "T" or " || " not in x:
            continue
        k, v = x.split(" || ", 1)
        if k.startswith("Old memories"):
            cur.old.extend(i.strip() for i in v.split(" ¶ ") if i.strip())
        elif k.startswith("New claim"):
            cur.claim = v
        elif k.startswith("Correct answer"):
            cur.label_raw = v
        elif k.startswith("Why"):
            cur.why = v
    return out


def parse_dash50(path) -> list[Story]:
    out, cur, mode = [], None, None
    for t, style, x in _blocks(path):
        if t == "P" and style.startswith("Heading 2"):
            m = _numbered_heading(x)
            if m:
                cur = Story("dash50", m.group(1), m.group(2)); out.append(cur); mode = None
            continue
        if cur is None:
            continue
        if t == "P" and x == "Old memories":
            mode = "old"; continue
        if t == "P" and x == "New claim":
            mode = "claim"; continue
        if t == "P" and style.startswith("List") and mode == "old":
            cur.old.append(x); continue
        if t == "P" and style.startswith("List") and mode == "claim":
            cur.claim = x; continue
        if t == "T" and x.startswith("Correct answer:"):
            body = x[len("Correct answer:"):]
            parts = [p.strip() for p in body.split("¶")]
            cur.label_raw = parts[0]
            for p in parts[1:]:
                if p.startswith("Notebook now says:"):
                    cur.extra["now"] = p.split(":", 1)[1].strip()
                elif p.startswith("Why:"):
                    cur.why = p.split(":", 1)[1].strip()
    return out


def parse_eval(path) -> list[Story]:
    out, cat = [], ""
    for t, style, x in _blocks(path):
        m = re.match(r"^Category\s+\d+:\s*(.*)$", x)
        if t == "P" and m:
            cat = m.group(1); continue
        parts = x.split(" || ")
        if t == "T" and len(parts) == 4 and parts[0].isdigit():
            scen, claim, truth = parts[1], parts[2], parts[3]
            bits = [b.strip() for b in re.split(r"\s*•\s*", scen) if b.strip()]
            title = bits[0] if bits else ""
            head, _, why = truth.partition(" — ")
            s = Story("eval", parts[0], title, bits[1:], claim=claim, label_raw=head.strip(),
                      why=why.strip(), category=cat)
            out.append(s)
    return out


def parse_pairs(path) -> list[Story]:
    out, section, n = [], "", 0
    for t, style, x in _blocks(path):
        m = re.match(r"^Old:\s*(.*?)\s*New:\s*(.*?)\s*Correct:\s*(.*?)\.?\s*Why:\s*(.*)$", x)
        if m:
            n += 1
            s = Story("pairs", str(n), category=section, old=[m.group(1)], claim=m.group(2),
                      label_raw=m.group(3).strip(" ."), why=m.group(4))
            out.append(s)
        elif t == "P" and len(x) < 60:
            section = x
    return out


PARSERS = {"kid": parse_kid, "eval": parse_eval, "dash50": parse_dash50, "short": parse_short,
           "small": parse_small, "table50": parse_table50, "pairs": parse_pairs}


def parse_all(raw_dir: str | Path) -> list[Story]:
    raw_dir, stories = Path(raw_dir), []
    for stem, key in DOC_KEYS.items():
        p = raw_dir / f"{stem}.docx"
        if p.exists():
            stories.extend(PARSERS[key](p))
    return finalize(stories)
