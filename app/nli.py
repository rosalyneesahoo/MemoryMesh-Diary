"""Step 5: the referee.  entailment (agree) / contradiction (disagree) / neutral (unrelated).

Real: DeBERTa NLI via Hugging Face Transformers.
Fallback: a crude rule-based stand-in so the whole system runs offline. It is NOT a substitute
for the real model - measure the real one on your own test pairs (Guide 2, Step 5).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from . import config

log = logging.getLogger("memorymesh.nli")


@dataclass
class NLIResult:
    label: str                       # entailment | contradiction | neutral
    entailment: float
    neutral: float
    contradiction: float
    backend: str = ""

    @property
    def score(self) -> float:
        return max(self.entailment, self.neutral, self.contradiction)

    def scores(self) -> dict[str, float]:
        return {"entailment": round(self.entailment, 4), "neutral": round(self.neutral, 4),
                "contradiction": round(self.contradiction, 4)}


def _result(label: str, p: float, backend: str) -> NLIResult:
    rest = (1 - p) / 2
    return NLIResult(label, *( (p, rest, rest) if label == "entailment" else
                               (rest, rest, p) if label == "contradiction" else (rest, p, rest)), backend)


_TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


class RuleNLI:
    name = "rule-based-fallback"

    def predict(self, premise: str, hypothesis: str) -> NLIResult:
        tp, th = set(_TOK.findall(premise.lower())), set(_TOK.findall(hypothesis.lower()))
        if tp == th:
            return _result("entailment", 0.95, self.name)
        num_p = {t for t in tp if any(c.isdigit() for c in t)}
        num_h = {t for t in th if any(c.isdigit() for c in t)}
        overlap = len(tp & th) / max(1, len(tp | th))
        if num_p and num_h and num_p != num_h and overlap >= 0.3:
            only_p, only_h = num_p - num_h, num_h - num_p
            # version relationship: "3.12.4" makes "3.12" true, not the other way round
            if only_p and only_h and all(any(p.startswith(h + ".") for p in only_p) for h in only_h):
                return _result("entailment", 0.80, self.name)
            if only_p and only_h and all(any(h.startswith(p + ".") for h in only_h) for p in only_p):
                return _result("neutral", 0.70, self.name)
            return _result("contradiction", 0.90, self.name)
        if overlap < 0.3:
            return _result("neutral", 0.80, self.name)
        if tp <= th or th <= tp:
            return _result("entailment", 0.60, self.name)
        return _result("contradiction", 0.60, self.name)


class DebertaNLI:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.name = f"nli:{model_name}"
        self.idx = {}
        for i, lab in self.model.config.id2label.items():
            l = lab.lower()
            key = "entailment" if "entail" in l else "contradiction" if "contra" in l else "neutral"
            self.idx[key] = int(i)

    def predict(self, premise: str, hypothesis: str) -> NLIResult:
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(**enc).logits[0], dim=-1).tolist()
        e, n, c = p[self.idx["entailment"]], p[self.idx["neutral"]], p[self.idx["contradiction"]]
        label = max((("entailment", e), ("neutral", n), ("contradiction", c)), key=lambda x: x[1])[0]
        return NLIResult(label, e, n, c, self.name)


_cached = None


def get_nli(force: str | None = None):
    global _cached
    mode = force or config.BACKEND
    if _cached is not None and force is None:
        return _cached
    nli = None
    if mode in ("auto", "real"):
        try:
            nli = DebertaNLI(config.NLI_MODEL)
        except Exception as e:                               # noqa: BLE001
            if mode == "real":
                raise
            log.warning("DeBERTa NLI unavailable (%s); using crude rule-based fallback.", e)
    if nli is None:
        nli = RuleNLI()
    if force is None:
        _cached = nli
    return nli
