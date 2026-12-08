"""Phase 2: a generic, domain-free feature extractor for (existing memories, new claim) pairs.

It turns free text into the features the guide lists for the learned decision model:
similarity, NLI scores, source trust, evidence strength, age/time, context match - plus interpretable
cues for hedging, stakes, duplicates and typos.  Every feature is a plain number, so Decision Tree /
Random Forest / XGBoost / SHAP all work on it, and so does a human reading the result.

HONESTY NOTE: the cue vocabularies below were written after reading the seven story documents, so scores
measured on those documents are NOT a clean out-of-distribution test.  Score new stories to find out.
"""
from __future__ import annotations

import math
import re
from datetime import date
from difflib import SequenceMatcher

import numpy as np

from .dates import find_dates

# ------------------------------------------------------------------------------ source trust from text
_SOURCE_TIERS = [   # (name, trust, regex) - first match wins, ordered from weakest to strongest
    ("satire_or_spoof", 0.05, r"satire|parody|joke|spoof|phishing|fake|\bbogus\b|suspicious|bank-security|trampoline"),
    ("rumour", 0.15, r"rumou?r|gossip|anonymous|\bunverified\b|viral|forward\b|forum post|random forum|hearsay|"
                     r"\bheard\b|secondhand|\bguess|speculat|\bbot snippet|ungrounded|someone said|neighbou?r text|"
                     r"coworker guess|\bblog\b|stranger"),
    ("unknown", 0.30, r"unknown|\bunnamed\b|no ticket|no proof|outdated|dusty|old wiki|wiki page|former intern|"
                      r"stale|not sure|nobody"),
    ("casual", 0.50, r"\bchat\b|\btweet\b|casual|slack message|\btext message|\bsticky note|note scan|undated"),
    ("known_person", 0.60, r"known teammate|teammate|colleague|friend|classmate|neighbou?r|cousin|brother|sister|"
                           r"wife|husband|coworker|vendor"),
    ("self", 0.80, r"himself|herself|themselves|myself|\(told by|\(\w+, (?:19|20)\d\d\)"),
    ("official", 0.90, r"verified|official|\bhr\b|record|system|database|registry|gazette|ticket|signed|contract|"
                       r"certificate|press release|passport|payroll|directory|release note|billing|stripe|\bapi\b|"
                       r"telemetry|sensor|ledger|calendar owner|\bowner\b|parent|doctor|dermatolog|clinic|referee|"
                       r"coach|teacher|admin|inventory|facilities|runbook|log\b|schedule|website|webhook|"
                       r"announcement|notice|audit|manager"),
]
_TIER_RES = [(n, t, re.compile(rx, re.I)) for n, t, rx in _SOURCE_TIERS]
_FIRST_PERSON = re.compile(r"[\"'“‘]\s*(i|i'm|i've|we|my|our)\b|\bsays?,?\s+[\"'“‘]?(i|we)\b|\bi\b.{0,12}\bsaid\b", re.I)


def source_tier(text: str) -> tuple[str, float]:
    """Heuristic: how trustworthy does the SOURCE described in this text sound?  (name, trust 0..1)"""
    for name, trust, rx in _TIER_RES:
        if rx.search(text or ""):
            return name, trust
    return "none", 0.55


# ------------------------------------------------------------------------------ cue lexicons
def _rx(words: str):
    return re.compile(words, re.I)


CUES = {
    "update":   _rx(r"\b(now|moved|move|switched|promoted|joined|changed|upgraded|downgraded|became|become|replaced|"
                    r"appointed|renamed|new|effective|migrated|relocated|transferred|expanded|launched|passed|"
                    r"rotated|adopted|bought|sold|started|got married|graduated|permanently|instead|no longer)\b"),
    "past":     _rx(r"\b(used to|formerly|previously|was|were|had|grew up|ago|earlier|originally|until|lived|"
                    r"worked|studied|taught|old letter|scanned|archived|legacy|dated|delayed|late|expired|"
                    r"from \d{4} to|in (19|20)\d\d|replay|classic)\b"),
    "addition": _rx(r"\b(also|another|second|additional|added|too|plus|both|extra|as well|alongside|in addition|"
                    r"backup|secondary|new (entry|member|card)|appended)\b"),
    "scope":    _rx(r"\b(temporar\w+|for (a|\d+)[\w -]*(day|week|month|hour)s?|this week|today only|vacation|trip|"
                    r"conference|holiday|weekend|sundays?|fridays?|mondays?|workdays?|weekdays?|at work|at home|"
                    r"work phone|personal|office|home|staging|production|test|dev|primary|backup|during|outside|"
                    r"on-call|season|summer|winter)\b"),
    "hedge":    _rx(r"\b(might|maybe|perhaps|probably|possibly|i think|i guess|i heard|not sure|seems|apparently|"
                    r"supposedly|could|would|if |unclear|rumou?r|someone said|looks like|pretty sure|doesn't think)\b"),
    "negation": _rx(r"\b(not|no longer|never|isn't|doesn't|don't|didn't|wasn't|n't|without|none)\b"),
    "high_stakes": _rx(r"\b(allerg\w*|medic\w*|diagnos\w*|dose|surgery|fracture|salary|payroll|bank|balance|password|"
                       r"secret|security|legal|contract|lease|passport|citizenship|safety|emergency|insurance|"
                       r"termination|account|card|shut ?down|delete|production)\b"),
    "relative_time": _rx(r"\b(yesterday|tomorrow|last (week|month|year)|next (week|month|year|thursday|monday|friday)|"
                         r"this (week|monday|friday)|ago|soon|recently|today|tonight)\b"),
    "vague":    _rx(r"\b(somehow|something|someone|somewhere|unknown|unclear|not say|no (version|setting|ticket|proof|detail)|"
                    r"does not say|doesn't say|without)\b"),
    "other_person": _rx(r"\b('s|his|her|their) (cousin|brother|sister|wife|husband|friend|mother|father|son|daughter|"
                        r"neighbou?r|colleague|team|boss|parents?)\b|\bcousin|\bbrother|\bsister|\bwife|\bhusband"),
    "evidence": _rx(r"\b(ticket|#\d+|record|certificate|signed|contract|official|release note|log|receipt|passport|"
                    r"press release|document|statement|invoice|scan|metadata|report)\b"),
    "sarcasm":  _rx(r"\*[a-z]+\*|\boh great\b|\byeah right\b|\bsure\b.*!|so smoothly"),
    "correction": _rx(r"\b(correction|corrected|typo|misspell\w*|spelling|should be|actually|full name|spelled|"
                      r"detail added|completes|missing)\b"),
}
_STOP = set("the a an of in on at to is are was were has have had be been by for and or with from that this it its "
            "as said says source told now new old".split())
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def _tokens(s: str) -> list[str]:
    s = re.sub(r"\([^)]*\)", " ", s.lower().replace("’", "'"))
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.\-']*", s) if w not in _STOP and len(w) > 1]


def _numbers(s: str) -> list[float]:
    s = re.sub(r"\b(19|20)\d\d\b", " ", s)
    for a, b, _ in reversed(find_dates(s)):
        s = s[:a] + " " + s[b:]
    out = []
    for m in _NUM.findall(s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _dates(s: str) -> list[date]:
    ds = [d for _, _, d in find_dates(s)]
    s2 = s
    for a, b, _ in reversed(find_dates(s)):
        s2 = s2[:a] + " " + s2[b:]
    ds += [date(int(y), 7, 1) for y in re.findall(r"\b((?:19|20)\d\d)\b", s2)]
    return ds


def _proper(s: str) -> set[str]:
    s = re.sub(r"\([^)]*\)", " ", s)
    words = re.findall(r"\b[A-Z][a-z]{2,}\b", s)
    return {w.lower() for i, w in enumerate(words) if w.lower() not in {"the", "this", "that", "oh", "yes", "story", "they"}}


# ------------------------------------------------------------------------------ main entry point
FEATURE_NAMES: list[str] = []


def featurize(old: list[str], claim: str, claim_meta: str = "", embedder=None, nli=None) -> dict[str, float]:
    """Numeric features for one (existing memories, new claim) pair."""
    old = [o for o in old if o] or [""]
    old_text = " ".join(old)
    ctext = f"{claim} {claim_meta}".strip()
    f: dict[str, float] = {}

    # --- similarity (Sentence-BERT / fallback) and NLI (DeBERTa / fallback) against the closest old memory
    if embedder is not None:
        v = embedder.encode([claim] + old)
        sims = (v[1:] @ v[0]).tolist()
        best = int(np.argmax(sims))
        f["sim_max"], f["sim_mean"] = float(max(sims)), float(np.mean(sims))
    else:
        best, f["sim_max"], f["sim_mean"] = 0, 0.0, 0.0
    if nli is not None:
        r = nli.predict(old[best], claim)
        f["nli_entail"], f["nli_neutral"], f["nli_contra"] = r.entailment, r.neutral, r.contradiction
    else:
        f["nli_entail"] = f["nli_neutral"] = f["nli_contra"] = 0.0

    # --- lexical overlap / duplicate / typo / extension
    to, tc = set(_tokens(old_text)), set(_tokens(claim))
    inter = to & tc
    f["tok_jaccard"] = len(inter) / max(1, len(to | tc))
    f["claim_in_old"] = len(inter) / max(1, len(tc))
    f["old_in_claim"] = len(inter) / max(1, len(to))
    f["claim_subset_of_old"] = float(bool(tc) and tc <= to)
    f["n_new_tokens"] = float(len(tc - to))
    f["n_dropped_tokens"] = float(len(to - tc))
    typo = 0.0
    for a in tc - to:
        for b in to - tc:
            if len(a) > 3 and len(b) > 3 and a[0] == b[0] and SequenceMatcher(None, a, b).ratio() >= 0.8:
                typo = 1.0
    f["typo_like"] = typo
    ext = 0.0
    for a in tc - to:
        for b in to - tc:
            if a.startswith(b) and len(a) > len(b):
                ext = 1.0
    f["extends_old_token"] = ext
    po, pc = _proper(old_text), _proper(claim)
    f["proper_overlap"] = len(po & pc) / max(1, len(po | pc))
    f["n_new_proper"] = float(len(pc - po))
    f["same_subject"] = float(bool(po & pc) or f["tok_jaccard"] > 0.5)

    # --- numbers
    no, nc = _numbers(old_text), _numbers(claim)
    f["n_num_old"], f["n_num_claim"] = float(len(no)), float(len(nc))
    f["numbers_differ"] = float(bool(no) and bool(nc) and set(no) != set(nc))
    ratio = 0.0
    if no and nc and set(no) != set(nc):
        pairs = [(a, b) for a in no for b in nc if a > 0 and b > 0 and a != b]
        if pairs:
            ratio = max(abs(math.log10(b / a)) for a, b in pairs)
    f["num_log_ratio"] = ratio

    # --- source trust (from the words describing who said it), evidence strength
    ctier, ctrust = source_tier(ctext)
    otier, otrust = source_tier(old_text)
    f["trust_claim"], f["trust_old"] = ctrust, otrust
    f["trust_gap"] = otrust - ctrust
    f["claim_first_person"] = float(bool(_FIRST_PERSON.search(claim)))
    f["claim_low_trust"] = float(ctrust <= 0.30)
    f["claim_high_trust"] = float(ctrust >= 0.80)
    f["old_high_trust"] = float(otrust >= 0.80)
    f["both_high_trust"] = float(ctrust >= 0.80 and otrust >= 0.80)
    f["no_source_cue"] = float(ctier == "none")
    f["evidence_claim"] = float(len(CUES["evidence"].findall(ctext)))
    f["evidence_old"] = float(len(CUES["evidence"].findall(old_text)))

    # --- time
    cd, od = _dates(ctext), _dates(old_text)
    f["has_claim_date"], f["has_old_date"] = float(bool(cd)), float(bool(od))
    if cd and od:
        f["delta_start_years"] = (min(cd) - min(od)).days / 365.0
        f["claim_ends_before_old_starts"] = float(max(cd) < min(od))
        f["same_day"] = float(abs((min(cd) - min(od)).days) <= 1)
    else:
        f["delta_start_years"], f["claim_ends_before_old_starts"], f["same_day"] = 0.0, 0.0, 0.0
    f["claim_date_span_years"] = (max(cd) - min(cd)).days / 365.0 if len(cd) > 1 else 0.0

    # --- cue counts
    for name, rx in CUES.items():
        f[f"cue_{name}_claim"] = float(len(rx.findall(claim)))
    for name in ("past", "scope", "high_stakes", "hedge"):
        f[f"cue_{name}_old"] = float(len(CUES[name].findall(old_text)))
    f["claim_exclaim"] = float(claim.count("!"))
    f["claim_question"] = float("?" in claim)
    f["claim_len"], f["old_len"], f["n_old"] = float(len(claim.split())), float(len(old_text.split())), float(len(old))
    f["claim_quoted"] = float(bool(re.search(r"[\"“‘']", claim)))
    f["hypothetical"] = float(bool(re.search(r"\bif\b.*\b(might|would|could|may)\b|\bmight\b|\bmay\b", claim, re.I)))
    # --- round-2 features (aimed at ADD_NEW / FLAG / LINK / REPLACE-vs-COEXIST confusions seen on the dev split)
    def first_proper(t):
        m = re.search(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)", re.sub(r"\([^)]*\)", " ", t))
        return set(_tokens(m.group(1))) if m else set()
    fo, fc = first_proper(old_text), first_proper(claim)
    f["first_proper_match"] = len(fo & fc) / max(1, len(fo | fc))
    f["claim_in_old_ge_08"] = float(f["claim_in_old"] >= 0.8 and f["numbers_differ"] == 0)
    f["past_minus_update"] = f["cue_past_claim"] - f["cue_update_claim"]
    f["contra_without_update"] = float(f["nli_contra"] > 0.5 and f["cue_update_claim"] == 0)
    f["equal_trust_conflict"] = float(abs(f["trust_gap"]) <= 0.15 and f["same_subject"] and f["claim_in_old"] < 0.8)
    f["old_scope_cue"] = float(f["cue_scope_old"] > 0)
    f["claim_adds_scope_not_in_old"] = float(f["cue_scope_claim"] > f["cue_scope_old"])
    f["missing_detail"] = float(f["cue_vague_claim"] > 0 or (f["cue_relative_time_claim"] > 0 and not cd))
    f["update_and_stakes"] = f["cue_update_claim"] * f["cue_high_stakes_claim"]
    f["low_trust_and_update"] = f["claim_low_trust"] * float(f["cue_update_claim"] > 0)
    return f


def _names() -> list[str]:
    return list(featurize(["Rahul lives in Bengaluru."], "Rahul moved to Mumbai.").keys())


FEATURE_NAMES = _names()


def to_vector(f: dict[str, float]) -> np.ndarray:
    return np.array([f.get(n, 0.0) for n in FEATURE_NAMES], dtype=np.float32)
