"""Orchestrates Steps 3-8: sentence -> card -> candidates -> NLI -> time/context -> trust -> action -> save + reason."""
from __future__ import annotations

import json
from datetime import date

import logging

from .advisor import Advisor, card_as_text, claim_meta
from .config import Thresholds
from .dates import to_date
from .db import Store
from .decide import decide
from .embed import get_embedder
from .extract import extract
from .match import find_candidates
from .models import (Action, Corroboration, Decision, ExtractedFact, IngestResult, MemoryCard,
                     Source, SourceType, Status, parse_source_type)
from .nli import get_nli
from .belief import Report, current_belief
from .graph import MemoryGraph
from .hybrid import HybridIndex
from .retrieve import answer_question
from .timelogic import history_interval
from .trust import bayes_update, compute_trust, support_lr


log = logging.getLogger("memorymesh.pipeline")
MUTATING = (Action.REPLACE, Action.MODIFY, Action.COEXIST, Action.ADD_NEW)


class MemoryMesh:
    """mode="rules"  : the transparent rule engine decides (Phase 1).
    mode="hybrid" : rules decide, then the learned advisor may VETO an automatic change (-> FLAG_FOR_REVIEW).
                    It can never turn a rule-engine REJECT / FLAG into an automatic change."""

    def __init__(self, db_path: str = ":memory:", today: date | str | None = None,
                 thresholds: Thresholds | None = None, embedder=None, nli=None, use_llm: bool = False,
                 mode: str = "rules", veto_confidence: float = 0.55, advisor: Advisor | None = None):
        self.store = Store(db_path)
        self.today = to_date(today) or date.today()
        self.th = thresholds or Thresholds()
        self.embedder = embedder or get_embedder()
        self.nli = nli or get_nli()
        self.use_llm = use_llm
        self.mode, self.veto_confidence = mode, veto_confidence
        self.advisor = advisor
        if mode == "hybrid" and self.advisor is None:
            self.advisor = Advisor.load(self.embedder, self.nli)
            if self.advisor is None:
                log.warning("hybrid mode requested but no trained model found; run `python -m ml.train`. Using rules only.")
        if self.advisor is not None and not self.advisor.backend_match:
            log.warning("advisor disabled: trained with different back-ends than the active ones (retrain).")
            self.advisor = None

    # ------------------------------------------------------------------ ingest
    def ingest(self, text: str, source_type="unknown_user", source_id: str | None = None,
               evidence: str | None = None, recorded_at: date | str | None = None,
               valid_from: date | str | None = None, valid_to: date | str | None = None) -> IngestResult:
        """valid_from / valid_to, when given, are structured metadata and override dates found in the text."""
        rec = to_date(recorded_at) or self.today
        stype = parse_source_type(source_type)
        source = Source(source_type=stype, source_id=source_id, evidence=evidence, text=text)

        ext = extract(text, self.store.subjects(), use_llm=self.use_llm)
        if not ext.ok:                                   # Step 3: failures are flagged, never stored silently
            reason = f"Could not extract a clean fact (missing: {', '.join(ext.missing)}). {' '.join(ext.notes)}"
            did = self.store.log_decision(new_claim=text, rule="R0_EXTRACTION_FAILED",
                                          action=Action.FLAG_FOR_REVIEW, reason=reason,
                                          embed_backend=self.embedder.name, nli_backend=self.nli.name,
                                          features={"source_type": stype.value})
            return IngestResult(action=Action.FLAG_FOR_REVIEW, rule="R0_EXTRACTION_FAILED", reason=reason,
                                decision_id=did, warnings=ext.notes)

        fact = ext.fact
        if valid_from is not None:
            fact.valid_from = to_date(valid_from)
        if valid_to is not None:
            fact.valid_to = to_date(valid_to)
        fact.has_evidence = bool(evidence and evidence.strip())
        if fact.valid_from is None and not fact.historical:
            fact.valid_from = rec                         # "now" = the day we were told
        trust = compute_trust(stype, evidence, fact.valid_from, rec)

        cands = find_candidates(self.store, self.embedder, fact, self.th)
        sentence = fact.sentence()
        for c in cands[: self.th.top_k + 3]:
            c.nli = self.nli.predict(c.card.sentence(), sentence)

        d = decide(fact, trust.value, cands, self.th)
        d = self._consult_advisor(d, fact, source, evidence, cands)
        matched = self.store.get_memory(d.target) if d.target else None
        before = matched.model_dump(mode="json") if matched else None
        new_card, changes = self._apply(d, fact, source, trust, rec, matched)
        d.changes = {**d.changes, **changes}
        matched_after = self.store.get_memory(d.target) if d.target else None

        mc = next((c for c in cands if matched and c.card.memory_id == matched.memory_id), None)
        did = self.store.log_decision(
            new_claim=text, rule=d.rule, action=d.action, reason=d.reason, extracted=fact.model_dump(mode="json"),
            matched_memory=d.target, new_memory_id=new_card.memory_id if new_card else None,
            similarity=mc.similarity if mc else None,
            nli_label=mc.nli.label if mc and mc.nli else None, nli_score=mc.nli.score if mc and mc.nli else None,
            nli_backend=self.nli.name, embed_backend=self.embedder.name,
            trust_new=trust.value, trust_old=matched.confidence if matched else None,
            trust_detail=trust.components, features=d.features,
            candidates=[{"memory_id": c.card.memory_id, "value": c.card.value, "status": c.card.status.value,
                         "context": c.card.context, "similarity": round(c.similarity, 4),
                         "match_type": c.match_type, "nli": c.nli.label if c.nli else None} for c in cands],
            changes={"before": before, "after": matched_after.model_dump(mode="json") if matched_after else None,
                     **d.changes})
        return IngestResult(
            action=d.action, rule=d.rule, reason=d.reason, decision_id=did, card=new_card or matched_after,
            matched=matched_after, extracted=fact, similarity=mc.similarity if mc else None,
            nli_label=mc.nli.label if mc and mc.nli else None, nli_scores=mc.nli.scores() if mc and mc.nli else None,
            trust=trust.value, trust_detail=trust.components, features=d.features, changes=d.changes)

    # ------------------------------------------------------------------ learned second opinion
    def _consult_advisor(self, d: Decision, fact, source, evidence, cands) -> Decision:
        if self.mode != "hybrid" or self.advisor is None or not d.target:
            return d
        target = self.store.get_memory(d.target)
        advice = self.advisor.advise([card_as_text(target)], fact.raw_text,
                                     claim_meta(source, fact.valid_from, evidence))
        d.features.update({"advisor_label": advice.label, "advisor_confidence": round(advice.confidence, 4),
                           "advisor_probs": advice.probabilities, "advisor_vetoed": False})
        if (d.action in MUTATING and advice.label in ("FLAG_FOR_REVIEW", "REJECT")
                and advice.confidence >= self.veto_confidence):
            d.features["advisor_vetoed"] = True
            return Decision(action=Action.FLAG_FOR_REVIEW, rule="H1_ADVISOR_VETO", target=d.target,
                            features=d.features,
                            reason=f"Rules chose {d.action.value} ({d.rule}), but the learned advisor expects "
                                   f"{advice.label} (p={advice.confidence:.2f}); a person should confirm.")
        return d

    # ------------------------------------------------------------------ apply
    def _new_card(self, fact: ExtractedFact, source: Source, trust, rec: date, status: Status,
                  valid_from=None, valid_to=None) -> MemoryCard:
        return MemoryCard(subject=fact.subject, predicate=fact.predicate, value=fact.value,
                          context=fact.context, scope=fact.scope,
                          valid_from=fact.valid_from if valid_from is None else valid_from,
                          valid_to=fact.valid_to if valid_to is None else valid_to,
                          recorded_at=rec, source=source, confidence=trust.value,
                          confidence_method=trust.method, confidence_detail=trust.components, status=status)

    def _apply(self, d: Decision, fact, source, trust, rec, matched):
        st, a = self.store, d.action
        if a == Action.LINK_SUPPORT:
            c = matched
            independent = (source.source_id or source.source_type.value) not in c.source_ids()
            old = c.confidence
            c.corroborations.append(Corroboration(source_type=source.source_type, source_id=source.source_id,
                                                  recorded_at=rec, trust=trust.value))
            if independent:
                c.confidence = round(bayes_update(c.confidence, [support_lr(trust.value)]), 4)
                c.confidence_method = "base_trust + bayesian corroboration"
            st.save(c)
            return None, {"confidence": [old, c.confidence], "independent_source": independent}

        if a == Action.MODIFY:
            c, old_val = matched, matched.value
            c.value = fact.value
            c.context = c.context or fact.context
            c.corroborations.append(Corroboration(source_type=source.source_type, source_id=source.source_id,
                                                  recorded_at=rec, trust=trust.value))
            st.save(c)
            return None, {"value": [old_val, fact.value]}

        if a == Action.ADD_NEW:
            hist = fact.historical or fact.valid_to is not None
            return st.add_memory(self._new_card(fact, source, trust, rec,
                                                Status.HISTORICAL if hist else Status.CURRENT)), {}

        if a == Action.COEXIST:
            if d.rule == "R2D_LATE_OR_HISTORICAL_REPORT":      # place it in the past, leave current alone
                vf, vt = history_interval(fact.valid_from, fact.valid_to, matched.valid_from)
                card = st.add_memory(self._new_card(fact, source, trust, rec, Status.HISTORICAL, vf, vt))
                card.links.append(_link("precedes", matched.memory_id)); st.save(card)
                return card, {"placed_in_history": [str(vf), str(vt)]}
            card = st.add_memory(self._new_card(fact, source, trust, rec, Status.CURRENT))
            if matched:
                st.add_link(card.memory_id, "coexists_with", matched.memory_id)
                st.add_link(matched.memory_id, "coexists_with", card.memory_id)
            return st.get_memory(card.memory_id), {}

        if a == Action.REPLACE:
            return self._do_replace(fact, source, trust, rec, matched)

        # REJECT / FLAG_FOR_REVIEW: keep the claim on file, but NOT as accepted fact
        status = Status.REJECTED if a == Action.REJECT else Status.PENDING_REVIEW
        card = st.add_memory(self._new_card(fact, source, trust, rec, status))
        if matched:
            st.add_link(card.memory_id, "contradicts", matched.memory_id)
        return st.get_memory(card.memory_id), {}

    def _do_replace(self, fact, source, trust, rec, matched, existing: MemoryCard | None = None):
        st = self.store
        changed: dict = {}
        st.close_validity(matched.memory_id, fact.valid_from or rec)
        st.set_status(matched.memory_id, Status.HISTORICAL)
        if existing is None:
            card = st.add_memory(self._new_card(fact, source, trust, rec, Status.CURRENT,
                                                valid_from=fact.valid_from or rec, valid_to=fact.valid_to))
        else:                                              # promoting a pending card after human review
            card = existing
            card.status, card.valid_from = Status.CURRENT, card.valid_from or rec
            st.save(card)
        st.add_link(card.memory_id, "supersedes", matched.memory_id)
        st.add_link(matched.memory_id, "superseded_by", card.memory_id)
        if fact.scope == "permanent":                     # a temporary card with the same value became permanent
            for t in st.find_by_subject_and_predicate(fact.subject, fact.predicate, (Status.CURRENT,)):
                if (t.scope == "temporary" and t.value.lower() == fact.value.lower()
                        and (not fact.context or not t.context or t.context == fact.context)):
                    st.close_validity(t.memory_id, fact.valid_from or rec)
                    st.set_status(t.memory_id, Status.HISTORICAL)
                    st.add_link(t.memory_id, "absorbed_into", card.memory_id)
                    changed.setdefault("absorbed", []).append(t.memory_id)
        return st.get_memory(card.memory_id), {"closed": matched.memory_id, **changed}

    # ----------------------------------------------------------------- review
    def review_queue(self) -> list[dict]:
        return self.store.review_queue()

    def resolve(self, decision_id: int, action: str | Action, note: str | None = None) -> dict:
        """A person picks the correct action. Saved on the decision row => Phase 2 training data."""
        action = Action(action)
        dec = self.store.get_decision(decision_id)
        if not dec or dec["action"] != Action.FLAG_FOR_REVIEW.value:
            raise ValueError("decision is not a review item")
        if dec["human_action"]:
            raise ValueError("already resolved")
        card = self.store.get_memory(dec["new_memory_id"]) if dec["new_memory_id"] else None
        matched = self.store.get_memory(dec["matched_memory"]) if dec["matched_memory"] else None
        if card is None:
            if action != Action.REJECT:
                raise ValueError("nothing was extracted from this claim; the only valid choice is REJECT (dismiss)")
        elif action == Action.REJECT:
            self.store.set_status(card.memory_id, Status.REJECTED)
        elif action == Action.COEXIST:
            self.store.set_status(card.memory_id, Status.CURRENT)
        elif action == Action.REPLACE:
            if not matched:
                raise ValueError("no matched memory to replace")
            fact = ExtractedFact.model_validate(dec["extracted"])
            self._do_replace(fact, card.source, None, card.recorded_at, matched, existing=card)
        elif action == Action.MODIFY:
            if not matched:
                raise ValueError("no matched memory to modify")
            matched.value = card.value
            self.store.save(matched)
            self.store.set_status(card.memory_id, Status.REJECTED)
            self.store.add_link(card.memory_id, "merged_into", matched.memory_id)
        else:
            raise ValueError(f"{action.value} is not a valid review choice")
        self.store.mark_resolved(decision_id, action.value, note)
        return self.store.get_decision(decision_id)

    # ------------------------------------------------------------ read side
    def ask(self, question: str, now: date | str | None = None):
        return answer_question(self.store, self.embedder, question, to_date(now) or self.today)

    def set_mode(self, mode: str) -> None:
        """Switch between "rules" and "hybrid" at runtime (loads the saved advisor on first use)."""
        self.mode = mode
        if mode == "hybrid" and self.advisor is None:
            self.advisor = Advisor.load(self.embedder, self.nli)
            if self.advisor is not None and not self.advisor.backend_match:
                self.advisor = None

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank"):
        """Phase 2 hybrid search (BM25 + vectors + RRF + rerank) over accepted memories (current + historical)."""
        cards = [c for c in self.store.all_memories() if c.status in (Status.CURRENT, Status.HISTORICAL)]
        if not cards:
            return []
        idx = HybridIndex([c.sentence() for c in cards], self.embedder)
        return [(cards[i], score) for i, score in idx.search(query, k, mode)]

    def belief(self, subject: str, predicate: str, context: str | None = None) -> dict:
        """Phase 3 (advisory): HMM belief over the TRUE current value of one slot, using every claim on file for it -
        accepted, rejected and pending - plus corroborations, each weighted by its source's reliability.
        It never changes memory; use it to prioritise review or to sanity-check what memory currently says."""
        cards = [c for c in self.store.find_by_subject_and_predicate(subject, predicate)
                 if c.scope == "permanent" and (context is None or c.context in (None, context))]
        reports, seen = [], set()

        def add(day, value, stype, sid):
            key = (sid, value.lower())
            if sid is not None and key in seen:      # the same identified source repeating itself is not new evidence
                return
            seen.add(key)
            reports.append(Report(float(day.toordinal()), value, stype))

        for c in cards:
            add(c.valid_from or c.recorded_at, c.value, c.source.source_type.value, c.source.source_id)
            for k in c.corroborations:
                add(k.recorded_at, c.value, k.source_type.value, k.source_id)
        if not reports:
            return {"belief": {}, "most_likely": None, "n_reports": 0, "memory_says": [], "agrees_with_memory": None}
        belief = current_belief(reports)
        top = max(belief, key=belief.get)
        memory = sorted(c.value for c in cards if c.status == Status.CURRENT)
        return {"belief": {k: round(v, 4) for k, v in sorted(belief.items(), key=lambda kv: -kv[1])},
                "most_likely": top, "n_reports": len(reports), "memory_says": memory,
                "agrees_with_memory": (top in memory) if memory else None}

    def graph(self) -> MemoryGraph:
        return MemoryGraph.from_store(self.store)

    def timeline(self, subject: str):
        return self.store.timeline(subject)

    def explain(self, decision_id: int):
        return self.store.get_decision(decision_id)

    def seed(self, path: str) -> int:
        """Load starting facts through the normal pipeline so they get the same checks."""
        n = 0
        for row in json.load(open(path)):
            self.ingest(row["text"], row.get("source_type", "internal_database"), row.get("source_id"),
                        row.get("evidence"), row.get("recorded_at"))
            n += 1
        return n


def _link(t, target):
    from .models import Link
    return Link(type=t, target=target)
