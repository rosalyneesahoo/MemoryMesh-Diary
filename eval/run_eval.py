"""Step 11: measure honestly.

    python -m eval.run_eval                 # PRACTICE split (use while building/tuning)
    python -m eval.run_eval --split test --final   # HELD-OUT split. Run once, at the very end.

Reports per scenario type: decision accuracy, conflict precision/recall/F1, temporal accuracy,
retrieval accuracy; a confusion matrix; confidence calibration buckets; and two dumb baselines.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.models import Action  # noqa: E402
from app.pipeline import MemoryMesh  # noqa: E402
from app.timelogic import as_of  # noqa: E402

ACTIONS = [a.value for a in Action]
CONFLICT = {"REPLACE", "REJECT", "FLAG_FOR_REVIEW"}      # "a genuine conflict was involved"
PHRASE = {"python_version": "Python version", "operating_system": "operating system", "location": "location",
          "owner": "owner", "status": "status", "department": "department"}


def load_cases(path=None, split="practice"):
    path = path or ROOT / "data" / "test_cases.csv"
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if split == "all" or r["split"] == split]


def run_case(row: dict, mode: str = "rules") -> dict:
    eval_day = max(row["new_date"], row["old_date"])      # judge "what is current" at the latest date involved
    mesh = MemoryMesh(":memory:", today=eval_day, mode=mode)
    for sent in filter(None, (s.strip() for s in row["old_memory"].split("||"))):
        mesh.ingest(sent, row["old_source"], recorded_at=row["old_date"])
    res = mesh.ingest(row["new_claim"], row["new_source"], recorded_at=row["new_date"])
    day = mesh.today
    cards = mesh.store.find_by_subject_and_predicate(row["subject"], row["predicate"])
    got_current = sorted(c.value for c in as_of(cards, day) if c.status.value == "current")
    want_current = sorted(v for v in row["expected_current"].split(";") if v)
    retrieval = None
    if row["expected_previous"]:
        ph, subj = PHRASE[row["predicate"]], row["subject"]
        now_ok = mesh.ask(f"What is the {ph} of {subj} now?").values == [row["expected_current"]]
        prev_ok = mesh.ask(f"What was the {ph} of {subj} before?").values == [row["expected_previous"]]
        retrieval = now_ok and prev_ok
    return {"case_id": row["case_id"], "scenario": row["scenario_type"], "expected": row["correct_action"],
            "got": res.action.value, "rule": res.rule, "reason": res.reason,
            "temporal_ok": got_current == want_current, "got_current": got_current, "want_current": want_current,
            "retrieval_ok": retrieval, "confidence": res.trust,
            "features": res.features, "trust": res.trust, "similarity": res.similarity}


def prf(pairs):
    tp = sum(1 for e, g in pairs if e in CONFLICT and g in CONFLICT)
    fp = sum(1 for e, g in pairs if e not in CONFLICT and g in CONFLICT)
    fn = sum(1 for e, g in pairs if e in CONFLICT and g not in CONFLICT)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarise(results, label="system"):
    groups = defaultdict(list)
    for r in results:
        groups[r["scenario"]].append(r)
    groups["ALL"] = results
    lines = [f"### {label}", "",
             "| scenario | n | decision acc | conflict P | conflict R | conflict F1 | temporal acc | retrieval acc |",
             "|---|---|---|---|---|---|---|---|"]
    for name in [k for k in groups if k != "ALL"] + ["ALL"]:
        g = groups[name]
        acc = sum(r["expected"] == r["got"] for r in g) / len(g)
        p, rc, f1 = prf([(r["expected"], r["got"]) for r in g])
        t = sum(r["temporal_ok"] for r in g) / len(g)
        rt = [r["retrieval_ok"] for r in g if r["retrieval_ok"] is not None]
        has_conf = any(r["expected"] in CONFLICT for r in g)
        pf = (lambda x: f"{x:.2f}") if has_conf else (lambda x: "n/a")
        lines.append(f"| {name} | {len(g)} | {acc:.2f} | {pf(p)} | {pf(rc)} | {pf(f1)} | {t:.2f} | "
                     f"{(f'{sum(rt)/len(rt):.2f} ({len(rt)})' if rt else 'n/a')} |")
    return "\n".join(lines)


def confusion(results):
    c = Counter((r["expected"], r["got"]) for r in results)
    used = [a for a in ACTIONS if any(a in k for k in c)]
    w = max(len(a) for a in used) + 1
    out = ["expected \\ got".ljust(w) + "".join(a[:9].rjust(11) for a in used)]
    for e in used:
        out.append(e.ljust(w) + "".join(str(c.get((e, g), 0)).rjust(11) for g in used))
    return "\n".join(out)


def calibration(results):
    buckets = defaultdict(list)
    for r in results:
        b = min(int(r["confidence"] * 5), 4) if r["confidence"] is not None else None
        if b is not None:
            buckets[b].append(r["expected"] == r["got"])
    rows = ["| source-trust bucket | n | decision accuracy |", "|---|---|---|"]
    for b in sorted(buckets):
        rows.append(f"| {b*0.2:.1f}-{b*0.2+0.2:.1f} | {len(buckets[b])} | {sum(buckets[b])/len(buckets[b]):.2f} |")
    return "\n".join(rows)


def baselines(results):
    out = []
    for name, act in (("always_replace", "REPLACE"), ("always_append (ADD_NEW)", "ADD_NEW")):
        pairs = [(r["expected"], act) for r in results]
        acc = sum(e == g for e, g in pairs) / len(pairs)
        p, rc, f1 = prf(pairs)
        out.append(f"| {name} | {acc:.2f} | {p:.2f} | {rc:.2f} | {f1:.2f} |")
    return "\n".join(["| baseline | decision acc | conflict P | conflict R | conflict F1 |", "|---|---|---|---|---|"] + out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="practice", choices=["practice", "test", "all"])
    ap.add_argument("--final", action="store_true", help="required to touch the held-out test split")
    ap.add_argument("--mode", default="rules", choices=["rules", "hybrid"])
    ap.add_argument("--cases"); ap.add_argument("--out"); ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.split in ("test", "all") and not a.final:
        sys.exit("The held-out test split is locked. Add --final once, at the very end of the project.")
    results = [run_case(r, a.mode) for r in load_cases(a.cases, a.split)]
    mesh_backend = MemoryMesh(":memory:")
    report = "\n\n".join([
        f"# MemoryMesh evaluation - split: {a.split}",
        f"Back-ends: embeddings = `{mesh_backend.embedder.name}`, NLI = `{mesh_backend.nli.name}`",
        summarise(results),
        "Conflict = the case involved REPLACE, REJECT or FLAG_FOR_REVIEW (a new claim contradicting a current memory). "
        "Temporal accuracy = the set of currently-valid values equals the labelled set. Retrieval accuracy = both the "
        "'now' and 'before' questions return the labelled value (only cases with a previous value).",
        "### Confusion matrix (rows = labelled, columns = system)\n```\n" + confusion(results) + "\n```",
        "### Calibration (new-claim source trust vs. decision correctness)\n" + calibration(results) +
        "\n\nSmall n: treat as illustrative, not as a calibration proof.",
        "### Baselines\n" + baselines(results)])
    wrong = [r for r in results if r["expected"] != r["got"] or not r["temporal_ok"]]
    if wrong or a.verbose:
        report += "\n\n### Mistakes\n" + "\n".join(
            f"- {r['case_id']} ({r['scenario']}): labelled {r['expected']}, got {r['got']} via {r['rule']}; "
            f"current={r['got_current']} want={r['want_current']} - {r['reason']}" for r in wrong)
    print(report)
    if a.out:
        Path(a.out).write_text(report)
    return results


if __name__ == "__main__":
    main()
