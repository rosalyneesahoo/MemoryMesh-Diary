"""Benchmark: run the 50 Kid Stories (written independently of the rule engine) through the REAL pipeline.

    python -m eval.run_kid                       # rules mode, all 50, split by the document's own Practice/Hidden
    python -m eval.run_kid --mode hybrid
Reports how many stories the extractor could even read, and accuracy among those and overall.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.pipeline import MemoryMesh  # noqa: E402
from eval.kid_adapter import run_story  # noqa: E402
from ml.common import load_stories  # noqa: E402


def run(mode="rules", **mesh_kw):
    kid = [r for r in load_stories() if r["doc"] == "kid"]
    out = []
    for s in kid:
        res = run_story(s, lambda today: MemoryMesh(":memory:", today=today, mode=mode, **mesh_kw))
        out.append({"id": s["story_id"], "split": s["split"], "kind": s["category"], "expected": s["label"],
                    "got": res.action.value, "rule": res.rule, "reason": res.reason,
                    "unreadable": res.rule == "R0_EXTRACTION_FAILED", "features": res.features, "trust": res.trust,
                    "similarity": res.similarity,
                    "claim": s["claim"]})
    return out


def summarize(out, title):
    def acc(xs): return sum(r["expected"] == r["got"] for r in xs) / max(1, len(xs))
    lines = [f"### {title}", "", "| subset | n | decision accuracy | extractor could not read |", "|---|---|---|---|"]
    for name, xs in (("practice", [r for r in out if r["split"] == "practice"]),
                     ("hidden", [r for r in out if r["split"] == "hidden"]), ("all", out)):
        lines.append(f"| {name} | {len(xs)} | {acc(xs):.2f} | {sum(r['unreadable'] for r in xs)} |")
    byk = defaultdict(list)
    for r in out:
        byk[r["kind"]].append(r)
    lines += ["", "| kind of story | n | accuracy | unreadable |", "|---|---|---|---|"]
    for k, xs in byk.items():
        lines.append(f"| {k} | {len(xs)} | {acc(xs):.2f} | {sum(r['unreadable'] for r in xs)} |")
    readable = [r for r in out if not r["unreadable"]]
    lines += ["", f"Accuracy among the {len(readable)} stories the extractor could read: {acc(readable):.2f}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="rules", choices=["rules", "hybrid"])
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    out = run(a.mode)
    print(summarize(out, f"Kid Stories through the pipeline ({a.mode} mode)"))
    if a.verbose:
        for r in out:
            if r["expected"] != r["got"]:
                print(f"- #{r['id']} {r['kind']}: want {r['expected']}, got {r['got']} [{r['rule']}] {r['claim'][:70]}")
