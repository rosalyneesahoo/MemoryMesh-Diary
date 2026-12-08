"""Build data/stories/stories.jsonl from the seven .docx files.

    python -m ml.build_dataset

Adds a `group` id: near-duplicate stories (same people/claim retold in several documents) share a group,
and every split in this project is made BY GROUP so a story can never leak from train into test.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.parse_docs import parse_all  # noqa: E402

_STOP = set("the a an of in on at to is are was were has have had be been by for and or with from that this it its "
            "as said says source told now new old".split())


def tokens(s: str) -> set[str]:
    s = re.sub(r"\([^)]*\)", " ", s)             # drop "(Mar 2024, source: Rahul himself)" style metadata
    s = s.lower().replace("’", "'")
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in _STOP and len(w) > 1}


def story_tokens(st: dict) -> tuple[set, set]:
    return tokens(" ".join(st["old"])), tokens(st["claim"])


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def assign_groups(rows: list[dict], threshold: float = 0.5) -> int:
    """Union-find over stories whose old text AND claim are both highly similar."""
    toks = [story_tokens(r) for r in rows]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["doc"] == rows[j]["doc"] and rows[i]["doc"] != "pairs":
                continue            # inside one document each story is deliberately distinct
            (oi, ci), (oj, cj) = toks[i], toks[j]
            if jaccard(ci, cj) >= threshold and jaccard(oi, oj) >= threshold:
                parent[find(i)] = find(j)
    roots = {}
    for i, r in enumerate(rows):
        r["group"] = roots.setdefault(find(i), len(roots))
    return len(roots)


def build(raw_dir=None, out=None):
    raw_dir = Path(raw_dir or ROOT / "data" / "raw_docx")
    out = Path(out or ROOT / "data" / "stories" / "stories.jsonl")
    rows = [s.to_dict() for s in parse_all(raw_dir)]
    for r in rows:
        r["uid"] = f"{r['doc']}-{r['story_id']}"
    n_groups = assign_groups(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    multi = {g: v for g, v in by_group.items() if len(v) > 1}
    cross = {g: v for g, v in multi.items() if len({x["doc"] for x in v}) > 1}
    
    conflicts = {g: v for g, v in cross.items() if len({x["label"] for x in v}) > 1}
    summary = {"stories": len(rows), "groups": n_groups, "groups_with_duplicates": len(multi),
               "stories_in_duplicate_groups": sum(len(v) for v in multi.values()),
               "cross_document_duplicate_groups": len(cross),
               "contrast_pair_groups_kept_together": len(multi) - len(cross),
               "cross_document_groups_whose_label_varies": len(conflicts),
               "labels": dict(Counter(r["label"] for r in rows))}
    return rows, summary, conflicts


if __name__ == "__main__":
    rows, summary, conflicts = build()
    print(json.dumps(summary, indent=2))
    print("\nSame story retold in different documents where the answer varies (usually because the source or context changed):")
    for g, v in conflicts.items():
        print(f"  group {g}: " + " | ".join(f"{x['uid']}={x['label']}" for x in v) + f"   e.g. {v[0]['claim'][:70]!r}")
