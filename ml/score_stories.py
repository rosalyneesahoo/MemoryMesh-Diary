"""Score NEW stories with the trained advisor - the only truly blind test (the vocabulary was written after
reading the seven documents).  Input: a .jsonl file, one story per line:

    {"old": ["Rahul lives in Bengaluru. (Mar 2024, source: Rahul himself)"],
     "claim": "Rahul moved to Mumbai. (Aug 2025, source: Rahul himself)", "label": "REPLACE"}

`label` is optional (REPLACE MODIFY COEXIST REJECT FLAG_FOR_REVIEW ADD_NEW LINK_SUPPORT).
    python -m ml.score_stories my_stories.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.advisor import Advisor  # noqa: E402
from app.embed import get_embedder  # noqa: E402
from app.nli import get_nli  # noqa: E402

if __name__ == "__main__":
    adv = Advisor.load(get_embedder(), get_nli())
    if adv is None:
        sys.exit("No trained model. Run: python -m ml.train")
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    ok = n = 0
    conf = Counter()
    for r in rows:
        a = adv.advise(r["old"], r["claim"], r.get("claim_meta", ""))
        mark = ""
        if r.get("label"):
            n += 1; ok += a.label == r["label"]
            mark = "OK " if a.label == r["label"] else f"WANT {r['label']}"
            conf[(r["label"], a.label)] += 1
        print(f"{a.label:16} p={a.confidence:.2f} {mark:18} {r['claim'][:70]}")
    if n:
        print(f"\naccuracy {ok}/{n} = {ok/n:.2f}")
