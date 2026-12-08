"""Is there enough graph structure to justify Node2Vec / GNN / GAT?  (Guide 2, Step 12.6: only if yes.)
    python scripts/graph_report.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MEMORYMESH_BACKEND", "fallback")
from app.pipeline import MemoryMesh  # noqa: E402

m = MemoryMesh(":memory:", today="2025-07-01")
m.seed(str(ROOT / "data" / "seed_memories.json"))
for t, s, d in [("Server A now runs Ubuntu 22.04.", "verified_admin", "2025-03-01"),
                ("Server A now runs Python 3.12 in production.", "verified_admin", "2025-06-10"),
                ("Employee A temporarily supports HR.", "known_user", "2025-03-01"),
                ("Employee A moved to HR.", "verified_admin", "2025-05-01"),
                ("Server B now runs Python 3.9.", "unknown_user", "2025-04-01")]:
    m.ingest(t, s, recorded_at=d)
st = m.graph().stats()
verdict = ("NOT enough structure for graph learning" if st["largest_component"] < 50 or st["max_history_chain"] < 10
           else "Enough structure to try graph features")
txt = ["# Graph structure report", "", "| metric | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in st.items()]
txt += ["", f"**Verdict: {verdict}.** Node2Vec / GNN / GAT need many nodes joined into larger connected components "
        "(and labelled graph data). Revisit when real usage grows the graph; until then the Cypher export / Neo4j sync "
        "and the history-chain queries are the useful part."]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "graph.md").write_text("\n".join(txt) + "\n")
print("\n".join(txt))
