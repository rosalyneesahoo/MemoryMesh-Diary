"""Phase 2, Step 12.5: the memory graph.

Nodes : Entity (a subject, e.g. "Server A")  and  Memory (one card).
Edges : HAS_MEMORY (entity -> card) and the card-to-card links the pipeline already records
        (SUPERSEDES, SUPERSEDED_BY, CONTRADICTS, COEXISTS_WITH, ABSORBED_INTO, PRECEDES, MERGED_INTO).

`MemoryGraph` is a pure-python view built from the SQLite store (tested).  `to_cypher()` / `sync_neo4j()` push the
same graph to Neo4j; the Neo4j path needs `pip install neo4j` and a running server and is NOT exercised by the tests.
SQLite stays the source of truth for the detailed records.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .models import MemoryCard, Status


def _esc(s) -> str:
    return str(s).replace("\\", "\\\\").replace("'", "\\'")


class MemoryGraph:
    def __init__(self):
        self.cards: dict[str, MemoryCard] = {}
        self.entities: dict[str, list[str]] = defaultdict(list)
        self.edges: list[tuple[str, str, str]] = []                 # (src memory, TYPE, dst memory)

    @classmethod
    def from_store(cls, store) -> "MemoryGraph":
        g = cls()
        for c in store.all_memories():
            g.cards[c.memory_id] = c
            g.entities[c.subject].append(c.memory_id)
            for l in c.links:
                g.edges.append((c.memory_id, l.type.upper(), l.target))
        return g

    # ---------------------------------------------------------------- queries
    def history_chain(self, subject: str, predicate: str, context: str | None = None) -> list[MemoryCard]:
        """Oldest -> newest chain of permanent facts for one attribute, following SUPERSEDES edges."""
        ids = [i for i in self.entities.get(subject, []) if self.cards[i].predicate == predicate
               and self.cards[i].scope == "permanent" and self.cards[i].status in (Status.CURRENT, Status.HISTORICAL)
               and (context is None or self.cards[i].context in (None, context))]
        order = sorted(ids, key=lambda i: (self.cards[i].valid_from is None, self.cards[i].valid_from))
        return [self.cards[i] for i in order]

    def neighbors(self, memory_id: str, edge_type: str | None = None) -> list[tuple[str, str]]:
        out = [(t, b) for a, t, b in self.edges if a == memory_id and (edge_type is None or t == edge_type.upper())]
        out += [(t + "_IN", a) for a, t, b in self.edges if b == memory_id and (edge_type is None or t == edge_type.upper())]
        return out

    def open_conflicts(self) -> list[tuple[str, str]]:
        """CONTRADICTS edges whose newer card is still waiting for a person."""
        return [(a, b) for a, t, b in self.edges if t == "CONTRADICTS"
                and self.cards[a].status == Status.PENDING_REVIEW]

    def stats(self) -> dict:
        deg = Counter()
        for a, _, b in self.edges:
            deg[a] += 1; deg[b] += 1
        # connected components over memory nodes
        parent = {i: i for i in self.cards}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, _, b in self.edges:
            if a in parent and b in parent:
                parent[find(a)] = find(b)
        comps = Counter(find(i) for i in self.cards)
        chain_lengths = [len(self.history_chain(s, p)) for s in self.entities
                         for p in {self.cards[i].predicate for i in self.entities[s]}]
        return {"entities": len(self.entities), "memories": len(self.cards), "edges": len(self.edges),
                "edge_types": dict(Counter(t for _, t, _ in self.edges)),
                "largest_component": max(comps.values()) if comps else 0,
                "max_history_chain": max(chain_lengths, default=0),
                "mean_degree": round(sum(deg.values()) / max(1, len(self.cards)), 2)}

    # ---------------------------------------------------------------- Neo4j
    def to_cypher(self) -> list[str]:
        q = []
        for subj in self.entities:
            q.append(f"MERGE (:Entity {{name: '{_esc(subj)}'}})")
        for c in self.cards.values():
            q.append(
                f"MATCH (e:Entity {{name: '{_esc(c.subject)}'}}) "
                f"MERGE (m:Memory {{id: '{c.memory_id}'}}) "
                f"SET m.predicate='{_esc(c.predicate)}', m.value='{_esc(c.value)}', m.context='{_esc(c.context or '')}', "
                f"m.scope='{c.scope}', m.status='{c.status.value}', m.valid_from='{c.valid_from or ''}', "
                f"m.valid_to='{c.valid_to or ''}', m.confidence={c.confidence} "
                f"MERGE (e)-[:HAS_MEMORY]->(m)")
        for a, t, b in self.edges:
            if t.isidentifier() and b in self.cards:
                q.append(f"MATCH (x:Memory {{id: '{a}'}}), (y:Memory {{id: '{b}'}}) MERGE (x)-[:{t}]->(y)")
        return q

    def sync_neo4j(self, uri: str, user: str, password: str) -> int:
        """Push the graph to Neo4j (idempotent MERGE statements). Requires `pip install neo4j`; untested here."""
        from neo4j import GraphDatabase
        stmts = self.to_cypher()
        with GraphDatabase.driver(uri, auth=(user, password)) as driver, driver.session() as s:
            for q in stmts:
                s.run(q)
        return len(stmts)
