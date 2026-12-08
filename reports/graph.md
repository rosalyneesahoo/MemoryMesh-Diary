# Graph structure report

| metric | value |
|---|---|
| entities | 6 |
| memories | 21 |
| edges | 12 |
| edge_types | {'COEXISTS_WITH': 4, 'SUPERSEDED_BY': 3, 'SUPERSEDES': 3, 'ABSORBED_INTO': 1, 'CONTRADICTS': 1} |
| largest_component | 3 |
| max_history_chain | 3 |
| mean_degree | 1.14 |

**Verdict: NOT enough structure for graph learning.** Node2Vec / GNN / GAT need many nodes joined into larger connected components (and labelled graph data). Revisit when real usage grows the graph; until then the Cypher export / Neo4j sync and the history-chain queries are the useful part.
