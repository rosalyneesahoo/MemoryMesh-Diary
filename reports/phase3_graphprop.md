# Experiment 4 - GNN / GAT premise test

## 1. The real memory (provenance) graphs the system builds

| metric | value |
|---|---|
| sessions | 107 |
| memories total | 185 |
| edges total | 106 |
| largest component anywhere | 2 |
| longest history chain anywhere | 2 |
| mean memories per session | 1.73 |
| sessions with any edge | 67 |

Each session is a handful of cards; no component exceeds a few nodes. There is no graph here for a GNN to learn from.

## 2. Largest graph that can be built: 324 dev stories linked by shared entities (834 edges) and semantic neighbours (1249 edges)

### Do linked stories share an action? (edge homophily)

| graph over stories | edges (between different groups) | linked stories share the same action | expected by chance | (incl. same-group edges: share) |
|---|---|---|---|---|
| shared named entities | 828 | 0.21 | 0.21 | 0.21 over 834 |
| semantic 5-NN | 1249 | 0.25 | 0.21 | 0.25 over 1249 |
| both | 1848 | 0.23 | 0.21 | 0.23 over 1854 |

### Does message passing help? (ensemble of xgboost + random forest + logistic, 3 seeds of grouped 5-fold CV)

| features | accuracy | macro-F1 | log-loss | acc. vs node-only [95% cluster-bootstrap CI] |
|---|---|---|---|---|
| node features only | 0.488 | 0.403 | 1.349 | - |
| SGC (K=2) on entity graph | 0.327 | 0.284 | 1.769 | -0.160 [-0.221, -0.098] |
| SGC (K=2) on kNN graph | 0.317 | 0.292 | 1.718 | -0.176 [-0.238, -0.112] |
| SGC (K=2) on both graphs | 0.284 | 0.277 | 1.744 | -0.188 [-0.256, -0.123] |
| [X, A X] on both graphs | 0.513 | 0.427 | 1.345 | +0.028 [-0.019, +0.075] |
| fixed-attention propagation on both graphs | 0.514 | 0.438 | 1.364 | +0.040 [+0.003, +0.080] |

### Confound check: leave-one-document-out

44% of semantic-kNN edges join stories from the SAME document, so neighbour-averaged features can act as a proxy for document style. If the gain above were real graph signal it should survive when the test document is unseen:

| features | accuracy | macro-F1 | acc. vs node-only [95% CI] |
|---|---|---|---|
| node features only | 0.346 | 0.235 | - |
| [X, A X] on both graphs | 0.423 | 0.285 | +0.077 [+0.031, +0.122] |
| fixed-attention propagation on both graphs | 0.383 | 0.238 | +0.037 [-0.006, +0.075] |
