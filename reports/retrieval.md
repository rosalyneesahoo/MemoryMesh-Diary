# Retrieval: 400 queries over 340 deduplicated memories

embeddings=`hashing-fallback`, reranker=`lexical-rerank-fallback`

| method | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|
| vector | 0.485 | 0.685 | 0.720 | 0.594 |
| bm25 | 0.495 | 0.708 | 0.760 | 0.615 |
| hybrid | 0.520 | 0.700 | 0.767 | 0.632 |
| hybrid_rerank | 0.560 | 0.735 | 0.782 | 0.660 |
