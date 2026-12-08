# MemoryMesh evaluation - split: practice

Back-ends: embeddings = `hashing-fallback`, NLI = `rule-based-fallback`

### system

| scenario | n | decision acc | conflict P | conflict R | conflict F1 | temporal acc | retrieval acc |
|---|---|---|---|---|---|---|---|
| update | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (8) |
| paraphrase | 7 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| modify | 4 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| context | 6 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| source | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (2) |
| uncertain | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | n/a |
| new_information | 2 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| ALL | 39 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (10) |

Conflict = the case involved REPLACE, REJECT or FLAG_FOR_REVIEW (a new claim contradicting a current memory). Temporal accuracy = the set of currently-valid values equals the labelled set. Retrieval accuracy = both the 'now' and 'before' questions return the labelled value (only cases with a previous value).

### Confusion matrix (rows = labelled, columns = system)
```
expected \ got      REPLACE     MODIFY    COEXIST     REJECT  FLAG_FOR_    ADD_NEW  LINK_SUPP
REPLACE                  10          0          0          0          0          0          0
MODIFY                    0          4          0          0          0          0          0
COEXIST                   0          0          6          0          0          0          0
REJECT                    0          0          0          4          0          0          0
FLAG_FOR_REVIEW           0          0          0          0          6          0          0
ADD_NEW                   0          0          0          0          0          2          0
LINK_SUPPORT              0          0          0          0          0          0          7
```

### Calibration (new-claim source trust vs. decision correctness)
| source-trust bucket | n | decision accuracy |
|---|---|---|
| 0.2-0.4 | 1 | 1.00 |
| 0.4-0.6 | 4 | 1.00 |
| 0.6-0.8 | 6 | 1.00 |
| 0.8-1.0 | 26 | 1.00 |

Small n: treat as illustrative, not as a calibration proof.

### Baselines
| baseline | decision acc | conflict P | conflict R | conflict F1 |
|---|---|---|---|---|
| always_replace | 0.26 | 0.51 | 1.00 | 0.68 |
| always_append (ADD_NEW) | 0.05 | 0.00 | 0.00 | 0.00 |