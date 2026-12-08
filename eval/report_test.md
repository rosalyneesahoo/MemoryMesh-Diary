# MemoryMesh evaluation - split: test

Back-ends: embeddings = `hashing-fallback`, NLI = `rule-based-fallback`

### system

| scenario | n | decision acc | conflict P | conflict R | conflict F1 | temporal acc | retrieval acc |
|---|---|---|---|---|---|---|---|
| update | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (4) |
| paraphrase | 3 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| modify | 2 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| context | 3 | 1.00 | n/a | n/a | n/a | 1.00 | n/a |
| source | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (2) |
| uncertain | 3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | n/a |
| ALL | 18 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 (6) |

Conflict = the case involved REPLACE, REJECT or FLAG_FOR_REVIEW (a new claim contradicting a current memory). Temporal accuracy = the set of currently-valid values equals the labelled set. Retrieval accuracy = both the 'now' and 'before' questions return the labelled value (only cases with a previous value).

### Confusion matrix (rows = labelled, columns = system)
```
expected \ got      REPLACE     MODIFY    COEXIST     REJECT  FLAG_FOR_  LINK_SUPP
REPLACE                   6          0          0          0          0          0
MODIFY                    0          2          0          0          0          0
COEXIST                   0          0          3          0          0          0
REJECT                    0          0          0          1          0          0
FLAG_FOR_REVIEW           0          0          0          0          3          0
LINK_SUPPORT              0          0          0          0          0          3
```

### Calibration (new-claim source trust vs. decision correctness)
| source-trust bucket | n | decision accuracy |
|---|---|---|
| 0.4-0.6 | 1 | 1.00 |
| 0.6-0.8 | 4 | 1.00 |
| 0.8-1.0 | 13 | 1.00 |

Small n: treat as illustrative, not as a calibration proof.

### Baselines
| baseline | decision acc | conflict P | conflict R | conflict F1 |
|---|---|---|---|---|
| always_replace | 0.33 | 0.56 | 1.00 | 0.71 |
| always_append (ADD_NEW) | 0.00 | 0.00 | 0.00 | 0.00 |