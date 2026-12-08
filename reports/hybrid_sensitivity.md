# Does the advisor's veto help?  (hybrid mode, offline back-ends)

Rules decide; the advisor may only downgrade an automatic change to FLAG_FOR_REVIEW when its confidence >= threshold.

| veto threshold | servers (57 cases) accuracy | vetoes: rules-wrong -> flagged / rules-right -> flagged | Kid (50) accuracy | Kid vetoes |
|---|---|---|---|---|
| 0.55 (default) | 1.000 | 0 / 0 | 0.86 | 0 |
| 0.45 | 1.000 | 0 / 0 | 0.82 | 2 |
| 0.35 | 0.965 | 0 / 2 | 0.82 | 2 |
| 0.30 | 0.965 | 0 / 2 | 0.82 | 2 |

Reading: with the offline stand-in features the advisor never caught a mistake the rules made, and lowering the
threshold only produced unnecessary reviews. At the default threshold it is a conservative no-op safety net.
Do not enable hybrid mode expecting accuracy gains; re-run this table after retraining with real Sentence-BERT + DeBERTa
features and once you have real human-resolved review items.
