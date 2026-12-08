# Experiment 2 - HMM belief tracker (SYNTHETIC data)

Time-averaged accuracy of 'what is the current value?' over 365 simulated days, 300 entities per world. A *flip* is a change in the predicted value; the true number of changes is shown for reference.

## World A  matched noise model

true changes per year: 6.1

| policy | accuracy [95% CI] | changes detected | mean delay (days) | flips / year |
|---|---|---|---|---|
| latest wins | 0.689 [0.680, 0.697] | 0.87 | 6.2 | 25.1 |
| trust rule (Phase 1 style) | 0.759 [0.748, 0.772] | 0.78 | 10.9 | 6.9 |
| weighted vote (last 5) | 0.740 [0.729, 0.753] | 0.73 | 14.3 | 6.4 |
| HMM, assumed defaults | 0.799 [0.789, 0.810] | 0.81 | 9.9 | 8.0 |
| HMM, parameters learned by EM | 0.800 [0.791, 0.810] | 0.82 | 9.4 | 8.6 |
| HMM, oracle parameters | 0.801 [0.792, 0.811] | 0.82 | 9.1 | 8.9 |

| source | true accuracy | learned by EM (no labels) |
|---|---|---|
| verified_admin | 0.95 | 0.95 |
| internal_database | 0.90 | 0.89 |
| known_user | 0.75 | 0.75 |
| unknown_user | 0.55 | 0.53 |
| outdated_document | 0.40 | 0.37 |
| change rate / day | 0.0167 | 0.0156 |

## World B  mis-specified (sources worse than assumed, faster changes, stale docs)

true changes per year: 12.2

| policy | accuracy [95% CI] | changes detected | mean delay (days) | flips / year |
|---|---|---|---|---|
| latest wins | 0.557 [0.548, 0.566] | 0.78 | 5.8 | 32.3 |
| trust rule (Phase 1 style) | 0.595 [0.583, 0.607] | 0.66 | 8.4 | 11.3 |
| weighted vote (last 5) | 0.570 [0.558, 0.582] | 0.61 | 11.0 | 10.6 |
| HMM, assumed defaults | 0.630 [0.619, 0.641] | 0.69 | 8.4 | 13.7 |
| HMM, parameters learned by EM | 0.637 [0.626, 0.648] | 0.71 | 7.7 | 15.5 |
| HMM, oracle parameters | 0.636 [0.625, 0.647] | 0.72 | 7.6 | 15.9 |

| source | true accuracy | learned by EM (no labels) |
|---|---|---|
| verified_admin | 0.92 | 0.92 |
| internal_database | 0.78 | 0.78 |
| known_user | 0.60 | 0.60 |
| unknown_user | 0.45 | 0.44 |
| outdated_document | 0.30 | 0.36 |
| change rate / day | 0.0333 | 0.0317 |

## World C  sparse and noisy (few reports)

true changes per year: 6.2

| policy | accuracy [95% CI] | changes detected | mean delay (days) | flips / year |
|---|---|---|---|---|
| latest wins | 0.523 [0.507, 0.539] | 0.65 | 15.5 | 8.4 |
| trust rule (Phase 1 style) | 0.513 [0.491, 0.532] | 0.52 | 18.8 | 3.3 |
| weighted vote (last 5) | 0.475 [0.455, 0.494] | 0.46 | 22.7 | 2.8 |
| HMM, assumed defaults | 0.552 [0.534, 0.569] | 0.58 | 17.6 | 5.2 |
| HMM, parameters learned by EM | 0.555 [0.536, 0.573] | 0.58 | 17.7 | 5.1 |
| HMM, oracle parameters | 0.555 [0.536, 0.573] | 0.59 | 17.4 | 5.5 |

| source | true accuracy | learned by EM (no labels) |
|---|---|---|
| verified_admin | 0.90 | 0.85 |
| internal_database | 0.80 | 0.80 |
| known_user | 0.65 | 0.67 |
| unknown_user | 0.50 | 0.44 |
| outdated_document | 0.35 | 0.36 |
| change rate / day | 0.0167 | 0.0135 |
