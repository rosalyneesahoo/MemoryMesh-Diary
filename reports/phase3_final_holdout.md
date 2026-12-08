# Phase 3 - locked-holdout results (scored once; no Phase 3 decision used these 76 stories)

## Bayesian network vs the Phase 2 structured models

| model (trained on dev, scored on 76 holdout stories) | accuracy | macro-F1 | log-loss | ECE | unsafe mutation |
|---|---|---|---|---|---|
| bn_trust_parents | 0.513 | 0.336 | 1.736 | 0.239 | 0.455 |
| structured_ml | 0.526 | 0.426 | 1.380 | 0.131 | 0.333 |
| bn+structured_ml | 0.553 | 0.395 | 1.413 | 0.154 | 0.424 |

## Bandit: act or ask? (mean reward per decision, assumed rewards)

| c_ask | always ASK | static threshold (tuned on dev) | LinUCB (frozen) | always AUTO | oracle | LinUCB ask rate |
|---|---|---|---|---|---|---|
| 0.3 | +0.700 | +0.641 | +0.655 | -0.211 | +0.862 | 0.97 |
| 0.5 | +0.500 | +0.454 | +0.474 | -0.211 | +0.770 | 0.95 |
| 0.7 | +0.300 | +0.246 | +0.250 | -0.211 | +0.678 | 0.92 |

## Graph propagation (the dev-split gains were selected from six variants)

| features | accuracy | macro-F1 | log-loss | accuracy vs node-only [95% cluster-bootstrap CI] |
|---|---|---|---|---|
| node features only | 0.526 | 0.426 | 1.380 | - |
| SGC (K=2) on both graphs | 0.211 | 0.157 | 1.955 | -0.316 [-0.447, -0.184] |
| [X, A X] on both graphs | 0.382 | 0.243 | 1.612 | -0.145 [-0.250, -0.039] |
| fixed-attention propagation on both graphs | 0.447 | 0.287 | 1.493 | -0.079 [-0.171, +0.013] |

The HMM experiment is synthetic and has no holdout.
