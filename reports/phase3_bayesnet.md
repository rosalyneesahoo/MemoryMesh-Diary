# Experiment 1 - Bayesian Network (dev split, 3 seeds of grouped 5-fold CV)

## Accuracy and uncertainty quality

| model | accuracy | macro-F1 | log-loss | ECE | unsafe mutation | missed change |
|---|---|---|---|---|---|---|
| naive | 0.480 | 0.334 | 1.418 | 0.098 | 0.533 | 0.105 |
| trust_parents | 0.494 | 0.377 | 1.401 | 0.093 | 0.527 | 0.087 |
| knowledge | 0.490 | 0.371 | 1.436 | 0.096 | 0.530 | 0.111 |
| learned | 0.489 | 0.251 | 1.448 | 0.045 | 0.818 | 0.013 |
| ensemble | 0.513 | 0.434 | 1.316 | 0.078 | 0.390 | 0.138 |
| bn+ensemble | 0.524 | 0.428 | 1.266 | 0.068 | 0.453 | 0.098 |

## Missing evidence: exact marginalisation vs imputation

| scenario (evidence removed at test time) | Bayesian net (trust_parents) | structured ML (mean-imputed) | BN minus ML [95% CI, seed 0] | clearly different? |
|---|---|---|---|---|
| nothing hidden | 0.494 | 0.488 | +0.000 [-0.050, +0.047] | no (CI spans 0) |
| no source-trust info | 0.452 | 0.423 | +0.028 [-0.025, +0.076] | no (CI spans 0) |
| no dates | 0.494 | 0.466 | +0.049 [+0.003, +0.096] | yes |
| no wording cues | 0.334 | 0.370 | -0.019 [-0.076, +0.038] | no (CI spans 0) |
| 5 random variables hidden | 0.502 | 0.485 | +0.022 [-0.031, +0.073] | no (CI spans 0) |

## Dependent evidence

| situation (prior 0.5, each report 70% reliable) | posterior the claim is true |
|---|---|
| 3 independent reports | 0.927 |
| 3 copies of ONE report (shared origin) | 0.700 |
| same two cases via explicit network enumeration | 0.927 / 0.700 |
