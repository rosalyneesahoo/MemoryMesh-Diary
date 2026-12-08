# Experiment 3 - contextual bandit for 'act or ask a human?' (dev split, n=324, 30 random arrival orders)

Rewards are ASSUMPTIONS (see research/bandit.py): auto-right +1, auto-wrong -1, auto-unsafe-change -3, ask = 1 - c_ask.

## Mean reward per decision

| policy (mean reward per decision) | c_ask=0.1 | c_ask=0.3 | c_ask=0.5 | c_ask=0.7 | c_ask=0.9 |
|---|---|---|---|---|---|
| always AUTO | -0.253 | -0.253 | -0.253 | -0.253 | -0.253 |
| always ASK | +0.900 | +0.700 | +0.500 | +0.300 | +0.100 |
| static threshold, tuned with hindsight | +0.903 | +0.710 | +0.520 | +0.341 | +0.185 |
| static threshold, tuned on first 50 | +0.872 ± 0.032 | +0.679 ± 0.042 | +0.495 ± 0.028 | +0.316 ± 0.028 | +0.152 ± 0.038 |
| LinUCB | +0.876 ± 0.017 | +0.672 ± 0.021 | +0.463 ± 0.020 | +0.274 ± 0.018 | +0.087 ± 0.026 |
| LinTS | +0.869 ± 0.017 | +0.667 ± 0.016 | +0.470 ± 0.016 | +0.272 ± 0.018 | +0.091 ± 0.019 |
| eps-greedy | +0.833 ± 0.019 | +0.635 ± 0.015 | +0.439 ± 0.018 | +0.256 ± 0.017 | +0.088 ± 0.031 |
| oracle (best action per item) | +0.950 | +0.851 | +0.752 | +0.652 | +0.553 |

## How often a person is asked

| policy (share sent to a human) | c_ask=0.1 | c_ask=0.3 | c_ask=0.5 | c_ask=0.7 | c_ask=0.9 |
|---|---|---|---|---|---|
| always ASK | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| static threshold, tuned with hindsight | 0.97 | 0.95 | 0.95 | 0.87 | 0.73 |
| static threshold, tuned on first 50 | 0.91 | 0.89 | 0.86 | 0.79 | 0.71 |
| LinUCB | 0.97 | 0.96 | 0.93 | 0.89 | 0.83 |
| LinTS | 0.97 | 0.96 | 0.94 | 0.89 | 0.84 |
| eps-greedy | 0.94 | 0.91 | 0.88 | 0.84 | 0.77 |

**Reading:** LinUCB does not beat a static confidence threshold tuned on the first 50 items at c_ask=0.5 (+0.463 vs +0.495).

## Safety floor (advisor confidence < 0.3 => always ask), c_ask=0.5

| setting | LinUCB reward | unsafe automatic changes per 324-item stream |
|---|---|---|
| no floor | +0.471 ± 0.016 | 2.1 |
| floor 0.3 | +0.463 ± 0.020 | 2.5 |

## Second regime: the base predictor is the RULE ENGINE (107 server + Kid cases, 93.5% correct)

| policy (mean reward) | c_ask=0.3 | c_ask=0.5 | c_ask=0.7 |
|---|---|---|---|
| always AUTO | +0.850 | +0.850 | +0.850 |
| always ASK | +0.700 | +0.500 | +0.300 |
| LinUCB | +0.823 (asks 40%) | +0.775 (asks 31%) | +0.743 (asks 23%) |
| LinTS | +0.822 (asks 37%) | +0.785 (asks 25%) | +0.788 (asks 14%) |
| oracle | +0.980 | +0.967 | +0.954 |

Rule-engine mistakes by rule family: {'R0': 3, 'R1': 0, 'R2': 0, 'R3': 0, 'R4': 4, 'H1': 0} (only 7 in total - too few to learn from).

## Verdict

When the base predictor is weak (advisor, ~50%) the best policy is to ask almost always; when it is strong (rule engine, ~93%) the best policy is to act almost always. A bandit adds value only in between, and only with far more resolved feedback than the few hundred items available here. **Not integrated.** Revisit after the review queue has produced thousands of human resolutions.
