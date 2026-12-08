# SHAP summary (XGBoost member, trained on all stories)

Features computed with embeddings=`hashing-fallback`, NLI=`rule-based-fallback`.

Mean |SHAP| = average influence on the model's output. These explain the MODEL, not the truth: a feature that matters here may simply be a word-cue that correlates with the label in these documents.

## Top 15 features overall

| rank | feature | mean abs SHAP |
|---|---|---|
| 1 | `trust_claim` | 0.400 |
| 2 | `trust_gap` | 0.296 |
| 3 | `sim_mean` | 0.294 |
| 4 | `delta_start_years` | 0.277 |
| 5 | `sim_max` | 0.258 |
| 6 | `claim_len` | 0.233 |
| 7 | `cue_update_claim` | 0.233 |
| 8 | `n_new_proper` | 0.203 |
| 9 | `tok_jaccard` | 0.159 |
| 10 | `old_len` | 0.159 |
| 11 | `old_in_claim` | 0.158 |
| 12 | `has_claim_date` | 0.150 |
| 13 | `proper_overlap` | 0.141 |
| 14 | `n_dropped_tokens` | 0.133 |
| 15 | `n_new_tokens` | 0.130 |

## Top 5 features per action (positive = pushes TOWARD that action)

**REPLACE**: `cue_update_claim` (-0.78), `delta_start_years` (-0.46), `has_claim_date` (-0.44), `claim_len` (-0.22), `trust_gap` (-0.20)

**MODIFY**: `trust_claim` (-1.33), `sim_mean` (-0.98), `trust_gap` (-0.80), `old_in_claim` (-0.32), `old_len` (-0.31)

**COEXIST**: `cue_update_claim` (-0.34), `n_new_proper` (-0.30), `sim_max` (-0.24), `past_minus_update` (-0.24), `claim_len` (-0.23)

**REJECT**: `trust_claim` (-0.66), `trust_gap` (-0.62), `claim_len` (-0.46), `delta_start_years` (-0.31), `sim_max` (-0.24)

**FLAG_FOR_REVIEW**: `trust_claim` (-0.39), `sim_max` (-0.31), `claim_len` (-0.25), `n_new_proper` (-0.20), `old_len` (-0.15)

**ADD_NEW**: `cue_addition_claim` (-0.50), `sim_max` (-0.33), `n_new_proper` (-0.30), `nli_contra` (-0.28), `n_new_tokens` (-0.26)

**LINK_SUPPORT**: `delta_start_years` (-0.42), `has_claim_date` (-0.41), `sim_max` (-0.39), `n_new_proper` (-0.34), `claim_len` (-0.32)
