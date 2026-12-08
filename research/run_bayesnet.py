"""Run Experiment 1.   python -m research.run_bayesnet            (dev split only)
                      python -m research.run_bayesnet --final    (locked holdout, once)"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
from research.bayesnet import BN, CUE_VARS, STATE_NAMES, corroboration_bn_posterior, corroboration_posterior  # noqa: E402
from research.common import (CLASSES, F, REPORTS, dev_holdout, md_table, metrics, oof_probs)  # noqa: E402
from ml.models import fit_predict_proba  # noqa: E402

VAR_FEATURES = {
    "CT": ["trust_claim", "claim_low_trust", "claim_high_trust", "trust_gap", "both_high_trust", "no_source_cue",
           "low_trust_and_update", "equal_trust_conflict"],
    "OT": ["trust_old", "old_high_trust", "trust_gap", "both_high_trust", "equal_trust_conflict"],
    "TIME": ["has_claim_date", "has_old_date", "delta_start_years", "claim_ends_before_old_starts", "same_day",
             "claim_date_span_years"],
    "UPD": ["cue_update_claim", "low_trust_and_update", "update_and_stakes", "past_minus_update"],
    "PAST": ["cue_past_claim", "cue_past_old", "past_minus_update"],
    "SCOPE": ["cue_scope_claim", "claim_adds_scope_not_in_old", "old_scope_cue", "cue_scope_old"],
    "ADD": ["cue_addition_claim"],
    "HEDGE": ["cue_hedge_claim", "hypothetical", "cue_vague_claim", "cue_sarcasm_claim", "missing_detail", "cue_hedge_old"],
    "STAKES": ["cue_high_stakes_claim", "cue_high_stakes_old", "update_and_stakes"],
    "SAME": ["same_subject", "first_proper_match"], "DUP": ["claim_in_old_ge_08", "claim_subset_of_old", "claim_in_old"],
    "REFINE": ["typo_like", "extends_old_token", "cue_correction_claim"],
    "OTHERP": ["n_new_proper", "proper_overlap", "cue_other_person_claim"],
    "EVID": ["evidence_claim", "evidence_old"], "NUMD": ["numbers_differ", "num_log_ratio", "n_num_old", "n_num_claim"],
    "NEG": ["cue_negation_claim"],
}
ALL_VARS = ["CT", "OT", "TIME"] + CUE_VARS
SCENARIOS = {"nothing hidden": [], "no source-trust info": ["CT", "OT"], "no dates": ["TIME"],
             "no wording cues": list(CUE_VARS)}


def cluster_bootstrap_diff(a_correct, b_correct, groups, n=2000, seed=0):
    """95% CI for mean(a) - mean(b), resampling whole near-duplicate GROUPS (stories in a group are not independent)."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    d = a_correct.astype(float) - b_correct.astype(float)
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        vals.append(d[pick].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def mask_features(X, hidden, fill):
    Xm = X.copy()
    for v in hidden:
        for n in VAR_FEATURES.get(v, []):
            Xm[:, F[n]] = fill[F[n]]
    return Xm


def structured_ml_probas(Xtr, ytr, Xte_list, seed):
    """XGBoost + RF + logistic on the numeric features (no text member) -> predictions for several masked test sets."""
    outs = [np.zeros((len(Xt), len(CLASSES))) for Xt in Xte_list]
    for name in ("xgboost", "random_forest", "logistic"):
        for k, Xt in enumerate(Xte_list):
            outs[k] += fit_predict_proba(name, Xtr, ytr, Xt, seed) / 3
    return outs


def cv_compare(seeds=(0, 1, 2)):
    rows, X, y, dev, hold, _ = dev_holdout()
    groups = np.array([rows[i]["group"] for i in dev])
    kinds = ["naive", "trust_parents", "knowledge", "learned"]
    rng = np.random.RandomState(7)
    random_sets = [list(rng.choice(ALL_VARS, 5, replace=False)) for _ in range(6)]
    res = {k: [] for k in kinds + ["ensemble", "bn+ensemble"]}
    mask_res = {s: {"bn": [], "ml": []} for s in list(SCENARIOS) + ["5 random variables hidden"]}
    boot = {}
    for seed in seeds:
        Pbn = {k: np.zeros((len(y), len(CLASSES))) for k in kinds}
        Pens = oof_probs("ensemble", seed)
        mb = {s: np.zeros((len(y), len(CLASSES))) for s in mask_res}
        mm = {s: np.zeros((len(y), len(CLASSES))) for s in mask_res}
        rand_bn, rand_ml = [], []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(dev, y[dev], groups):
            tri, tei = dev[tr], dev[te]
            models = {k: BN(k).fit(X[tri], y[tri]) for k in kinds}
            for k in kinds:
                Pbn[k][tei] = models[k].predict_proba(X[tei])
            fill = X[tri].mean(0)
            names = list(SCENARIOS.items())
            Xs = [mask_features(X[tei], h, fill) for _, h in names] + [mask_features(X[tei], h, fill) for h in random_sets]
            outs = structured_ml_probas(X[tri], y[tri], Xs, seed)
            for (s, h), P in zip(names, outs[:len(names)]):
                mb[s][tei] = models["trust_parents"].predict_proba(X[tei], hide=h)
                mm[s][tei] = P
            rb = np.mean([models["trust_parents"].predict_proba(X[tei], hide=h) for h in random_sets], axis=0)
            rm = np.mean(outs[len(names):], axis=0)
            mb["5 random variables hidden"][tei], mm["5 random variables hidden"][tei] = rb, rm
        for k in kinds:
            res[k].append(metrics(y[dev], Pbn[k][dev]))
        res["ensemble"].append(metrics(y[dev], Pens[dev]))
        res["bn+ensemble"].append(metrics(y[dev], (Pens[dev] + Pbn["trust_parents"][dev]) / 2))
        for s in mask_res:
            mask_res[s]["bn"].append(metrics(y[dev], mb[s][dev])["accuracy"])
            mask_res[s]["ml"].append(metrics(y[dev], mm[s][dev])["accuracy"])
            if seed == seeds[0]:
                boot[s] = cluster_bootstrap_diff((mb[s][dev].argmax(1) == y[dev]), (mm[s][dev].argmax(1) == y[dev]), groups)
    agg = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))] for m in v[0] if m != "n"}
           for k, v in res.items()}
    mask = {s: {k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items()} for s, d in mask_res.items()}
    for s in mask:
        mask[s]["ci"] = boot[s]
    return agg, mask


def report(agg, mask):
    f = lambda a: f"{a[0]:.3f}"
    t1 = md_table(["model", "accuracy", "macro-F1", "log-loss", "ECE", "unsafe mutation", "missed change"],
                  [[k, f(v["accuracy"]), f(v["macro_f1"]), f(v["log_loss"]), f(v["ece"]),
                    f(v["unsafe_mutation_rate"]), f(v["missed_change_rate"])] for k, v in agg.items()])
    t2 = md_table(["scenario (evidence removed at test time)", "Bayesian net (trust_parents)", "structured ML (mean-imputed)", "BN minus ML [95% CI, seed 0]", "clearly different?"],
                  [[s, f(v["bn"]), f(v["ml"]), f"{v['ci'][0]:+.3f} [{v['ci'][1]:+.3f}, {v['ci'][2]:+.3f}]",
                    "yes" if v["ci"][1] > 0 or v["ci"][2] < 0 else "no (CI spans 0)"] for s, v in mask.items()])
    ind = md_table(["situation (prior 0.5, each report 70% reliable)", "posterior the claim is true"],
                   [["3 independent reports", f"{corroboration_posterior(0.5, [0.7]*3):.3f}"],
                    ["3 copies of ONE report (shared origin)", f"{corroboration_posterior(0.5, [0.7]*3, [0,0,0]):.3f}"],
                    ["same two cases via explicit network enumeration",
                     f"{corroboration_bn_posterior(0.5, 0.7, 3, False):.3f} / {corroboration_bn_posterior(0.5, 0.7, 3, True):.3f}"]])
    return ("# Experiment 1 - Bayesian Network (dev split, 3 seeds of grouped 5-fold CV)\n\n"
            "## Accuracy and uncertainty quality\n\n" + t1 +
            "\n\n## Missing evidence: exact marginalisation vs imputation\n\n" + t2 +
            "\n\n## Dependent evidence\n\n" + ind + "\n")


if __name__ == "__main__":
    if "--final" in sys.argv:
        rows, X, y, dev, hold, _ = dev_holdout()
        bn = BN("trust_parents").fit(X[dev], y[dev])
        ens = np.mean([fit_predict_proba(m, X[dev], y[dev], X[hold]) for m in ("xgboost", "random_forest", "logistic")], axis=0)
        out = {"bn_trust_parents": metrics(y[hold], bn.predict_proba(X[hold])), "structured_ml": metrics(y[hold], ens),
               "bn+structured_ml": metrics(y[hold], (bn.predict_proba(X[hold]) + ens) / 2)}
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "phase3_bayesnet_holdout.json").write_text(json.dumps(out, indent=2))
        print(json.dumps({k: {m: round(v, 3) for m, v in d.items()} for k, d in out.items()}, indent=1)); sys.exit(0)
    agg, mask = cv_compare()
    txt = report(agg, mask)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase3_bayesnet.md").write_text(txt)
    (REPORTS / "phase3_bayesnet.json").write_text(json.dumps({"cv": agg, "masking": mask}, indent=2))
    print(txt)
