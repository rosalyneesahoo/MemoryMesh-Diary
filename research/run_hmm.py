"""Experiment 2 on SYNTHETIC data (there are no real report streams in the seven documents).

    python -m research.run_hmm

Simulated world: a slot's true value changes at random times; sources of different reliability report it
(sometimes wrongly).  We compare policies that must say, at every moment, what the current value is.
Everything below demonstrates the METHOD under an assumed noise model - it is not evidence about real-world accuracy.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np

from app.belief import DEFAULT_ACCURACY, Report, current_belief, fit_em
from app.config import BASE_TRUST
from research.common import REPORTS, md_table

T = 365
POOL = ["v0", "v1", "v2", "v3"]
SRC = ["verified_admin", "internal_database", "known_user", "unknown_user", "outdated_document"]
SRC_W = np.array([0.15, 0.25, 0.30, 0.20, 0.10])


@dataclass
class World:
    name: str
    acc: dict
    change_rate: float          # true changes per day
    report_rate: float          # reports per day
    stale_prob: float = 0.0     # outdated docs report a STALE value (systematic error the model does not know about)


WORLDS = [World("A  matched noise model", dict(DEFAULT_ACCURACY), 1 / 60, 0.15),
          World("B  mis-specified (sources worse than assumed, faster changes, stale docs)",
                {"verified_admin": 0.92, "internal_database": 0.78, "known_user": 0.60, "unknown_user": 0.45,
                 "outdated_document": 0.30}, 1 / 30, 0.15, 0.6),
          World("C  sparse and noisy (few reports)", {"verified_admin": 0.9, "internal_database": 0.8,
                                                      "known_user": 0.65, "unknown_user": 0.5, "outdated_document": 0.35},
                1 / 60, 0.04)]


def simulate(world: World, rng) -> tuple[np.ndarray, list[Report]]:
    truth = np.empty(T, dtype=int)
    cur = rng.randint(len(POOL))
    changes = set(np.where(rng.rand(T) < world.change_rate)[0].tolist())
    for d in range(T):
        if d in changes:
            cur = rng.choice([i for i in range(len(POOL)) if i != cur])
        truth[d] = cur
    reports = []
    for d in np.where(rng.rand(T) < world.report_rate)[0]:
        s = SRC[rng.choice(len(SRC), p=SRC_W)]
        if s == "outdated_document" and rng.rand() < world.stale_prob:
            v = truth[max(0, d - rng.randint(30, 120))]                    # repeats an old state
        elif rng.rand() < world.acc[s]:
            v = truth[d]
        else:
            v = rng.choice([i for i in range(len(POOL)) if i != truth[d]])
        reports.append(Report(float(d), POOL[v], s))
    return truth, reports


# ---------------------------------------------------------------- policies: reports -> predicted value after each report
def p_latest(reports):
    return [r.value for r in reports]


def p_rule_trust(reports, small_gap=0.10, min_trust=0.50):
    """Phase 1 style: a new value replaces the current one only if its source is trusted enough relative to it."""
    out, cur, t_cur = [], None, 0.0
    for r in reports:
        t = BASE_TRUST[r.source]
        if cur is None or r.value == cur:
            cur, t_cur = r.value, max(t_cur, t) if cur == r.value else t
        elif t >= min_trust and t >= t_cur - small_gap:
            cur, t_cur = r.value, t
        out.append(cur)
    return out


def p_vote(reports, window=5):
    out = []
    for i in range(len(reports)):
        w = {}
        for r in reports[max(0, i - window + 1): i + 1]:
            a = DEFAULT_ACCURACY[r.source]
            w[r.value] = w.get(r.value, 0.0) + np.log(a / (1 - a))
        out.append(max(w, key=w.get))
    return out


def p_hmm(reports, acc, lam):
    from app.belief import forward_backward
    if not reports:
        return []
    values, alpha, _, _ = forward_backward(reports, acc, lam, POOL)
    return [values[int(a.argmax())] for a in alpha]


def daily(reports, preds, truth):
    """Predicted value per day = the policy's output after the latest report on or before that day."""
    pred = np.full(T, -1)
    j = -1
    rd = [int(r.day) for r in reports]
    for d in range(T):
        while j + 1 < len(reports) and rd[j + 1] <= d:
            j += 1
        if j >= 0:
            pred[d] = POOL.index(preds[j])
    return pred


def score(truth, pred):
    m = pred >= 0
    acc = float((pred[m] == truth[m]).mean()) if m.any() else 0.0
    chg = [d for d in range(1, T) if truth[d] != truth[d - 1]]
    det, delays = 0, []
    for k, c in enumerate(chg):
        end = chg[k + 1] if k + 1 < len(chg) else T
        hit = np.where(pred[c:end] == truth[c])[0]
        if len(hit):
            det += 1; delays.append(int(hit[0]))
    flips = int(((pred[1:] != pred[:-1]) & (pred[1:] >= 0) & (pred[:-1] >= 0)).sum())
    return acc, det, len(chg), delays, flips


def run(n_test=300, n_train=200, seed=0):
    rng = np.random.RandomState(seed)
    out = {}
    for w in WORLDS:
        train = [simulate(w, rng)[1] for _ in range(n_train)]
        acc_em, lam_em = fit_em(train, DEFAULT_ACCURACY, 1 / 90, iters=25, values=POOL)
        policies = {"latest wins": p_latest, "trust rule (Phase 1 style)": p_rule_trust, "weighted vote (last 5)": p_vote,
                    "HMM, assumed defaults": lambda r: p_hmm(r, DEFAULT_ACCURACY, 1 / 90),
                    "HMM, parameters learned by EM": lambda r: p_hmm(r, acc_em, lam_em),
                    "HMM, oracle parameters": lambda r: p_hmm(r, w.acc, w.change_rate)}
        per = {k: {"acc": [], "det": 0, "chg": 0, "delay": [], "flips": []} for k in policies}
        true_flips = []
        for _ in range(n_test):
            truth, reps = simulate(w, rng)
            if len(reps) < 2:
                continue
            true_flips.append(int((truth[1:] != truth[:-1]).sum()))
            for k, f in policies.items():
                a, d, c, dl, fl = score(truth, daily(reps, f(reps), truth))
                per[k]["acc"].append(a); per[k]["det"] += d; per[k]["chg"] += c
                per[k]["delay"] += dl; per[k]["flips"].append(fl)
        out[w.name] = {"policies": {}, "true_flips_per_year": float(np.mean(true_flips)),
                       "em": {"learned_accuracy": acc_em, "learned_change_rate": lam_em,
                              "true_accuracy": w.acc, "true_change_rate": w.change_rate}}
        for k, v in per.items():
            a = np.array(v["acc"])
            bs = [rng.choice(a, len(a)).mean() for _ in range(1000)]
            out[w.name]["policies"][k] = {"accuracy": float(a.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                          "change_detection_rate": v["det"] / max(1, v["chg"]),
                                          "mean_delay_days": float(np.mean(v["delay"])) if v["delay"] else None,
                                          "flips_per_year": float(np.mean(v["flips"]))}
    return out


def report(res):
    parts = ["# Experiment 2 - HMM belief tracker (SYNTHETIC data)\n",
             "Time-averaged accuracy of 'what is the current value?' over 365 simulated days, 300 entities per world. "
             "A *flip* is a change in the predicted value; the true number of changes is shown for reference.\n"]
    for name, r in res.items():
        rows = [[k, f"{v['accuracy']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]", f"{v['change_detection_rate']:.2f}",
                 "-" if v["mean_delay_days"] is None else f"{v['mean_delay_days']:.1f}", f"{v['flips_per_year']:.1f}"]
                for k, v in r["policies"].items()]
        parts += [f"## World {name}\n", f"true changes per year: {r['true_flips_per_year']:.1f}\n",
                  md_table(["policy", "accuracy [95% CI]", "changes detected", "mean delay (days)", "flips / year"], rows), ""]
        em = r["em"]
        parts += [md_table(["source", "true accuracy", "learned by EM (no labels)"],
                           [[s, f"{em['true_accuracy'][s]:.2f}", f"{em['learned_accuracy'][s]:.2f}"] for s in SRC] +
                           [["change rate / day", f"{em['true_change_rate']:.4f}", f"{em['learned_change_rate']:.4f}"]]), ""]
    return "\n".join(parts)


if __name__ == "__main__":
    res = run()
    txt = report(res)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase3_hmm.md").write_text(txt)
    (REPORTS / "phase3_hmm.json").write_text(json.dumps(res, indent=2))
    print(txt)
