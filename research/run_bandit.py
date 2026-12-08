"""Run Experiment 3.   python -m research.run_bandit           (dev split)
                      python -m research.run_bandit --final   (locked holdout, once)"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from research.bandit import ASK, AUTO, EpsGreedy, LinTS, LinUCB, context_matrix, reward_matrix, run_stream, static_threshold  # noqa: E402
from research.common import CLASSES, REPORTS, dev_holdout, md_table, oof_probs  # noqa: E402
from ml.advisor_hold import holdout_probs  # noqa: E402

C_ASK = [0.1, 0.3, 0.5, 0.7, 0.9]
FLOOR = 0.30


def policies(d, floor, seed):
    return {"LinUCB": LinUCB(d, alpha=0.5, floor=floor, seed=seed), "LinTS": LinTS(d, floor=floor, seed=seed),
            "eps-greedy": EpsGreedy(d, eps=0.1, floor=floor, seed=seed)}


def evaluate(C, R, conf, n_orders=30, floor=FLOOR):
    n = len(R)
    out = {}
    fixed = {"always AUTO": R[:, AUTO].mean(), "always ASK": R[:, ASK].mean(), "oracle (best action per item)": R.max(1).mean()}
    taus = np.linspace(0.2, 0.9, 36)
    best_tau = max(taus, key=lambda t: R[np.arange(n), static_threshold(conf, t)].mean())
    fixed["static threshold, tuned with hindsight"] = R[np.arange(n), static_threshold(conf, best_tau)].mean()
    runs = {k: [] for k in ["LinUCB", "LinTS", "eps-greedy", "static threshold, tuned on first 50"]}
    asks = {k: [] for k in runs}
    for s in range(n_orders):
        order = np.random.RandomState(s).permutation(n)
        for k, pol in policies(C.shape[1], floor, s).items():
            tot, ar, _ = run_stream(pol, C, R, conf, order)
            runs[k].append(tot.mean()); asks[k].append(ar)
        first = order[:50]
        t0 = max(taus, key=lambda t: R[first, static_threshold(conf[first], t)].mean())
        rest = order[50:]
        runs["static threshold, tuned on first 50"].append(R[rest, static_threshold(conf[rest], t0)].mean())
        asks["static threshold, tuned on first 50"].append(float((conf[rest] < t0).mean()))
    for k, v in runs.items():
        out[k] = {"reward": float(np.mean(v)), "sd": float(np.std(v)), "ask_rate": float(np.mean(asks[k]))}
    ask_fixed = {"always AUTO": 0.0, "always ASK": 1.0, "static threshold, tuned with hindsight": float((conf < best_tau).mean()),
                 "oracle (best action per item)": float((R[:, ASK] > R[:, AUTO]).mean())}
    for k, v in fixed.items():
        out[k] = {"reward": float(v), "sd": 0.0, "ask_rate": ask_fixed[k]}
    out["_best_tau"] = float(best_tau)
    return out


def main():
    rows, X, y, dev, hold, _ = dev_holdout()
    P = oof_probs("ensemble", 0)
    Pd, Cd = P[dev], context_matrix(P[dev], X[dev])
    pred, conf = Pd.argmax(1), Pd.max(1)
    res = {}
    for c in C_ASK:
        R = reward_matrix(y[dev], pred, c_ask=c)
        res[str(c)] = evaluate(Cd, R, conf)
    # effect of the hard safety floor at the default cost
    R = reward_matrix(y[dev], pred, 0.5)
    no_floor = evaluate(Cd, R, conf, floor=0.0)
    unsafe = {}
    for fl in (0.0, FLOOR):
        u = []
        for s in range(30):
            pol = LinUCB(Cd.shape[1], 0.5, floor=fl, seed=s)
            order = np.random.RandomState(s).permutation(len(R))
            n_unsafe = 0
            for i in order:
                a = pol.act(Cd[i], conf[i]); pol.update(Cd[i], a, R[i, a])
                n_unsafe += (a == AUTO and R[i, AUTO] < -1.5)
            u.append(n_unsafe)
        unsafe[fl] = float(np.mean(u))
    return res, no_floor, unsafe, len(dev)


def render(res, no_floor, unsafe, n):
    f = lambda v: f"{v['reward']:+.3f}" + (f" ± {v['sd']:.3f}" if v["sd"] else "")
    names = ["always AUTO", "always ASK", "static threshold, tuned with hindsight", "static threshold, tuned on first 50",
             "LinUCB", "LinTS", "eps-greedy", "oracle (best action per item)"]
    t = md_table(["policy (mean reward per decision)"] + [f"c_ask={c}" for c in C_ASK],
                 [[k] + [f(res[str(c)][k]) for c in C_ASK] for k in names])
    ask = md_table(["policy (share sent to a human)"] + [f"c_ask={c}" for c in C_ASK],
                   [[k] + [f"{res[str(c)][k]['ask_rate']:.2f}" for c in C_ASK] for k in names[:-1] if k != "always AUTO"])
    d = res["0.5"]
    verdict = ("LinUCB " + ("beats" if d["LinUCB"]["reward"] > d["static threshold, tuned on first 50"]["reward"] else "does not beat")
               + f" a static confidence threshold tuned on the first 50 items at c_ask=0.5 "
               f"({d['LinUCB']['reward']:+.3f} vs {d['static threshold, tuned on first 50']['reward']:+.3f}).")
    return (f"# Experiment 3 - contextual bandit for 'act or ask a human?' (dev split, n={n}, 30 random arrival orders)\n\n"
            "Rewards are ASSUMPTIONS (see research/bandit.py): auto-right +1, auto-wrong -1, auto-unsafe-change -3, "
            "ask = 1 - c_ask.\n\n## Mean reward per decision\n\n" + t + "\n\n## How often a person is asked\n\n" + ask +
            f"\n\n**Reading:** {verdict}\n\n## Safety floor (advisor confidence < {FLOOR} => always ask), c_ask=0.5\n\n" +
            md_table(["setting", "LinUCB reward", "unsafe automatic changes per 324-item stream"],
                     [["no floor", f(no_floor['LinUCB']), f"{unsafe[0.0]:.1f}"],
                      [f"floor {FLOOR}", f(res['0.5']['LinUCB']), f"{unsafe[FLOOR]:.1f}"]]) + "\n")


def final():
    rows, X, y, dev, hold, _ = dev_holdout()
    P = oof_probs("ensemble", 0)
    Ph = holdout_probs()                                   # advisor trained on dev, predicting the holdout
    Cd, Ch = context_matrix(P[dev], X[dev]), context_matrix(Ph, X[hold])
    out = {}
    for c in (0.3, 0.5, 0.7):
        Rd = reward_matrix(y[dev], P[dev].argmax(1), c)
        Rh = reward_matrix(y[hold], Ph.argmax(1), c)
        confd, confh = P[dev].max(1), Ph.max(1)
        pol = LinUCB(Cd.shape[1], 0.5, floor=FLOOR, seed=0)
        for _ in range(3):                                 # three passes over the dev stream, bandit feedback only
            for i in np.random.RandomState(_).permutation(len(dev)):
                a = pol.act(Cd[i], confd[i]); pol.update(Cd[i], a, Rd[i, a])
        acts = np.array([pol.act(Ch[i], confh[i], explore=False) for i in range(len(hold))])
        taus = np.linspace(0.2, 0.9, 36)
        tau = max(taus, key=lambda t: Rd[np.arange(len(dev)), static_threshold(confd, t)].mean())
        out[str(c)] = {"LinUCB (frozen)": float(Rh[np.arange(len(hold)), acts].mean()),
                       "static threshold (tuned on dev)": float(Rh[np.arange(len(hold)), static_threshold(confh, tau)].mean()),
                       "always AUTO": float(Rh[:, AUTO].mean()), "always ASK": float(Rh[:, ASK].mean()),
                       "oracle": float(Rh.max(1).mean()), "LinUCB ask rate": float((acts == ASK).mean()), "tau": float(tau)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase3_bandit_holdout.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# Second regime: the base predictor is the RULE ENGINE (accurate), not the weak advisor.
# ---------------------------------------------------------------------------------------------------------------
RULE_FAMILIES = ["R0", "R1", "R2", "R3", "R4", "H1"]


def rules_regime(c_ask: float = 0.5, n_orders: int = 30):
    from eval.run_eval import load_cases, run_case
    from eval.run_kid import run as run_kid
    from ml.common import CIDX
    items = []
    for r in load_cases(split="all"):
        o = run_case(r, "rules"); items.append((o["expected"], o["got"], o["rule"], o["features"], o["trust"], o["similarity"]))
    for o in run_kid("rules"):
        items.append((o["expected"], o["got"], o["rule"], o["features"], o["trust"], o["similarity"]))
    y = np.array([CIDX[e] for e, *_ in items]); pred = np.array([CIDX.get(g, CIDX["FLAG_FOR_REVIEW"]) for _, g, *_ in items])
    C = np.array([[1.0, t or 0.0, s or 0.0, float(f.get("update_signal", 0)), float(f.get("has_context", 0)),
                   float(f.get("trust_gap", 0) or 0)] + [float(rule.startswith(k)) for k in RULE_FAMILIES]
                  for _, _, rule, f, t, s in items])
    conf = np.ones(len(items))
    R = reward_matrix(y, pred, c_ask)
    out = {"n": len(items), "rule_engine_accuracy": float((pred == y).mean())}
    out["always AUTO"], out["always ASK"], out["oracle"] = float(R[:, 0].mean()), float(R[:, 1].mean()), float(R.max(1).mean())
    for name, mk in (("LinUCB", lambda s: LinUCB(C.shape[1], 0.5, seed=s)), ("LinTS", lambda s: LinTS(C.shape[1], seed=s))):
        v, a = [], []
        for s in range(n_orders):
            tot, ar, _ = run_stream(mk(s), C, R, conf, np.random.RandomState(s).permutation(len(R)))
            v.append(tot.mean()); a.append(ar)
        out[name] = {"reward": float(np.mean(v)), "sd": float(np.std(v)), "ask_rate": float(np.mean(a))}
    out["wrong_by_rule_family"] = {k: int(sum(1 for (e, g, rule, *_ ) in items if rule.startswith(k) and e != g)) for k in RULE_FAMILIES}
    return out


if __name__ == "__main__":
    if "--final" in sys.argv:
        final(); sys.exit(0)
    res, nf, un, n = main()
    txt = render(res, nf, un, n)
    rr = {str(c): rules_regime(c) for c in (0.3, 0.5, 0.7)}
    txt += ("\n## Second regime: the base predictor is the RULE ENGINE (107 server + Kid cases, "
            f"{rr['0.5']['rule_engine_accuracy']:.1%} correct)\n\n" +
            md_table(["policy (mean reward)"] + [f"c_ask={c}" for c in rr],
                     [["always AUTO"] + [f"{rr[c]['always AUTO']:+.3f}" for c in rr],
                      ["always ASK"] + [f"{rr[c]['always ASK']:+.3f}" for c in rr],
                      ["LinUCB"] + [f"{rr[c]['LinUCB']['reward']:+.3f} (asks {rr[c]['LinUCB']['ask_rate']:.0%})" for c in rr],
                      ["LinTS"] + [f"{rr[c]['LinTS']['reward']:+.3f} (asks {rr[c]['LinTS']['ask_rate']:.0%})" for c in rr],
                      ["oracle"] + [f"{rr[c]['oracle']:+.3f}" for c in rr]]) +
            f"\n\nRule-engine mistakes by rule family: {rr['0.5']['wrong_by_rule_family']} (only 7 in total - too few to learn from).\n\n"
            "## Verdict\n\nWhen the base predictor is weak (advisor, ~50%) the best policy is to ask almost always; when it is strong "
            "(rule engine, ~93%) the best policy is to act almost always. A bandit adds value only in between, and only with far more "
            "resolved feedback than the few hundred items available here. **Not integrated.** Revisit after the review queue has produced "
            "thousands of human resolutions.\n")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase3_bandit.md").write_text(txt)
    (REPORTS / "phase3_bandit.json").write_text(json.dumps({"results": res, "no_floor": nf, "unsafe": {str(k): v for k, v in un.items()}}, indent=2))
    print(txt)


