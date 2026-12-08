"""Run Experiment 4.   python -m research.run_graphprop            (dev split; graph built over dev stories only)
                      python -m research.run_graphprop --final    (locked holdout, once)"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
from research.common import CLASSES, REPORTS, dev_holdout, md_table, metrics  # noqa: E402
from research.graphprop import (adjacency, attention_operator, edge_homophily, entity_edges, knn_edges,  # noqa: E402
                                propagate, provenance_sizes, sgc_operator)
from research.run_bayesnet import cluster_bootstrap_diff  # noqa: E402
from ml.models import fit_predict_proba  # noqa: E402

VARIANTS = ["node features only", "SGC (K=2) on entity graph", "SGC (K=2) on kNN graph", "SGC (K=2) on both graphs",
            "[X, A X] on both graphs", "fixed-attention propagation on both graphs"]


def build(rows_sub, groups):
    ent = entity_edges(rows_sub)
    knn, emb = knn_edges(rows_sub, k=5, groups=groups)
    both = {**knn}
    for e, w in ent.items():
        both[e] = max(both.get(e, 0.0), min(1.0, 0.5 * w))
    return ent, knn, both, emb


def features_for(variant, X, ent, knn, both, emb, groups):
    n = len(X)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    A = lambda E: adjacency(n, E, drop_same_group=groups)         # never connect stories of the same near-duplicate group
    if variant == "node features only":
        return X
    if variant == "SGC (K=2) on entity graph":
        return propagate(sgc_operator(A(ent)), Z, 2)
    if variant == "SGC (K=2) on kNN graph":
        return propagate(sgc_operator(A(knn)), Z, 2)
    if variant == "SGC (K=2) on both graphs":
        return propagate(sgc_operator(A(both)), Z, 2)
    if variant == "[X, A X] on both graphs":
        return np.hstack([Z, propagate(sgc_operator(A(both)), Z, 1)])
    if variant == "fixed-attention propagation on both graphs":
        return np.hstack([Z, propagate(attention_operator(A(both), emb), Z, 1)])
    raise ValueError(variant)


def ens(Xtr, ytr, Xte, seed):
    return np.mean([fit_predict_proba(m, Xtr, ytr, Xte, seed) for m in ("xgboost", "random_forest", "logistic")], axis=0)


def main(seeds=(0, 1, 2)):
    rows, X, y, dev, hold, _ = dev_holdout()
    sub = [rows[i] for i in dev]
    groups = np.array([r["group"] for r in sub])
    Xd, yd = X[dev], y[dev]
    ent, knn, both, emb = build(sub, groups)
    valid = np.ones(len(dev), bool)
    hom = {}
    for name, E in (("shared named entities", ent), ("semantic 5-NN", knn), ("both", both)):
        obs, chance, n = edge_homophily(E, yd, valid, groups, True)
        obs_all, _, n_all = edge_homophily(E, yd, valid, groups, False)
        hom[name] = {"edges_between_groups": n, "same_action_share": obs, "chance": chance,
                     "edges_incl_same_group": n_all, "same_action_share_incl_same_group": obs_all}
    feats = {v: features_for(v, Xd, ent, knn, both, emb, groups) for v in VARIANTS}
    res, boot = {v: [] for v in VARIANTS}, {}
    for seed in seeds:
        P = {v: np.zeros((len(dev), len(CLASSES))) for v in VARIANTS}
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xd, yd, groups):
            for v in VARIANTS:
                P[v][te] = ens(feats[v][tr], yd[tr], feats[v][te], seed)
        for v in VARIANTS:
            res[v].append(metrics(yd, P[v]))
        if seed == seeds[0]:
            base = P["node features only"].argmax(1) == yd
            for v in VARIANTS[1:]:
                boot[v] = cluster_bootstrap_diff(P[v].argmax(1) == yd, base, groups)
    agg = {v: {m: float(np.mean([r[m] for r in rs])) for m in ("accuracy", "macro_f1", "log_loss")} for v, rs in res.items()}
    return hom, agg, boot, provenance_sizes(), {"nodes": len(dev), "entity_edges": len(ent), "knn_edges": len(knn)}


def lodo_check():
    """Does the attention-propagation gain survive when the test document's author was never seen in training?
    If the gain came from neighbours acting as a proxy for DOCUMENT STYLE, it will vanish (or reverse) here."""
    rows, X, y, dev, hold, _ = dev_holdout()
    sub = [rows[i] for i in dev]
    groups = np.array([r["group"] for r in sub])
    docs = np.array([r["doc"] for r in sub])
    Xd, yd = X[dev], y[dev]
    ent, knn, both, emb = build(sub, groups)
    out = {}
    for v in ("node features only", "[X, A X] on both graphs", "fixed-attention propagation on both graphs"):
        F_ = features_for(v, Xd, ent, knn, both, emb, groups)
        P = np.zeros((len(dev), len(CLASSES)))
        for d in sorted(set(docs)):
            te = np.where(docs == d)[0]
            bad = set(groups[te])
            tr = np.array([i for i in range(len(dev)) if docs[i] != d and groups[i] not in bad])
            P[te] = ens(F_[tr], yd[tr], F_[te], 0)
        out[v] = {"pooled": metrics(yd, P), "correct": (P.argmax(1) == yd)}
    same_doc = float(np.mean([docs[a] == docs[b] for (a, b) in knn if groups[a] != groups[b]]))
    base = out["node features only"]["correct"]
    res = {v: {"accuracy": d["pooled"]["accuracy"], "macro_f1": d["pooled"]["macro_f1"],
               "ci": ([0, 0, 0] if v == "node features only" else cluster_bootstrap_diff(d["correct"], base, groups))}
           for v, d in out.items()}
    return res, same_doc


def render(hom, agg, boot, prov, size, lodo=None):
    t0 = md_table(["metric", "value"], [[k.replace("_", " "), f"{v:.2f}" if isinstance(v, float) else v] for k, v in prov.items()])
    t1 = md_table(["graph over stories", "edges (between different groups)", "linked stories share the same action", "expected by chance",
                   "(incl. same-group edges: share)"],
                  [[k, v["edges_between_groups"], f"{v['same_action_share']:.2f}", f"{v['chance']:.2f}",
                    f"{v['same_action_share_incl_same_group']:.2f} over {v['edges_incl_same_group']}"] for k, v in hom.items()])
    t2 = md_table(["features", "accuracy", "macro-F1", "log-loss", "acc. vs node-only [95% cluster-bootstrap CI]"],
                  [[v, f"{a['accuracy']:.3f}", f"{a['macro_f1']:.3f}", f"{a['log_loss']:.3f}",
                    "-" if v not in boot else f"{boot[v][0]:+.3f} [{boot[v][1]:+.3f}, {boot[v][2]:+.3f}]"] for v, a in agg.items()])
    return ("# Experiment 4 - GNN / GAT premise test\n\n## 1. The real memory (provenance) graphs the system builds\n\n" + t0 +
            "\n\nEach session is a handful of cards; no component exceeds a few nodes. There is no graph here for a GNN to learn from.\n\n"
            f"## 2. Largest graph that can be built: {size['nodes']} dev stories linked by shared entities ({size['entity_edges']} edges) "
            f"and semantic neighbours ({size['knn_edges']} edges)\n\n### Do linked stories share an action? (edge homophily)\n\n" + t1 +
            "\n\n### Does message passing help? (ensemble of xgboost + random forest + logistic, 3 seeds of grouped 5-fold CV)\n\n" + t2 + "\n" +
            (_lodo_md(lodo) if lodo else ""))


def _lodo_md(lodo):
    res, same_doc = lodo
    t = md_table(["features", "accuracy", "macro-F1", "acc. vs node-only [95% CI]"],
                 [[v, f"{a['accuracy']:.3f}", f"{a['macro_f1']:.3f}",
                   "-" if v == "node features only" else f"{a['ci'][0]:+.3f} [{a['ci'][1]:+.3f}, {a['ci'][2]:+.3f}]"] for v, a in res.items()])
    return ("\n### Confound check: leave-one-document-out\n\n"
            f"{same_doc:.0%} of semantic-kNN edges join stories from the SAME document, so neighbour-averaged features can act as a "
            "proxy for document style. If the gain above were real graph signal it should survive when the test document is unseen:\n\n" + t + "\n")


if __name__ == "__main__":
    if "--final" in sys.argv:
        rows, X, y, dev, hold, _ = dev_holdout()
        groups_all = np.array([r["group"] for r in rows])
        ent, knn, both, emb = build(rows, groups_all)                         # holdout stories are nodes, labels never used
        out, correct = {}, {}
        for v in ("node features only", "SGC (K=2) on both graphs", "[X, A X] on both graphs",
                  "fixed-attention propagation on both graphs"):
            F_ = features_for(v, X, ent, knn, both, emb, groups_all)
            P = ens(F_[dev], y[dev], F_[hold], 0)
            out[v] = metrics(y[hold], P)
            correct[v] = P.argmax(1) == y[hold]
        g_hold = groups_all[hold]
        for v in out:
            if v != "node features only":
                out[v]["acc_diff_vs_node_only_ci95"] = cluster_bootstrap_diff(correct[v], correct["node features only"], g_hold)
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "phase3_graphprop_holdout.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=1, default=float)); sys.exit(0)
    hom, agg, boot, prov, size = main()
    lodo = lodo_check()
    txt = render(hom, agg, boot, prov, size, lodo)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase3_graphprop.md").write_text(txt)
    (REPORTS / "phase3_graphprop.json").write_text(json.dumps({"homophily": hom, "agg": agg, "boot": boot, "prov": prov, "lodo": lodo[0], "knn_same_document_share": lodo[1]}, indent=2, default=float))
    print(txt)
