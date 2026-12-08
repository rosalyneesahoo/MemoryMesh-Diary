"""Phase 2, Step 12.2-12.3: learn the decision from data and compare it to the rules.

    python -m ml.train                # runs all experiments, writes reports/ and models/

Protocols (all split BY GROUP so near-duplicate stories never straddle train/test):
  A. repeated StratifiedGroupKFold (5 folds x 3 seeds)         - overall estimate
  B. leave-one-DOCUMENT-out (train on 6 docs, test on the 7th) - robustness to a new author/layout
  C. Kid doc's own protocol: train on the other docs + Kid Practice, score Kid Hidden ONCE
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.features import FEATURE_NAMES  # noqa: E402
from ml.common import (CIDX, CLASSES, MUTATING, ROOT, build_matrix, ece, final_holdout_mask, load_stories,  # noqa: E402
                       macro_f1, safety)
from ml.models import MODEL_NAMES, fit_predict_proba  # noqa: E402

REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def text_of(r):
    return " ".join(r["old"]) + " [SEP] " + r["claim"] + " " + r.get("claim_meta", "")


def tfidf_proba(train_rows, ytr, test_rows):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A = vec.fit_transform([text_of(r) for r in train_rows])
    present = sorted(set(ytr.tolist()))
    m = LogisticRegression(C=3.0, max_iter=3000, class_weight="balanced").fit(A, [present.index(c) for c in ytr])
    p = m.predict_proba(vec.transform([text_of(r) for r in test_rows]))
    out = np.zeros((p.shape[0], len(CLASSES)))
    out[:, present] = p
    return out


def score(y, proba) -> dict:
    pred = proba.argmax(1)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()), "macro_f1": macro_f1(y, pred),
            **safety(y, pred)}


ENSEMBLES = {"ensemble": ["xgboost", "random_forest", "logistic", "tfidf_text"]}
ALL_MODELS = MODEL_NAMES + ["tfidf_text", "ensemble"]


def make_predict(rows, X, y):
    def predict(name, tr, te, seed=0):
        if name == "tfidf_text":
            return tfidf_proba([rows[i] for i in tr], y[tr], [rows[i] for i in te])
        if name in ENSEMBLES:
            return np.mean([predict(m, tr, te, seed) for m in ENSEMBLES[name]], axis=0)
        return fit_predict_proba(name, X[tr], y[tr], X[te], seed)
    return predict


def run(models=ALL_MODELS, seeds=(0, 1, 2), verbose=True):
    """Development experiments on the 80% development split (the 20% final holdout is never touched here)."""
    all_rows = load_stories()
    keep = ~final_holdout_mask(all_rows)
    rows = [r for r, k in zip(all_rows, keep) if k]
    X, y, emb_name, nli_name = build_matrix(rows)
    groups = np.array([r["group"] for r in rows])
    docs = np.array([r["doc"] for r in rows])
    out = {"backends": {"embeddings": emb_name, "nli": nli_name}, "n_stories_dev": len(rows), "n_stories_total": len(all_rows),
           "n_features": len(FEATURE_NAMES)}

    predict = make_predict(rows, X, y)

    # ---------------------------------------------------------------- A. grouped CV
    A, oof = {}, {}
    for name in models:
        accs, f1s, uns, mis, ece_l = [], [], [], [], []
        for seed in seeds:
            P = np.zeros((len(y), len(CLASSES)))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
                P[te] = predict(name, tr, te, seed)
            s = score(y, P)
            accs.append(s["accuracy"]); f1s.append(s["macro_f1"]); uns.append(s["unsafe_mutation_rate"])
            mis.append(s["missed_change_rate"]); ece_l.append(ece(P, y))
            oof[name] = P if seed == seeds[0] else oof[name]
        A[name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in
                   dict(accuracy=accs, macro_f1=f1s, unsafe_mutation_rate=uns, missed_change_rate=mis, ece=ece_l).items()}
        if verbose:
            print(f"[A] {name:14} acc {A[name]['accuracy'][0]:.3f}  macroF1 {A[name]['macro_f1'][0]:.3f}  "
                  f"unsafe {A[name]['unsafe_mutation_rate'][0]:.3f}  missed {A[name]['missed_change_rate'][0]:.3f}")
    out["grouped_cv"] = A

    # ---------------------------------------------------------------- B. leave-one-document-out
    B = {}
    for name in models:
        per_doc, P = {}, np.zeros((len(y), len(CLASSES)))
        for d in sorted(set(docs)):
            te = np.where(docs == d)[0]
            bad = set(groups[te])
            tr = np.array([i for i in range(len(y)) if docs[i] != d and groups[i] not in bad])
            P[te] = predict(name, tr, te)
            per_doc[d] = score(y[te], P[te])
        B[name] = {"per_doc": per_doc, "pooled": score(y, P),
                   "mean_doc_macro_f1": float(np.mean([v["macro_f1"] for v in per_doc.values()]))}
        if verbose:
            print(f"[B] {name:14} pooled acc {B[name]['pooled']['accuracy']:.3f}  "
                  f"mean per-doc macroF1 {B[name]['mean_doc_macro_f1']:.3f}")
    out["leave_one_doc_out"] = B

    # ---------------------------------------------------------------- C. Kid Practice -> Hidden (once)
    split = np.array([r["split"] for r in rows])
    hid = np.where((docs == "kid") & (split == "hidden"))[0]
    bad = set(groups[hid])
    tr = np.array([i for i in range(len(y)) if i not in set(hid) and groups[i] not in bad])
    C = {name: score(y[hid], predict(name, tr, hid)) for name in models}
    out["kid_practice_to_hidden"] = C
    if verbose:
        for name in models:
            print(f"[C] {name:14} kid-hidden n={C[name]['n']} acc {C[name]['accuracy']:.3f}  macroF1 {C[name]['macro_f1']:.3f}")

    # ---------------------------------------------------------------- calibration + abstention (best model, protocol A)
    ml_models = [m for m in models if m not in ("majority", "rules", "tfidf_text")]
    best = max(ml_models, key=lambda n: A[n]["macro_f1"][0])
    P = oof[best]
    conf, pred = P.max(1), P.argmax(1)
    flag = CIDX["FLAG_FOR_REVIEW"]
    table = []
    for tau in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        p2 = np.where(conf >= tau, pred, flag)
        cov = conf >= tau
        table.append({"tau": tau, "coverage": float(cov.mean()),
                      "accuracy_on_covered": float((pred[cov] == y[cov]).mean()) if cov.any() else None,
                      "review_rate": float((p2 == flag).mean()), **safety(y, p2)})
    bins = []
    for lo in np.arange(0, 1, 0.2):
        m = (conf > lo) & (conf <= lo + 0.2)
        if m.any():
            bins.append({"bin": f"{lo:.1f}-{lo+0.2:.1f}", "n": int(m.sum()),
                         "mean_conf": float(conf[m].mean()), "accuracy": float((pred[m] == y[m]).mean())})
    out["best_model"] = best
    out["abstention"] = table
    out["reliability"] = bins

    # per-class report for best model + confusion
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    out["confusion_best"] = {"classes": CLASSES, "matrix": cm.tolist()}
    out["per_class_best"] = {}
    for c, name in enumerate(CLASSES):
        tp, fp, fn = cm[c, c], cm[:, c].sum() - cm[c, c], cm[c].sum() - cm[c, c]
        out["per_class_best"][name] = {"support": int(cm[c].sum()), "precision": float(tp / max(1, tp + fp)),
                                       "recall": float(tp / max(1, tp + fn)), "f1": float(2 * tp / max(1, 2 * tp + fp + fn))}
    out["label_counts"] = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
    return out, (X, y, rows)


def fit_final(X, y, rows, backends: dict, metrics: dict):
    """Train the deployable EnsembleAdvisor on ALL 400 stories and save it with a model card.
    (The reported numbers come from the dev/holdout protocols above - never from this fit.)"""
    import joblib
    from app.advisor import EnsembleAdvisor, pair_text
    model = EnsembleAdvisor().fit(X, y, [pair_text(r["old"], r["claim"], r.get("claim_meta", "")) for r in rows])
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "classes": CLASSES}, MODELS / "decision_model.joblib")
    card = {"model": "EnsembleAdvisor(xgboost+random_forest+logistic+tfidf)",
            "trained_on": "data/stories/stories.jsonl (all stories, 7 documents)",
            "trained_at": time.strftime("%Y-%m-%d"), "backends_used_for_features": backends,
            "n_features": len(FEATURE_NAMES), "classes": CLASSES,
            "dev_grouped_cv_macro_f1": metrics["grouped_cv"]["ensemble"]["macro_f1"],
            "dev_grouped_cv_accuracy": metrics["grouped_cv"]["ensemble"]["accuracy"],
            "note": "Features depend on the embedding/NLI back-ends. If you switch back-ends (e.g. install the real "
                    "Sentence-BERT + DeBERTa), RETRAIN with `python -m ml.train`."}
    (MODELS / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def final_eval(models=ALL_MODELS):
    """Train on the 80% development split, score the locked 20% holdout ONCE."""
    all_rows = load_stories()
    mask = final_holdout_mask(all_rows)
    X, y, emb, nli = build_matrix(all_rows)
    predict = make_predict(all_rows, X, y)
    tr, te = np.where(~mask)[0], np.where(mask)[0]
    out = {"n_train": int(len(tr)), "n_holdout": int(len(te)), "backends": {"embeddings": emb, "nli": nli},
           "label_counts_holdout": {c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)}, "models": {}}
    for name in models:
        P = predict(name, tr, te)
        out["models"][name] = {**score(y[te], P), "ece": ece(P, y[te])}
        print(f"[HOLDOUT] {name:14} n={len(te)} acc {out['models'][name]['accuracy']:.3f}  "
              f"macroF1 {out['models'][name]['macro_f1']:.3f}  unsafe {out['models'][name]['unsafe_mutation_rate']:.3f}")
    return out


if __name__ == "__main__":
    if "--final" in sys.argv:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "phase2_final_holdout.json").write_text(json.dumps(final_eval(), indent=2))
        sys.exit(0)
    t0 = time.time()
    res, (X, y, rows) = run()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase2_metrics.json").write_text(json.dumps(res, indent=2))
    Xall, yall, _, _ = build_matrix(load_stories())
    all_rows = load_stories()
    card = fit_final(Xall, yall, all_rows, res["backends"], res)
    print(f"\nbest dev model by grouped-CV macro-F1: {res['best_model']}; deployed advisor = ensemble -> models/decision_model.joblib")
    print(f"done in {time.time()-t0:.0f}s")
