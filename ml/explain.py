"""Phase 2, Step 12.3: SHAP - which features push the decision toward which action?

    python -m ml.explain          # writes reports/shap_summary.md and reports/shap_top_features.png

Explains the XGBoost member of the deployed ensemble (SHAP supports tree models directly).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.advisor import EnsembleAdvisor, pair_text  # noqa: E402
from app.features import FEATURE_NAMES  # noqa: E402
from ml.common import CLASSES, ROOT, build_matrix, load_stories  # noqa: E402


def main():
    import shap
    rows = load_stories()
    X, y, emb, nli = build_matrix(rows)
    adv = EnsembleAdvisor().fit(X, y, [pair_text(r["old"], r["claim"], r.get("claim_meta", "")) for r in rows])
    xgb = adv.members["xgboost"]
    sv = shap.TreeExplainer(xgb).shap_values(X)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == len(X):          # (n, features, classes) in recent SHAP versions
        sv = np.transpose(sv, (2, 0, 1))                # -> (classes, n, features)
    present = [CLASSES[i] for i in adv.present]
    overall = np.abs(sv).mean(axis=(0, 1))
    order = np.argsort(-overall)[:15]
    lines = ["# SHAP summary (XGBoost member, trained on all stories)", "",
             f"Features computed with embeddings=`{emb}`, NLI=`{nli}`.", "",
             "Mean |SHAP| = average influence on the model's output. These explain the MODEL, not the truth: "
             "a feature that matters here may simply be a word-cue that correlates with the label in these documents.", "",
             "## Top 15 features overall", "", "| rank | feature | mean abs SHAP |", "|---|---|---|"]
    for r, i in enumerate(order, 1):
        lines.append(f"| {r} | `{FEATURE_NAMES[i]}` | {overall[i]:.3f} |")
    lines += ["", "## Top 5 features per action (positive = pushes TOWARD that action)", ""]
    for ci, cname in enumerate(present):
        m = sv[ci].mean(0)                               # signed mean over rows where the feature is active
        act = np.abs(sv[ci]).mean(0)
        top = np.argsort(-act)[:5]
        lines.append(f"**{cname}**: " + ", ".join(
            f"`{FEATURE_NAMES[i]}` ({'+' if m[i] >= 0 else '-'}{act[i]:.2f})" for i in top))
        lines.append("")
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "shap_summary.md").write_text("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([FEATURE_NAMES[i] for i in order][::-1], overall[order][::-1], color="#3b6ea5")
        ax.set_xlabel("mean |SHAP| (all actions)")
        ax.set_title("What drives MemoryMesh's learned decision")
        fig.tight_layout()
        fig.savefig(out / "shap_top_features.png", dpi=130)
    except Exception as e:                                # noqa: BLE001
        print("plot skipped:", e)
    print("\n".join(lines[:26]))


if __name__ == "__main__":
    main()
