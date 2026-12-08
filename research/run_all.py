"""Run every Phase 3 experiment.

    python -m research.run_all            # dev split only (+ synthetic HMM) -> reports/phase3_*.md   (~8 min total;
                                          # run the four modules individually if your shell has a short time limit)
    python -m research.run_all --final    # locked 20% holdout, ONCE -> reports/phase3_final_holdout.md
"""
from __future__ import annotations

import json
import subprocess
import sys

from research.common import REPORTS, ROOT, md_table

MODS = ["research.run_bayesnet", "research.run_hmm", "research.run_bandit", "research.run_graphprop"]


def sh(args):
    import os
    env = {**os.environ, "PYTHONHASHSEED": "0"}      # pgmpy's hill-climbing breaks ties by set order => pin it for reproducibility
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", *args], cwd=ROOT, capture_output=True, text=True, env=env)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(args)}\n{r.stderr[-2000:]}")
    return r.stdout


def final_report():
    for m in ("research.run_bayesnet", "research.run_bandit", "research.run_graphprop"):
        sh([m, "--final"])
    bn = json.loads((REPORTS / "phase3_bayesnet_holdout.json").read_text())
    bd = json.loads((REPORTS / "phase3_bandit_holdout.json").read_text())
    gp = json.loads((REPORTS / "phase3_graphprop_holdout.json").read_text())
    f = lambda d, k: f"{d[k]:.3f}"
    t1 = md_table(["model (trained on dev, scored on 76 holdout stories)", "accuracy", "macro-F1", "log-loss", "ECE", "unsafe mutation"],
                  [[k, f(v, "accuracy"), f(v, "macro_f1"), f(v, "log_loss"), f(v, "ece"), f(v, "unsafe_mutation_rate")] for k, v in bn.items()])
    t2 = md_table(["c_ask", "always ASK", "static threshold (tuned on dev)", "LinUCB (frozen)", "always AUTO", "oracle", "LinUCB ask rate"],
                  [[c, f"{v['always ASK']:+.3f}", f"{v['static threshold (tuned on dev)']:+.3f}", f"{v['LinUCB (frozen)']:+.3f}",
                    f"{v['always AUTO']:+.3f}", f"{v['oracle']:+.3f}", f"{v['LinUCB ask rate']:.2f}"] for c, v in bd.items()])
    t3 = md_table(["features", "accuracy", "macro-F1", "log-loss", "accuracy vs node-only [95% cluster-bootstrap CI]"],
                  [[k, f(v, "accuracy"), f(v, "macro_f1"), f(v, "log_loss"),
                    "-" if "acc_diff_vs_node_only_ci95" not in v else
                    "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v["acc_diff_vs_node_only_ci95"])] for k, v in gp.items()])
    txt = ("# Phase 3 - locked-holdout results (scored once; no Phase 3 decision used these 76 stories)\n\n"
           "## Bayesian network vs the Phase 2 structured models\n\n" + t1 +
           "\n\n## Bandit: act or ask? (mean reward per decision, assumed rewards)\n\n" + t2 +
           "\n\n## Graph propagation (the dev-split gains were selected from six variants)\n\n" + t3 +
           "\n\nThe HMM experiment is synthetic and has no holdout.\n")
    (REPORTS / "phase3_final_holdout.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if "--final" in sys.argv:
        final_report()
    else:
        for m in MODS:
            print(f"== {m}")
            sh([m])
        print("reports written to reports/phase3_*.md")
