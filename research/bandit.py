"""Phase 3 / Experiment 3 - learning WHEN TO ASK A HUMAN (contextual bandit).

DEFINITIONS (the guide requires these before any bandit/RL work):
  context   x : what the advisor knows about one claim - its confidence, margin, entropy, predicted action,
                source trust, hedging / stakes / update cues, whether dates are present.
  actions   0 = AUTO  (apply the advisor's proposed action)      1 = ASK (send to a person)
  safe set    : ASK is always allowed.  AUTO is forbidden when advisor confidence < `floor` (hard rule, not learned).
  feedback    : a human resolution reveals the correct action for ASKed items (exactly what POST /review/{id}/resolve
                stores).  For AUTO items the correct action is only learned later; we assume it is eventually audited.
  reward      : AUTO right = +1 ; AUTO wrong = -1 ; AUTO changed memory when it should NOT have = -w_unsafe ;
                ASK = 1 - c_ask  (the human is right, but their time costs c_ask).   ALL of these are assumptions.
Not full RL: choosing for one claim does not change the next claim's context, so there is nothing sequential to plan.
"""
from __future__ import annotations

import numpy as np

from research.common import CLASSES, F, MUTATING

AUTO, ASK = 0, 1


def context_matrix(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Context features from advisor probabilities P (n,7) and the story features X."""
    top2 = np.sort(P, 1)[:, -2:]
    pred = P.argmax(1)
    ent = -(np.clip(P, 1e-9, 1) * np.log(np.clip(P, 1e-9, 1))).sum(1) / np.log(P.shape[1])
    g = lambda n: X[:, F[n]]
    cols = [np.ones(len(P)), top2[:, 1], top2[:, 1] - top2[:, 0], ent]
    cols += [(pred == k).astype(float) for k in range(P.shape[1])]
    cols += [g("trust_claim"), g("claim_low_trust"), (g("cue_hedge_claim") > 0).astype(float),
             (g("cue_high_stakes_claim") > 0).astype(float), (g("cue_update_claim") > 0).astype(float),
             g("has_claim_date"), g("same_subject")]
    return np.stack(cols, 1)


def reward_matrix(y: np.ndarray, pred: np.ndarray, c_ask: float = 0.5, w_unsafe: float = 3.0) -> np.ndarray:
    """(n, 2) reward of each action for each item (known offline for every action - used for evaluation only;
    a live bandit would observe only the reward of the action it took)."""
    right = pred == y
    mut_pred = np.array([CLASSES[i] in MUTATING for i in pred])
    mut_true = np.array([CLASSES[i] in MUTATING for i in y])
    auto = np.where(right, 1.0, np.where(mut_pred & ~mut_true, -w_unsafe, -1.0))
    return np.stack([auto, np.full(len(y), 1.0 - c_ask)], 1)


class _Ridge:
    def __init__(self, d, lam=1.0):
        self.A, self.b = lam * np.eye(d), np.zeros(d)

    def update(self, x, r):
        self.A += np.outer(x, x); self.b += r * x

    def theta(self):
        return np.linalg.solve(self.A, self.b)


class LinUCB:
    """Disjoint linear UCB: one ridge regression of reward on context per action, optimism = alpha * uncertainty."""
    name = "LinUCB"

    def __init__(self, d, alpha=0.5, floor=0.0, seed=0):
        self.m, self.alpha, self.floor, self.rng = [_Ridge(d) for _ in range(2)], alpha, floor, np.random.RandomState(seed)

    def scores(self, x):
        out = []
        for r in self.m:
            th = r.theta()
            out.append(x @ th + self.alpha * np.sqrt(x @ np.linalg.solve(r.A, x)))
        return out

    def act(self, x, conf, explore=True):
        if conf < self.floor:
            return ASK
        s = self.scores(x) if explore else [x @ r.theta() for r in self.m]
        return int(np.argmax(s))

    def update(self, x, a, r):
        self.m[a].update(x, r)


class LinTS(LinUCB):
    """Linear Thompson sampling: sample a reward model from the posterior, act greedily on the sample."""
    name = "LinTS"

    def __init__(self, d, scale=0.3, **kw):
        super().__init__(d, **kw)
        self.scale = scale

    def scores(self, x):
        out = []
        for r in self.m:
            cov = np.linalg.inv(r.A)
            th = self.rng.multivariate_normal(r.theta(), self.scale ** 2 * (cov + cov.T) / 2)
            out.append(x @ th)
        return out


class EpsGreedy(LinUCB):
    name = "eps-greedy"

    def __init__(self, d, eps=0.1, **kw):
        super().__init__(d, **kw)
        self.eps = eps

    def act(self, x, conf, explore=True):
        if conf < self.floor:
            return ASK
        if explore and self.rng.rand() < self.eps:
            return int(self.rng.randint(2))
        return int(np.argmax([x @ r.theta() for r in self.m]))


def run_stream(policy, C, R, conf, order):
    """Online loop with BANDIT feedback: the policy only sees the reward of the action it chose."""
    total, asks, regret = [], 0, 0.0
    for i in order:
        a = policy.act(C[i], conf[i])
        r = R[i, a]
        policy.update(C[i], a, r)
        total.append(r); asks += a == ASK; regret += R[i].max() - r
    return np.array(total), asks / len(order), regret


def static_threshold(conf, tau):
    return np.where(conf >= tau, AUTO, ASK)
