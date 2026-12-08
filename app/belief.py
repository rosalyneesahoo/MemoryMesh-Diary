"""Phase 3 / Experiment 2: a Hidden Markov Model belief tracker for ONE memory slot.

Use when a slot (e.g. "Server A / python_version") receives a STREAM of noisy reports from sources of different
reliability and its true value occasionally changes:   P(true value now | everything reported so far).

  hidden state   : the true value (one of the K distinct values reported)
  transition     : stay with prob exp(-lambda * dt), otherwise switch to another value (uniformly)
  emission       : a source of accuracy a reports the true value with prob a, any other value with prob (1-a)/(K-1)

It is ADVISORY: it reports a belief; it never changes memory by itself.  Parameters can be set from the trust table
or learned without labels by EM (Baum-Welch) from many sequences (`fit_em`).  For a one-off update (one old fact,
one new claim) there is no sequence and this model adds nothing - the rule engine is the right tool.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_ACCURACY = {"verified_admin": 0.95, "internal_database": 0.90, "known_user": 0.75,
                    "unknown_user": 0.55, "outdated_document": 0.40}
DEFAULT_RATE = 1.0 / 90.0          # expected changes per day (about one per quarter)


@dataclass
class Report:
    day: float
    value: str
    source: str


def _prep(reports: list[Report], values: list[str] | None = None):
    rs = sorted(reports, key=lambda r: r.day)
    values = sorted(values) if values is not None else sorted({r.value for r in rs})
    return rs, values, {v: i for i, v in enumerate(values)}


def _trans(K: int, dt: float, lam: float) -> np.ndarray:
    p = 1.0 - np.exp(-lam * max(dt, 0.0))
    T = np.full((K, K), p / (K - 1)) if K > 1 else np.ones((1, 1))
    np.fill_diagonal(T, 1.0 - p if K > 1 else 1.0)
    return T


def _emit(K: int, obs: int, a: float) -> np.ndarray:
    e = np.full(K, (1.0 - a) / (K - 1)) if K > 1 else np.ones(1)
    e[obs] = a if K > 1 else 1.0
    return e


def forward_backward(reports: list[Report], acc: dict[str, float], lam: float, values: list[str] | None = None):
    """Returns (values, alphas, gammas, p_change_t) with exact scaling; gammas[t] = P(state_t | ALL reports).
    `values` fixes the state space (use it when the candidate set is known in advance)."""
    rs, values, idx = _prep(reports, values)
    K, N = len(values), len(rs)
    if N == 0:
        return values, np.zeros((0, K)), np.zeros((0, K)), np.zeros(0)
    a = lambda r: float(np.clip(acc.get(r.source, 0.6), 0.02, 0.995))
    alpha, scale = np.zeros((N, K)), np.zeros(N)
    Ts = [None] + [_trans(K, rs[t].day - rs[t - 1].day, lam) for t in range(1, N)]
    Es = [_emit(K, idx[r.value], a(r)) for r in rs]
    v = np.full(K, 1.0 / K) * Es[0]
    scale[0] = v.sum(); alpha[0] = v / scale[0]
    for t in range(1, N):
        v = (alpha[t - 1] @ Ts[t]) * Es[t]
        scale[t] = v.sum(); alpha[t] = v / scale[t]
    beta = np.ones((N, K))
    for t in range(N - 2, -1, -1):
        beta[t] = (Ts[t + 1] @ (Es[t + 1] * beta[t + 1])) / scale[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    pchg = np.zeros(N)
    for t in range(1, N):
        xi = alpha[t - 1][:, None] * Ts[t] * (Es[t] * beta[t])[None, :]
        xi /= xi.sum()
        pchg[t] = xi.sum() - np.trace(xi)
    return values, alpha, gamma, pchg


def current_belief(reports: list[Report], acc: dict[str, float] | None = None,
                   lam: float = DEFAULT_RATE, values: list[str] | None = None) -> dict[str, float]:
    """P(true value is v | all reports so far) - the FILTERING distribution (uses only past reports)."""
    if not reports:
        return {}
    values, alpha, _, _ = forward_backward(reports, acc or DEFAULT_ACCURACY, lam, values)
    return {v: float(p) for v, p in zip(values, alpha[-1])}


def fit_em(sequences: list[list[Report]], acc0: dict[str, float] | None = None, lam0: float = DEFAULT_RATE,
           iters: int = 40, prior_strength: float = 4.0, values: list[str] | None = None) -> tuple[dict[str, float], float]:
    """Learn source accuracies and the change rate WITHOUT true labels (Baum-Welch). Accuracies get a weak Beta prior."""
    from scipy.optimize import minimize_scalar
    acc = dict(acc0 or DEFAULT_ACCURACY)
    prior = dict(acc)
    lam = lam0
    for _ in range(iters):
        hit, cnt = {}, {}
        e_chg, dts = [], []
        for seq in sequences:
            rs, vs, idx = _prep(seq, values)
            if len(rs) < 2:
                continue
            _, _, gamma, pchg = forward_backward(seq, acc, lam, values)
            for t, r in enumerate(rs):
                hit[r.source] = hit.get(r.source, 0.0) + gamma[t][idx[r.value]]
                cnt[r.source] = cnt.get(r.source, 0) + 1
                if t:
                    e_chg.append(pchg[t]); dts.append(rs[t].day - rs[t - 1].day)
        for s in cnt:
            acc[s] = float(np.clip((hit[s] + prior_strength * prior.get(s, 0.6)) / (cnt[s] + prior_strength), 0.05, 0.995))
        e, d = np.array(e_chg), np.array(dts)
        m = d > 0
        if m.any():
            f = lambda l: -np.sum(e[m] * np.log(1 - np.exp(-l * d[m]) + 1e-12) - (1 - e[m]) * l * d[m])
            lam = float(minimize_scalar(f, bounds=(1e-4, 0.5), method="bounded").x)
    return acc, lam
