"""Confirmatory inference (configs/preregistration.yaml `statistical_plan`).

- paired_bootstrap: per-dataset 95% CI of a metric difference (method A - method B), resampling test
  samples within each run (same indices for A and B), averaging over the 9 runs.
- friedman: omnibus test over datasets (rows) x methods (columns).
- holm_wilcoxon: two-sided Wilcoxon signed-rank over datasets for <= 6 PRE-REGISTERED pairs, Holm-corrected.
- rank_agreement: Kendall tau and Spearman rho between two method rankings (e.g. P1 vs P2).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats as st

MAX_PAIRS = 6


def paired_bootstrap(metric: Callable[[dict, np.ndarray], float], runs_a: Sequence[dict], runs_b: Sequence[dict],
                     n_boot: int = 1000, seed: int = 0, ci: float = 0.95) -> dict:
    """runs_a[i] and runs_b[i] are the same (split, train seed) run of methods A and B on the same test set.

    Each run dict holds per-sample arrays (y, probs, score, mask, ...); `metric(run, idx)` evaluates on
    the subset idx. Returns point estimate (mean over runs of A - B) and percentile CI.
    """
    if len(runs_a) != len(runs_b) or not runs_a:
        raise ValueError("runs_a and runs_b must be non-empty and paired")
    for a, b in zip(runs_a, runs_b):
        if not np.array_equal(a["y"], b["y"]):
            raise ValueError("Paired runs must share the same test labels / order")
    rng = np.random.default_rng(seed)
    full = [np.arange(len(a["y"])) for a in runs_a]
    point = float(np.mean([metric(a, i) - metric(b, i) for a, b, i in zip(runs_a, runs_b, full)]))
    boots = np.empty(n_boot)
    for k in range(n_boot):
        diffs = []
        for a, b in zip(runs_a, runs_b):
            idx = rng.integers(0, len(a["y"]), len(a["y"]))
            diffs.append(metric(a, idx) - metric(b, idx))
        boots[k] = np.mean(diffs)
    lo, hi = np.nanquantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot,
            "n_runs": len(runs_a), "n_nan": int(np.isnan(boots).sum())}


def friedman(table: np.ndarray) -> dict:
    """table: (n_datasets, n_methods) metric values. Requires >= 3 methods."""
    table = np.asarray(table, dtype=float)
    if table.shape[1] < 3:
        raise ValueError("Friedman needs >= 3 methods")
    stat, p = st.friedmanchisquare(*table.T)
    ranks = np.apply_along_axis(st.rankdata, 1, table).mean(0)
    return {"statistic": float(stat), "p": float(p), "mean_ranks": ranks.tolist(), "n_datasets": table.shape[0]}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def holm_wilcoxon(values: dict[str, np.ndarray], pairs: Sequence[tuple[str, str]], alpha: float = 0.05) -> list[dict]:
    """values[method] = (n_datasets,) per-dataset metric; pairs = pre-registered (A, B) comparisons."""
    if len(pairs) > MAX_PAIRS:
        raise ValueError(f"At most {MAX_PAIRS} pre-registered pairs per RQ (got {len(pairs)})")
    if not pairs:
        raise ValueError("No pre-registered pairs: freeze them in configs/preregistration.yaml first")
    rows = []
    for a, b in pairs:
        x, y = np.asarray(values[a], float), np.asarray(values[b], float)
        d = x - y
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(st.wilcoxon(x, y, alternative="two-sided", method="exact" if len(d) <= 25 else "auto").pvalue)
        rows.append({"A": a, "B": b, "n_datasets": len(d), "median_diff": float(np.median(d)),
                     "wins_A": int((d > 0).sum()), "wins_B": int((d < 0).sum()), "p": p})
    for r, pa in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(pa)
        r["significant"] = bool(pa < alpha)
    return rows


def min_wilcoxon_p(n: int) -> float:
    """Smallest attainable two-sided exact Wilcoxon p with n datasets (= 2 / 2^n)."""
    return 2.0 / 2 ** n


def rank_agreement(scores_1: Sequence[float], scores_2: Sequence[float]) -> dict:
    tau = st.kendalltau(scores_1, scores_2)
    rho = st.spearmanr(scores_1, scores_2)
    return {"kendall_tau": float(tau.statistic), "kendall_p": float(tau.pvalue),
            "spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue)}
