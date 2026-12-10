"""Liu (2006) two-dimensional conflict measure <m(empty), difBetP> between view opinions.

Exploratory diagnostic (never pooled into confirmatory tests). Each view's Dirichlet
evidence e (K,) gives a subjective-logic opinion: belief b_k = e_k / S, u = K / S, S = sum(e) + K.
Read as a mass function on the singletons plus Theta:
  m(empty)_ij = sum_{k != l} b_i,k * b_j,l          (conjunctive conflict mass)
  difBetP_ij  = max_{A subset Theta} |BetP_i(A) - BetP_j(A)| = 0.5 * sum_k |BetP_i,k - BetP_j,k|,
  with BetP_k = b_k + u / K.  (Max over subsets of a difference of distributions = total variation.)
Pairwise values are aggregated over all view pairs by mean and max (configs/protocols.yaml).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def opinions(evidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """evidence (..., K) >= 0  ->  belief (..., K), uncertainty (...,)."""
    e = np.asarray(evidence, dtype=np.float64)
    if np.any(e < 0):
        raise ValueError("Evidence must be non-negative")
    K = e.shape[-1]
    S = e.sum(-1) + K
    return e / S[..., None], K / S


def liu_2d(evidence_views: list[np.ndarray]) -> dict[str, np.ndarray]:
    """evidence_views: V arrays of shape (n, K). Returns per-sample mean/max over view pairs."""
    if len(evidence_views) < 2:
        raise ValueError("Need at least two views")
    ops = [opinions(e) for e in evidence_views]
    K = evidence_views[0].shape[-1]
    m_empty, dif = [], []
    for (bi, ui), (bj, uj) in combinations(ops, 2):
        m_empty.append(bi.sum(-1) * bj.sum(-1) - (bi * bj).sum(-1))
        betp_i, betp_j = bi + ui[:, None] / K, bj + uj[:, None] / K
        dif.append(0.5 * np.abs(betp_i - betp_j).sum(-1))
    m_empty, dif = np.stack(m_empty, 1), np.stack(dif, 1)
    return {"m_empty_mean": m_empty.mean(1), "m_empty_max": m_empty.max(1),
            "difbetp_mean": dif.mean(1), "difbetp_max": dif.max(1)}
