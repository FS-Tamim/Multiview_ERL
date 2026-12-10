"""Evaluation metrics (configs/preregistration.yaml: 15-bin ECE, R_80 at 80% coverage).

Conventions
- `probs`: (n, K) predictive probabilities; `y`: (n,) int labels.
- `score`: (n,) uncertainty score, HIGHER = MORE uncertain (u = K/S, entropy, ...).
- Selective prediction (AURC, R_80) keeps the samples with the LOWEST score first; ties are
  broken by sample order (stable sort), so results are deterministic.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-12


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(1) == y).mean())


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0)).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_k - 1[y=k])^2."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(1).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins (lower edge exclusive, as in Guo et al. 2017)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(total)


def _risk_curve(probs: np.ndarray, y: np.ndarray, score: np.ndarray) -> np.ndarray:
    errors = (probs.argmax(1) != y).astype(np.float64)
    order = np.argsort(score, kind="stable")
    return np.cumsum(errors[order]) / np.arange(1, len(y) + 1)   # risk when keeping the first i+1


def aurc(probs: np.ndarray, y: np.ndarray, score: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean selective risk over coverages 1/n .. 1)."""
    return float(_risk_curve(probs, y, score).mean())


def selective_risk(probs: np.ndarray, y: np.ndarray, score: np.ndarray, coverage: float = 0.80) -> float:
    """R_c: error rate on the ceil(c * n) least-uncertain samples. R_80 = selective_risk(..., 0.80)."""
    k = int(np.ceil(coverage * len(y)))
    return float(_risk_curve(probs, y, score)[k - 1])


def detection_auroc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """AUROC of `score` for flagging `positive` samples (corrupted / P4 / misclassified). None if one class."""
    positive = np.asarray(positive, dtype=bool)
    if positive.all() or not positive.any():
        return None
    return float(roc_auc_score(positive, score))


def fpr_at_95_tpr(score: np.ndarray, positive: np.ndarray) -> float | None:
    """FPR95: share of negatives (clean) flagged when the threshold catches 95% of positives (corrupted).

    Higher score = more uncertain = flagged. None if either class is empty.
    """
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return None
    thr = np.quantile(score[positive], 0.05, method="lower")     # >= 95% of positives have score >= thr
    return float((score[~positive] >= thr).mean())


def all_metrics(probs: np.ndarray, y: np.ndarray, score: np.ndarray, corrupted: np.ndarray | None = None,
                n_bins: int = 15, coverage: float = 0.80) -> dict:
    out = {"acc": accuracy(probs, y), "nll": nll(probs, y), "brier": brier(probs, y),
           "ece": ece(probs, y, n_bins), "aurc": aurc(probs, y, score),
           f"risk_{int(round(coverage * 100))}": selective_risk(probs, y, score, coverage),
           "auroc_misclassification": detection_auroc(score, probs.argmax(1) != y),
           "mean_score": float(score.mean())}
    if corrupted is not None:
        corrupted = np.asarray(corrupted, dtype=bool)
        out.update(n_corrupted=int(corrupted.sum()), auroc_corrupted=detection_auroc(score, corrupted),
                   fpr95_corrupted=fpr_at_95_tpr(score, corrupted),
                   mean_score_clean=float(score[~corrupted].mean()) if (~corrupted).any() else None,
                   mean_score_corrupted=float(score[corrupted].mean()) if corrupted.any() else None)
    return out
