"""Exploratory Stage 4 probes 1-3 (configs/protocols.yaml). All outputs must be labelled EXPLORATORY.

Probe 1  evidence scale: rho_scale^v = E[S_v | corrupted input] / E[S_v | clean input], per view v,
         over the samples whose corrupted view is v (same samples, before vs after corruption);
         also the fused ratio over all corrupted samples. S = sum(e) + K.
Probe 2  Dempster conflict spread: pairwise C_ij = sum_{k != l} b_i,k b_j,l over all view pairs;
         median, IQR, p95, max, and r_sing = fraction of (sample, pair) with 1 - C < 1e-4
         (near-singular Dempster normalisation).   [Interpretation of "C, K": K reported as 1/(1-C).]
Probe 3  fusion isolation: FIXED per-view heads, only the fusion rule changes, on the first V views
         (V = 2..max). Evidential rules on TMC heads: Dempster (sequential, TMC), Averaging (RCML
         running average), Cumulative (evidence sum), Discounted (DBF). Softmax rules on B1 heads:
         Mean, Product (normalised).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

from src.evaluation.metrics import accuracy, detection_auroc
from src.models.evidential.dbf import discounted_belief_fusion
from src.models.evidential.rcml import running_average
from src.models.evidential.tmc import dempster_conflict, ds_combine

EXPLORATORY = "EXPLORATORY (not part of confirmatory Holm tests)"


def _S(e: np.ndarray) -> np.ndarray:
    return e.sum(-1) + e.shape[-1]


def probe1_evidence_scale(ev_clean: np.ndarray, ev_corrupt: np.ndarray, fused_clean: np.ndarray,
                          fused_corrupt: np.ndarray, view_star: np.ndarray) -> dict:
    """ev_*: (V, n, K) per-view evidence; fused_*: (n, K); view_star: (n,) corrupted view or -1."""
    V = ev_clean.shape[0]
    out = {"label": EXPLORATORY, "per_view": {}}
    for v in range(V):
        sel = view_star == v
        if sel.any():
            out["per_view"][v] = float(_S(ev_corrupt[v][sel]).mean() / _S(ev_clean[v][sel]).mean())
    sel = view_star >= 0
    out["fused"] = float(_S(fused_corrupt[sel]).mean() / _S(fused_clean[sel]).mean()) if sel.any() else None
    return out


def probe2_conflict_spread(ev: np.ndarray, sing_tol: float = 1e-4) -> dict:
    """ev: (V, n, K) per-view evidence."""
    a = torch.as_tensor(ev, dtype=torch.float64) + 1
    C = torch.stack([dempster_conflict(a[i], a[j]) for i, j in combinations(range(a.shape[0]), 2)], 1).numpy()
    q25, q50, q75, q95 = np.quantile(C, [0.25, 0.5, 0.75, 0.95])
    one_minus = 1 - C
    return {"label": EXPLORATORY, "n_pairs": C.shape[1], "C_median": float(q50), "C_iqr": float(q75 - q25),
            "C_p95": float(q95), "C_max": float(C.max()),
            "K_median": float(np.median(1 / np.clip(one_minus, 1e-12, None))),
            "r_sing": float((one_minus < sing_tol).mean()), "per_sample_C_max": C.max(1)}


# ---------------------------------------------------------------- Probe 3 fusion rules
def fuse_evidential(ev: np.ndarray, rule: str) -> np.ndarray:
    """ev: (V, n, K) fixed per-view evidence -> fused evidence (n, K)."""
    e = [torch.as_tensor(x, dtype=torch.float64) for x in ev]
    if rule == "Dempster":
        out = ds_combine([x + 1 for x in e]) - 1
    elif rule == "Averaging":
        out = running_average(e)
    elif rule == "Cumulative":
        out = torch.stack(e).sum(0)
    elif rule == "Discounted":
        out = discounted_belief_fusion(e, 1.0)
    else:
        raise ValueError(rule)
    return out.numpy()


def fuse_softmax(view_probs: np.ndarray, rule: str) -> np.ndarray:
    """view_probs: (V, n, K) -> fused probs (n, K)."""
    if rule == "Softmax_Mean":
        return view_probs.mean(0)
    if rule == "Softmax_Product":
        logp = np.log(np.clip(view_probs, 1e-12, 1)).sum(0)
        logp -= logp.max(1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(1, keepdims=True)
    raise ValueError(rule)


EVIDENTIAL_RULES = ("Dempster", "Averaging", "Cumulative", "Discounted")
SOFTMAX_RULES = ("Softmax_Mean", "Softmax_Product")


def probe3_fusion_isolation(tmc_ev: dict[str, np.ndarray], b1_probs: dict[str, np.ndarray], y: np.ndarray,
                            view_stars: dict[str, np.ndarray | None], view_counts: list[int]) -> list[dict]:
    """tmc_ev[T]: (V, n, K) TMC per-view evidence on test set T; b1_probs[T]: (V, n, K) B1 per-view probs.

    view_stars[T]: (n,) corrupted view index (-1 = clean) or None for the clean set. With the first V
    views only, a sample counts as corrupted iff 0 <= view_star < V. Score: u = K/S (evidential),
    entropy (softmax). Returns one row per (rule, V, test set).
    """
    rows = []
    for V in view_counts:
        for T, ev in tmc_ev.items():
            vs = view_stars.get(T)
            mask = None if vs is None else (vs >= 0) & (vs < V)
            for rule in EVIDENTIAL_RULES:
                fe = fuse_evidential(ev[:V], rule)
                probs = (fe + 1) / _S(fe)[:, None]
                score = fe.shape[1] / _S(fe)
                rows.append(_row(rule, "TMC heads", V, T, probs, score, y, mask))
            for rule in SOFTMAX_RULES:
                p = fuse_softmax(b1_probs[T][:V], rule)
                score = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
                rows.append(_row(rule, "B1 heads", V, T, p, score, y, mask))
    return rows


def _row(rule, heads, V, T, probs, score, y, mask):
    r = {"label": EXPLORATORY, "rule": rule, "heads": heads, "n_views": V, "test_set": T,
         "acc": accuracy(probs, y), "mean_score": float(score.mean())}
    if mask is not None:
        r["n_corrupted"] = int(mask.sum())
        r["auroc_corrupted"] = detection_auroc(score, mask)
    return r
