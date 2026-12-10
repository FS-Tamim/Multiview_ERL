"""Test-time view-conflict protocols P1-P3 and the P4 natural-disagreement selector.

Spec: configs/protocols.yaml. All functions receive **test-split arrays only** (already
scaled with a train-only scaler), so train / val data cannot be read or modified here.

For each protocol, round(rate * n_test) test samples are drawn uniformly without
replacement. Each selected sample gets one view v*, drawn uniformly, corrupted:
  P1  v* <- view v* of the FIRST test sample (in test-index order) of class (y+1) mod K.
      Leak-free version of RCML `addConflict`, which takes the first *dataset* sample.
  P2  v* <- view v* of a test sample drawn uniformly from classes y' != y.
  P3  v* <- v* + N(0, sigma^2 I), applied in scaled feature space.
Donor views for P1/P2 always come from the clean (uncorrupted) test arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PROTOCOLS = ("P1", "P2", "P3")
B1_TRAIN_SEEDS = (0, 1, 2)
P4_AUX_SEED = 100


@dataclass
class CorruptionResult:
    views: list[np.ndarray]          # corrupted copies of the test views
    mask: np.ndarray                 # (n_test,) bool, True if the sample was changed
    view_star: np.ndarray            # (n_test,) int, corrupted view or -1
    donor_pos: np.ndarray            # (n_test,) int, test position of donor sample (P1/P2) or -1
    meta: dict[str, Any] = field(default_factory=dict)


def _select(n_test: int, rate: float, n_views: int, rng: np.random.Generator):
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"rate must be in (0, 1], got {rate}")
    n_corrupt = int(round(rate * n_test))
    pos = np.sort(rng.choice(n_test, size=n_corrupt, replace=False))
    vstar = rng.integers(0, n_views, size=n_corrupt)
    return pos, vstar


def apply_protocol(
    views_test: list[np.ndarray],
    y_test: np.ndarray,
    protocol: str,
    rate: float,
    seed: int,
    sigma: float | None = None,
    n_classes: int | None = None,
) -> CorruptionResult:
    """Return corrupted copies of `views_test`. Inputs are not modified."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    y_test = np.asarray(y_test, dtype=np.int64)
    n_test, n_views = y_test.shape[0], len(views_test)
    if any(v.shape[0] != n_test for v in views_test):
        raise ValueError("All test views must have n_test rows")
    K = int(n_classes) if n_classes is not None else int(y_test.max()) + 1
    rng = np.random.default_rng(seed)
    pos, vstar = _select(n_test, rate, n_views, rng)

    clean = [np.asarray(v) for v in views_test]
    out = [v.copy() for v in clean]
    view_star = np.full(n_test, -1, dtype=np.int64)
    donor_pos = np.full(n_test, -1, dtype=np.int64)
    view_star[pos] = vstar

    if protocol == "P1":
        first_of_class = {c: (np.flatnonzero(y_test == c)[0] if np.any(y_test == c) else -1) for c in range(K)}
        for p, v in zip(pos, vstar):
            target = (y_test[p] + 1) % K
            d = first_of_class[target]
            if d < 0:
                raise ValueError(f"P1: class {target} has no test sample; cannot build prototype")
            out[v][p] = clean[v][d]
            donor_pos[p] = d
    elif protocol == "P2":
        for p, v in zip(pos, vstar):
            candidates = np.flatnonzero(y_test != y_test[p])
            d = int(rng.choice(candidates))
            out[v][p] = clean[v][d]
            donor_pos[p] = d
    else:  # P3
        if sigma is None or sigma <= 0:
            raise ValueError("P3 requires sigma > 0")
        for p, v in zip(pos, vstar):
            out[v][p] = clean[v][p] + rng.normal(0.0, sigma, size=clean[v].shape[1]).astype(clean[v].dtype)

    mask = np.zeros(n_test, dtype=bool)
    mask[pos] = True
    meta = {"protocol": protocol, "rate": rate, "seed": seed, "sigma": sigma,
            "n_test": n_test, "n_corrupted": int(pos.size), "n_classes": K}
    return CorruptionResult(views=out, mask=mask, view_star=view_star, donor_pos=donor_pos, meta=meta)


def p4_select(view_preds: np.ndarray, aux_seed: int = P4_AUX_SEED, min_fraction: float = 0.05) -> dict[str, Any]:
    """P4: clean test samples on which the auxiliary per-view classifiers disagree.

    `view_preds` is (n_test, V) argmax labels from the **separate auxiliary** per-view CE MLPs
    (trained with `aux_seed`, never B1's heads). A sample qualifies when at least two views
    predict different labels.
    """
    if aux_seed in B1_TRAIN_SEEDS:
        raise ValueError(f"P4 aux seed {aux_seed} collides with B1 train seeds {B1_TRAIN_SEEDS}")
    view_preds = np.asarray(view_preds)
    if view_preds.ndim != 2 or view_preds.shape[1] < 2:
        raise ValueError("view_preds must be (n_test, V) with V >= 2")
    mask = (view_preds != view_preds[:, :1]).any(axis=1)
    frac = float(mask.mean())
    return {"mask": mask, "fraction": frac, "qualifies": frac >= min_fraction,
            "aux_seed": aux_seed, "min_fraction": min_fraction}
